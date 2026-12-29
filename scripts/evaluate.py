"""Score prediction setups by simulating typing held-out messages: hers, and
general AAC messages.

Setups are built from train only; the phrase bank is built in memory with
--min-count and --half-life (defaults from aac/phrases.py). Name setups on
the command line:

    phrase_bank            her phrase bank alone
    unigram                her most frequent words (sanity baseline)
    ngram_aac              n-gram on the AAC corpus (Imagine train)
    ngram_her              n-gram on her train messages
    ngram_blend            --lam * ngram_her + (1 - --lam) * ngram_aac
    lm                     neural LM (--lm-model) with a LoRA adapter (--lm-adapter,
                           default the one from finetune_lm.py --her; none for
                           the pretrained model), ranking the n-grams' words
    lm_knn                 lm mixed with a kNN datastore of her train messages,
                           --knn-lam on the kNN votes
--context partner (or any) lets the lm setups read the previous message in
the conversation first. ksr_reply scores only messages answering the other
person. The AAC sets have no conversation, so it changes nothing there.
    phrase_bank+unigram:4  phrases and words on one grid, 4 of the k slots for phrases

n-gram and lm setups need data/external/imagine.csv (clean_aac_corpus.py); their
order and blend weight come from --order and --lam and show in the name.

Splits (--split, one or more):

    val, test              her held-out messages (data/splits/)
    imagine_dev            general AAC messages: Imagine dev (557)
    imagine_test, comm2    general AAC messages for final scores only:
                           Imagine test (566) and COMM2 (1,506)

Her messages show how well a setup knows her. But they are limited by how
hard typing is for her, so a setup can also score well by copying her
phrasing. The AAC sets check it still suggests well-phrased messages: a good
setup does well on both. ("seen" on an AAC set means seen in Imagine train.)
Caveat: finetune_lm.py picks its epoch by Imagine dev loss, which slightly
favors the lm setups on imagine_dev.

Also reported: k=5 (what most papers use) and time saved, which charges
for reading the suggestions (evaluation/harness.py). Both are secondary.

With no flags: the current setups on val and imagine_dev, at k=10 and 5.
Tune choices (like the phrase slots) on val and imagine_dev; run test,
imagine_test and comm2 only for final scores.
tune_phrases.py tries phrase bank settings on val; tune_ngram.py the n-grams.
Primary metric, chosen before any results: ksr_all at k=10, refresh=letter.

Writes:
    results/results.csv      one row per setup, phrase settings, split, k
                             and refresh; re-running one replaces its row
    results/per_message/     one row per message, for reading the misses.
                             Holds her messages: kept out of git.
Prints ksr_all per setup and split side by side, then a table per split.
"""

import argparse
import re
from datetime import date
from pathlib import Path

import pandas as pd
from aac.evaluation import evaluate
from aac.evaluation.predictors import CONTEXTS
from aac.evaluation.setups import (BLEND_LAMBDA, KNN_LAMBDA, LM_ADAPTER, LM_MODEL, NGRAM_ORDER,
                                   build_setups)
from aac.phrases import HALF_LIFE_DAYS, MIN_COUNT

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "splits"
EXTERNAL = ROOT / "data" / "external"
AAC = EXTERNAL / "imagine.csv"
# general AAC test sets: split name -> (corpus file, split within it)
AAC_SPLITS = {"imagine_dev": ("imagine", "dev"), "imagine_test": ("imagine", "test"),
              "comm2": ("comm2", "test")}
SPLIT_NAMES = ["val", "test", *AAC_SPLITS]
RESULTS = ROOT / "results"
# the main setup (fine-tuned LM) and the best n-gram setup it replaced
DEFAULT_SETUPS = ["phrase_bank+lm:4", "phrase_bank+ngram_blend:4"]
KEY = ["setup", "min_count", "half_life", "split", "k", "refresh"]


def half_life(value):
    """Days, or 0 / none for no recency fading."""
    return None if value.lower() in ("0", "none") else float(value)


def load_aac():
    """AAC corpus training messages, or None if clean_aac_corpus.py hasn't run."""
    if not AAC.exists():
        return None
    aac = pd.read_csv(AAC)
    return aac[aac["split"] == "train"]


def lm_adapter_path(value: str) -> str | None:
    """The adapter folder (relative paths are from the repo root), or None for "none"."""
    if value.lower() == "none":
        return None
    path = ROOT / value
    if not path.exists():
        raise SystemExit(f"No adapter at {value}: run finetune_lm.py --her, "
                         "or pass --lm-adapter none for the pretrained model.")
    return str(path)


def load_messages(split: str) -> list[dict]:
    """The messages of a split, each with id, text and seen_in_train."""
    if split in AAC_SPLITS:
        corpus, part = AAC_SPLITS[split]
        path = EXTERNAL / f"{corpus}.csv"
        if not path.exists():
            raise SystemExit(f"No {path.relative_to(ROOT)}: run clean_aac_corpus.py first.")
        df = pd.read_csv(path)
        df = df[df["split"] == part]
    else:
        df = pd.read_csv(SPLITS / f"{split}.csv")
    return df.fillna({"text": ""}).to_dict("records")


def save(summaries, per_message):
    """Add the summaries to results/results.csv (replacing re-runs of the same
    settings) and write the per-message rows. Returns the results.csv path."""
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "results.csv"
    new = pd.DataFrame(summaries)
    if path.exists():
        old = pd.read_csv(path)
        keep = ~old.set_index(KEY).index.isin(new.set_index(KEY).index)
        new = pd.concat([old[keep], new], ignore_index=True)
    new.sort_values(KEY).to_csv(path, index=False)

    folder = RESULTS / "per_message"
    folder.mkdir(exist_ok=True)
    for (setup, split, k, refresh), rows in per_message.items():
        safe = re.sub(r"[^\w]+", "_", setup)
        pd.DataFrame(rows).to_csv(folder / f"{safe}_{split}_k{k}_{refresh}.csv", index=False)
    # per-message files are for the last settings run, not every setting
    return path


def main():
    """Build the setups from train, simulate typing each split, save and print scores."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--split", nargs="+", choices=SPLIT_NAMES, default=["val", "imagine_dev"],
                        help="e.g. --split test imagine_test comm2 for final scores")
    parser.add_argument("--setups", nargs="+", default=DEFAULT_SETUPS)
    parser.add_argument("--k", nargs="+", type=int, default=[10, 5], help="e.g. --k 5 8 10 12")
    parser.add_argument("--refresh", nargs="+", choices=["letter", "word"], default=["letter"],
                        help="e.g. --refresh letter word")
    parser.add_argument("--min-count", type=int, default=MIN_COUNT, help="phrase bank: fewest uses")
    parser.add_argument("--half-life", type=half_life, default=HALF_LIFE_DAYS,
                        help="phrase bank: recency half-life in days, or none")
    parser.add_argument("--order", type=int, default=NGRAM_ORDER, help="n-gram order")
    parser.add_argument("--lam", type=float, default=BLEND_LAMBDA,
                        help="ngram_blend: weight on her n-gram")
    parser.add_argument("--lm-model", default=LM_MODEL, help="lm: Hugging Face model name")
    parser.add_argument("--lm-adapter", default=LM_ADAPTER,
                        help="lm: a LoRA adapter folder from finetune_lm.py, or none")
    parser.add_argument("--knn-lam", type=float, default=KNN_LAMBDA,
                        help="lm_knn: weight on the kNN votes")
    parser.add_argument("--context", choices=CONTEXTS, default="none",
                        help="lm setups: previous message to read first")
    args = parser.parse_args()

    adapter = lm_adapter_path(args.lm_adapter) if any("lm" in s for s in args.setups) else None
    train = pd.read_csv(SPLITS / "train.csv")
    aac = load_aac()
    splits = {split: load_messages(split) for split in args.split}
    try:
        setups = build_setups(args.setups, train, args.min_count, args.half_life,
                              aac, args.order, args.lam, args.lm_model,
                              adapter, args.knn_lam, args.context)
    except ValueError as e:
        raise SystemExit(e)
    settings = {"min_count": args.min_count, "half_life": args.half_life or 0}
    summaries, per_message = [], {}
    for predictor in setups:
        for split, messages in splits.items():
            for k in args.k:
                for refresh in args.refresh:
                    summary, rows = evaluate(predictor, messages, k, refresh)
                    summaries.append({**summary, **settings, "split": split,
                                      "date": date.today().isoformat()})
                    per_message[(predictor.name, split, k, refresh)] = rows

    path = save(summaries, per_message)
    table = pd.DataFrame(summaries)
    order = [p.name for p in setups]
    primary = table[(table["k"] == 10) & (table["refresh"] == "letter")]
    if len(primary):
        side = primary.pivot(index="setup", columns="split", values="ksr_all")[args.split]
        print("primary metric (ksr_all, k=10, refresh=letter):\n")
        print(side.loc[order].map("{:.1%}".format).to_string(), "\n")
    letter = table[table["refresh"] == "letter"]
    if len(letter):
        side = letter.pivot_table(index="setup", columns=["split", "k"],
                                  values=["ksr_all", "time_saved_all"])
        side = side.rename(columns={"ksr_all": "ksr", "time_saved_all": "time saved"})
        print("secondary (refresh=letter): ksr and time saved, by split and k\n")
        print(side.loc[order].map("{:.1%}".format).to_string(), "\n")

    cols = ["setup", "k", "refresh", "ksr_all", "ksr_seen", "ksr_new", "ksr_reply", "time_saved_all",
            "acc_all", "median_ms"]
    for split, rows in table.groupby("split", sort=False):
        print(f"{split}: {rows['n_messages'].iloc[0]} messages "
              f"({rows['n_seen'].iloc[0]} seen in train, {rows['n_new'].iloc[0]} new)")
        print(rows[cols].to_string(index=False), "\n")
    print(f"Wrote {path.relative_to(ROOT)} and results/per_message/")

if __name__ == "__main__":
    main()
