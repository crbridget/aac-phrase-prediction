"""Score prediction setups by simulating her typing val or test messages.

Setups are built from train only; the phrase bank is built in memory with
--min-count and --half-life (defaults from aac/phrases.py). Name setups on
the command line:

    phrase_bank            her phrase bank alone
    unigram                her most frequent words (sanity baseline)
    ngram_aac              n-gram on the AAC corpus (Imagine train)
    ngram_her              n-gram on her train messages
    ngram_blend            --lam * ngram_her + (1 - --lam) * ngram_aac
    lm                     neural LM (--lm-model), ranking the n-grams' words;
                           fine-tuned with --lm-adapter models/lora/<name>
    phrase_bank+unigram:4  phrases and words on one grid, 4 of the k slots for phrases

n-gram and lm setups need data/external/imagine.csv (clean_aac_corpus.py); their
order and blend weight come from --order and --lam and show in the name.

With no flags: the current setups on val, scored on the primary metric only.
Tune choices (like the phrase slots) on val; run test only for final scores.
tune_phrases.py tries phrase bank settings on val; tune_ngram.py the n-grams.
Primary metric, chosen before any results: ksr_all at k=10, refresh=letter.

Writes:
    results/results.csv      one row per setup, phrase settings, split, k
                             and refresh; re-running one replaces its row
    results/per_message/     one row per message, for reading the misses.
                             Holds her messages: kept out of git.
"""

import argparse
import re
from datetime import date
from pathlib import Path

import pandas as pd
from aac.evaluation import evaluate
from aac.evaluation.setups import BLEND_LAMBDA, LM_MODEL, NGRAM_ORDER, build_setups
from aac.phrases import HALF_LIFE_DAYS, MIN_COUNT

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "splits"
AAC = ROOT / "data" / "external" / "imagine.csv"
RESULTS = ROOT / "results"
# the current best and the setups competing with it
DEFAULT_SETUPS = ["phrase_bank+ngram_blend:4", "ngram_blend", "lm", "phrase_bank+lm:4"]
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


def save(summaries, per_message, split):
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
    for (setup, k, refresh), rows in per_message.items():
        safe = re.sub(r"[^\w]+", "_", setup)
        pd.DataFrame(rows).to_csv(folder / f"{safe}_{split}_k{k}_{refresh}.csv", index=False)
    # per-message files are for the last settings run, not every setting
    return path


def main():
    """Build the setups from train, simulate typing the split, save and print scores."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--setups", nargs="+", default=DEFAULT_SETUPS)
    parser.add_argument("--k", nargs="+", type=int, default=[10], help="e.g. --k 8 10 12")
    parser.add_argument("--refresh", nargs="+", choices=["letter", "word"], default=["letter"],
                        help="e.g. --refresh letter word")
    parser.add_argument("--min-count", type=int, default=MIN_COUNT, help="phrase bank: fewest uses")
    parser.add_argument("--half-life", type=half_life, default=HALF_LIFE_DAYS,
                        help="phrase bank: recency half-life in days, or none")
    parser.add_argument("--order", type=int, default=NGRAM_ORDER, help="n-gram order")
    parser.add_argument("--lam", type=float, default=BLEND_LAMBDA,
                        help="ngram_blend: weight on her n-gram")
    parser.add_argument("--lm-model", default=LM_MODEL, help="lm: Hugging Face model name")
    parser.add_argument("--lm-adapter", help="lm: a LoRA adapter folder from finetune_lm.py")
    args = parser.parse_args()

    train = pd.read_csv(SPLITS / "train.csv")
    aac = load_aac()
    messages = pd.read_csv(SPLITS / f"{args.split}.csv").fillna({"text": ""}).to_dict("records")
    try:
        setups = build_setups(args.setups, train, args.min_count, args.half_life,
                              aac, args.order, args.lam, args.lm_model,
                              args.lm_adapter)
    except ValueError as e:
        raise SystemExit(e)
    settings = {"min_count": args.min_count, "half_life": args.half_life or 0}
    summaries, per_message = [], {}
    for predictor in setups:
        for k in args.k:
            for refresh in args.refresh:
                summary, rows = evaluate(predictor, messages, k, refresh)
                summaries.append({**summary, **settings, "split": args.split,
                                  "date": date.today().isoformat()})
                per_message[(predictor.name, k, refresh)] = rows

    path = save(summaries, per_message, args.split)
    table = pd.DataFrame(summaries)
    cols = ["setup", "k", "refresh", "ksr_all", "ksr_seen", "ksr_new", "acc_all", "median_ms"]
    print(f"{args.split}: {table['n_messages'].iloc[0]} messages "
          f"({table['n_seen'].iloc[0]} seen in train, {table['n_new'].iloc[0]} new)\n")
    print(table[cols].to_string(index=False))

    primary = table[(table["k"] == 10) & (table["refresh"] == "letter")]
    if len(primary):
        best = primary.loc[primary["ksr_all"].idxmax()]
        print(f"\nprimary metric (ksr_all, k=10, refresh=letter): best is {best['setup']} at {best['ksr_all']:.1%}")
    print(f"\nWrote {path.relative_to(ROOT)} and results/per_message/")


if __name__ == "__main__":
    main()
