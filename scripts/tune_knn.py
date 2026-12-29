"""Tune the kNN-LM mixing weight on her val and Imagine dev.

lam is the weight on the kNN votes from her train messages (0 = the
fine-tuned LM alone). Each lam is scored as phrase_bank+lm_knn:4, the main
setup's layout, at k=10 with suggestions refreshing after every letter, on:

    val           her held-out messages: does it know her better?
    imagine_dev   general AAC messages: does it still phrase things well?

Her messages are limited by how hard typing is for her, so don't pick lam
on val alone: a good lam raises val (especially new messages) without
dropping imagine_dev. Test sets are never touched.

Pick a lam, set KNN_LAMBDA in aac/evaluation/setups.py.

Writes results/tuning_knn.csv (numbers only, no messages).
Takes about 6-7 minutes per lam.
"""

import argparse
from pathlib import Path

import pandas as pd

from aac.evaluation import evaluate
from aac.evaluation.predictors import Mixed
from aac.evaluation.setups import LM_ADAPTER, build_setups, lm_predictor

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "splits"
AAC = ROOT / "data" / "external" / "imagine.csv"
OUT = ROOT / "results" / "tuning_knn.csv"

LAMBDAS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7]
PHRASE_SLOTS = 4
K, REFRESH = 10, "letter"


def main():
    """Score each lam on both splits, save the table and print it."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--lams", nargs="+", type=float, default=LAMBDAS)
    args = parser.parse_args()
    adapter = ROOT / LM_ADAPTER
    if not AAC.exists() or not adapter.exists():
        raise SystemExit("Needs data/external/imagine.csv (clean_aac_corpus.py) and "
                         f"{LM_ADAPTER} (finetune_lm.py --her).")

    train = pd.read_csv(SPLITS / "train.csv")
    aac = pd.read_csv(AAC).fillna({"text": ""})
    splits = {
        "val": pd.read_csv(SPLITS / "val.csv").fillna({"text": ""}).to_dict("records"),
        "imagine_dev": aac[aac["split"] == "dev"].to_dict("records"),
    }
    phrases, = build_setups(["phrase_bank"], train)
    # one model and datastore for every lam: only the mixing weight changes
    words = lm_predictor(train, aac[aac["split"] == "train"], "", str(adapter), knn_lam=0.0)
    scorer, datastore = words.scorer, words.scorer.knn
    print(f"datastore: {len(datastore)} moments from {len(train)} of her train messages\n")

    rows = []
    for lam in args.lams:
        scorer.use_knn(datastore if lam else None, lam)
        predictor = Mixed(phrases, words, PHRASE_SLOTS)
        row = {"lam": lam}
        for split, messages in splits.items():
            summary, _ = evaluate(predictor, messages, K, REFRESH)
            for m in ("ksr_all", "ksr_seen", "ksr_new", "median_ms"):
                row[f"{split}_{m}"] = summary[m]
        rows.append(row)
        print(f"lam {lam:g}: val {row['val_ksr_all']:.1%} (new {row['val_ksr_new']:.1%}), "
              f"imagine_dev {row['imagine_dev_ksr_all']:.1%}, "
              f"{row['val_median_ms']:.0f} ms median", flush=True)

    table = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    table.to_csv(OUT, index=False)
    print(f"\nWrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
