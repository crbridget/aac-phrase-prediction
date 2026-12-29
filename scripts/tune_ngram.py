"""Tune the n-gram baselines on val and rank them by the primary metric.

Grid: n-gram order x blend weight lam (0 = AAC n-gram only, 1 = hers only)
x phrase slots (0 = words only). Scored on her val split only, at k=10 with
suggestions refreshing after every letter. Test is never touched. The
phrase bank uses the settings in aac/phrases.py.

Pick the winner, set NGRAM_ORDER and BLEND_LAMBDA in aac/evaluation/setups.py,
then score it on test with evaluate.py.

Writes results/tuning_ngram.csv (numbers only, no messages).
"""

import argparse
from pathlib import Path

import pandas as pd

from aac.evaluation import evaluate
from aac.evaluation.predictors import Mixed
from aac.evaluation.setups import build_setups, ngram_models, word_predictor

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "splits"
AAC = ROOT / "data" / "external" / "imagine.csv"
OUT = ROOT / "results" / "tuning_ngram.csv"

ORDERS = [2, 3, 4]
LAMBDAS = [round(x * 0.1, 1) for x in range(11)]
SLOTS = [0, 2, 4, 6, 8]
K, REFRESH = 10, "letter"


def main():
    argparse.ArgumentParser(description=__doc__.split("\n\n")[0]).parse_args()
    if not AAC.exists():
        raise SystemExit("Missing data/external/imagine.csv: run clean_aac_corpus.py first.")
    train = pd.read_csv(SPLITS / "train.csv")
    aac = pd.read_csv(AAC)
    aac = aac[aac["split"] == "train"]
    val = pd.read_csv(SPLITS / "val.csv").fillna({"text": ""}).to_dict("records")
    phrases, = build_setups(["phrase_bank"], train)

    rows = []
    for order in ORDERS:
        models = ngram_models(train["text"].fillna(""), aac["text"].fillna(""), order)
        for lam in LAMBDAS:
            words = word_predictor("ngram_blend", models, order, lam)
            for slots in SLOTS:
                predictor = Mixed(phrases, words, slots) if slots else words
                summary, _ = evaluate(predictor, val, K, REFRESH)
                rows.append({"order": order, "lam": lam, "phrase_slots": slots, **summary})

    table = pd.DataFrame(rows).sort_values(["ksr_all", "ksr_new"], ascending=False)
    OUT.parent.mkdir(exist_ok=True)
    table.to_csv(OUT, index=False)

    cols = ["order", "lam", "phrase_slots", "ksr_all", "ksr_seen", "ksr_new", "acc_all"]
    print(f"val, k={K}, refresh={REFRESH}. lam = weight on her n-gram "
          "(0 = AAC only, 1 = hers only); phrase_slots 0 = words only.\n")
    print("top 10:")
    print(table.head(10)[cols].to_string(index=False))

    words_only = table[table["phrase_slots"] == 0]
    print("\nn-gram alone (no phrases), best lam per order:")
    print(words_only.loc[words_only.groupby("order")["ksr_all"].idxmax()][cols].to_string(index=False))

    print("\nby lam, order 3, best phrase slots for each:")
    o3 = table[table["order"] == 3]
    print(o3.loc[o3.groupby("lam")["ksr_all"].idxmax()].sort_values("lam")[cols].to_string(index=False))

    best = table.iloc[0]
    print(f"\nbest: order={best['order']}, lam={best['lam']}, phrase_slots={best['phrase_slots']} "
          f"at {best['ksr_all']:.1%}")
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
