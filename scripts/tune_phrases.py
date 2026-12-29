"""Try phrase bank settings on val and rank them by the primary metric.

Grid: MIN_COUNT x recency half-life x phrase slots (with unigram words),
plus the phrase bank alone. Scored on val only, at k=10 with suggestions
refreshing after every letter: the primary metric. Test is never touched.

Pick the winner, set it in aac/phrases.py (and the slots in evaluate.py's
setups), then re-run build_phrases.py.

Writes results/tuning_phrases.csv (numbers only, no messages).
"""

import argparse
from itertools import product
from pathlib import Path

import pandas as pd

from aac.evaluation import evaluate
from aac.evaluation.setups import build_setups
from aac.phrases import HALF_LIFE_DAYS, MIN_COUNT

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "splits"
OUT = ROOT / "results" / "tuning_phrases.csv"

MIN_COUNTS = [1, 2, 3]
HALF_LIVES = [None, 730, 365, 180, 90, 30]  # None: no fading, rank by count
SLOTS = [2, 4, 6]
K, REFRESH = 10, "letter"


def main():
    argparse.ArgumentParser(description=__doc__.split("\n\n")[0]).parse_args()
    train = pd.read_csv(SPLITS / "train.csv")
    val = pd.read_csv(SPLITS / "val.csv").fillna({"text": ""}).to_dict("records")
    names = ["phrase_bank"] + [f"phrase_bank+unigram:{s}" for s in SLOTS]

    rows = []
    for min_count, hl in product(MIN_COUNTS, HALF_LIVES):
        for predictor in build_setups(names, train, min_count, hl):
            summary, _ = evaluate(predictor, val, K, REFRESH)
            rows.append({"min_count": min_count, "half_life": hl or 0, **summary})

    table = pd.DataFrame(rows).sort_values(["ksr_all", "ksr_seen"], ascending=False)
    OUT.parent.mkdir(exist_ok=True)
    table.to_csv(OUT, index=False)

    cols = ["setup", "min_count", "half_life", "ksr_all", "ksr_seen", "ksr_new", "acc_all"]
    mixed = table[table["setup"] != "phrase_bank"]
    print(f"val, k={K}, refresh={REFRESH}. half_life 0 = no fading.\n")
    print("top 10 settings, phrases + words:")
    print(mixed.head(10)[cols].to_string(index=False))
    print("\nphrase bank alone, best 5:")
    print(table[table["setup"] == "phrase_bank"].head(5)[cols].to_string(index=False))

    current = mixed[(mixed["min_count"] == MIN_COUNT) & (mixed["half_life"] == (HALF_LIFE_DAYS or 0))]
    best, cur = mixed.iloc[0], current.iloc[0]
    print(f"\ncurrent settings (min_count={MIN_COUNT}, half_life={HALF_LIFE_DAYS}): "
          f"best is {cur['setup']} at {cur['ksr_all']:.1%}")
    print(f"best overall: {best['setup']}, min_count={best['min_count']}, "
          f"half_life={best['half_life'] or 'none'} at {best['ksr_all']:.1%}")
    print(f"\nWrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
