"""Builds her phrase bank from train.csv, or from all her messages with --all.

The logic and its settings (HALF_LIFE_DAYS, MIN_COUNT, WORD_RATIO) live in
aac/phrases.py; tune them on val with tune_phrases.py.
"""

import argparse
from pathlib import Path

import pandas as pd

from aac.phrases import build_phrase_bank

WORD_KIND = "text"    # kind value for messages with words

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
SPLITS = ROOT / "data" / "splits"


def load(use_all):
    """Her text messages and the output path for this mode."""
    if use_all:
        messages = pd.read_csv(DATA / "messages.csv")
        messages["is_her"] = messages["is_her"].astype(str).str.lower().isin(["1", "true"])
        messages = messages[messages["is_her"] & (messages["kind"] == WORD_KIND)]
        return messages[["id", "timestamp", "text"]].copy(), DATA / "phrases_all.csv"
    train = pd.read_csv(SPLITS / "train.csv")
    return train[["id", "timestamp", "text"]].copy(), SPLITS / "phrases_train.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--all", action="store_true", help="use all her messages (app version)")
    args = parser.parse_args()

    msgs, out_path = load(args.all)
    phrases, merges = build_phrase_bank(msgs)
    phrases.to_csv(out_path, index=False)

    print(f"{len(msgs)} messages -> {len(phrases)} phrases, written to {out_path.relative_to(ROOT)}")
    print(f"\nmerged {len(merges)} near-duplicates (check these):")
    for k, v in sorted(merges.items()):
        print(f"  {k!r} -> {v!r}")
    print("\ntop 20:")
    print(phrases.head(20)[["text", "count", "score", "last_used"]].to_string(index=False))


if __name__ == "__main__":
    main()
