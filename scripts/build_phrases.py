"""Builds her phrase bank from train.csv, or from all her messages with --all."""

import argparse
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd
from aac.text import match_key, words

HALF_LIFE_DAYS = 365  # a use this many days before the latest message counts half
WORD_RATIO = 0.75  # difflib similarity between the one differing word
MIN_COUNT = 2         # drop phrases used fewer times than this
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


def is_variant(a, b):
    """Same words except one, and that one is a close spelling."""
    wa, wb = a.split(), b.split()
    if len(wa) != len(wb):
        return False
    diffs = [(x, y) for x, y in zip(wa, wb) if x != y]
    return len(diffs) == 1 and SequenceMatcher(None, *diffs[0]).ratio() >= WORD_RATIO


def merge_near_duplicates(counts):
    """Map each key to a more common key it's a spelling variant of, or to itself."""
    canon, kept = {}, []
    for key in sorted(counts, key=lambda k: (-counts[k], k)):  # most common first
        match = next((k for k in kept if is_variant(key, k)), None)
        canon[key] = match or key
        if match is None:
            kept.append(key)
    return canon


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="use all her messages (app version)")
    args = parser.parse_args()

    msgs, out_path = load(args.all)
    msgs["timestamp"] = pd.to_datetime(msgs["timestamp"])
    msgs["key"] = msgs["text"].fillna("").map(match_key)
    msgs = msgs[msgs["key"] != ""]

    # merge spelling variants into the more common key
    canon = merge_near_duplicates(Counter(msgs["key"]))
    merges = {k: v for k, v in canon.items() if k != v}
    msgs["key"] = msgs["key"].map(canon)

    # recency weight: relative to the latest input message, so train never sees later dates
    latest = msgs["timestamp"].max()
    age_days = (latest - msgs["timestamp"]).dt.days
    msgs["weight"] = 0.5 ** (age_days / HALF_LIFE_DAYS)

    rows = []
    for key, g in msgs.groupby("key"):
        spellings = g.groupby("text")["timestamp"].agg(["count", "max"])
        text = spellings.sort_values(["count", "max"], ascending=False).index[0]  # most used, then most recent
        rows.append({
            "key": key,
            "text": text,
            "count": len(g),
            "score": round(g["weight"].sum(), 3),
            "first_used": g["timestamp"].min().date().isoformat(),
            "last_used": g["timestamp"].max().date().isoformat(),
            "n_words": len(words(text)),
            "n_spellings": len(spellings),
        })

    phrases = pd.DataFrame(rows)
    phrases = phrases[phrases["count"] >= MIN_COUNT]
    phrases = phrases.sort_values(["score", "count"], ascending=False).reset_index(drop=True)
    phrases.to_csv(out_path, index=False)

    print(f"{len(msgs)} messages -> {len(phrases)} phrases, written to {out_path.relative_to(ROOT)}")
    print(f"\nmerged {len(merges)} near-duplicates (check these):")
    for k, v in sorted(merges.items()):
        print(f"  {k!r} -> {v!r}")
    print("\ntop 20:")
    print(phrases.head(20)[["text", "count", "score", "last_used"]].to_string(index=False))


if __name__ == "__main__":
    main()