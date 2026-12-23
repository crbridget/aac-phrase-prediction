#!/usr/bin/env python3
"""Clean an imessage-exporter .txt thread into one message per row.

Input:  a thread exported by imessage-exporter in txt format, e.g.
        raw/sister_texts/<handle>.txt
Output (in --out-dir, default data/processed/):
    messages.csv      every message from both people, in order, with
                      the cleaned text and a `kind` column
    review.md         things to check by hand: long outliers, words not
                      in the dictionary (possible autocomplete slips),
                      and spelling fixes that were applied

Hand-maintained inputs (optional, in data/):
    local.json        personal settings kept out of git:
                        {"thread": "raw/sister_texts/<handle>.txt",
                         "her": "<her sender name in the export>"}
                      thread is relative to the repo root; both can be
                      overridden with the thread argument and --her
    spelling_map.csv  columns `wrong,right`; applied as whole-word,
                      case-insensitive replacements to her messages
    exclude.txt       one message id per line (from messages.csv) to
                      drop, e.g. long messages she didn't write herself

Everything stays local. Standard library only. The logic lives in
aac/cleaning/; this file is only the command line.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from aac.cleaning.fixes import load_exclude, load_spelling_map  # noqa: E402
from aac.cleaning.outputs import summary_lines, write_outputs  # noqa: E402
from aac.cleaning.pipeline import clean  # noqa: E402


LOCAL_CONFIG = ROOT / "data" / "local.json"


def local_setting(key: str, flag: str) -> str:
    """A value from data/local.json, which is kept out of git because it names people."""
    config = json.loads(LOCAL_CONFIG.read_text(encoding="utf-8")) if LOCAL_CONFIG.exists() else {}
    if not config.get(key):
        sys.exit(f"No {key} given. Pass {flag}, or set {key!r} in {LOCAL_CONFIG}.")
    return config[key]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("thread", type=Path, nargs="?",
                    help="imessage-exporter .txt file for the 1:1 thread "
                         "(default: thread in data/local.json)")
    ap.add_argument("--her", help="her sender name as it appears in the export "
                                  "(default: her in data/local.json)")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--spelling-map", type=Path, default=ROOT / "data" / "spelling_map.csv")
    ap.add_argument("--exclude", type=Path, default=ROOT / "data" / "exclude.txt")
    ap.add_argument("--long-words", type=int, default=10,
                    help="flag her messages at least this long for review")
    a = ap.parse_args()
    if a.thread is None:
        a.thread = Path(local_setting("thread", "the thread path"))
        if not a.thread.is_absolute():
            a.thread = ROOT / a.thread
    if a.her is None:
        a.her = local_setting("her", "--her")

    spelling = load_spelling_map(a.spelling_map)
    msgs = clean(a.thread, a.her, spelling, load_exclude(a.exclude))
    if not any(m.sender == a.her for m in msgs):
        senders = Counter(m.sender for m in msgs).most_common()
        sys.exit(f"No messages from {a.her!r}. Senders found: {senders}")
    write_outputs(msgs, a.her, a.out_dir, a.long_words, spelling)

    print("\n".join(summary_lines(msgs, a.her)))
    print(f"Wrote {a.out_dir}/messages.csv, review.md", file=sys.stderr)


if __name__ == "__main__":
    main()
