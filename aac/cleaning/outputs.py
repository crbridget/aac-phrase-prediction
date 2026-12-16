"""Write messages.csv, her_phrases.csv and review.md."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from .fixes import in_dictionary, load_dictionary
from .imessage import Message
from .text import words


def her_text_messages(msgs: list[Message], her: str) -> list[Message]:
    return [m for m in msgs if m.sender == her and m.kind == "text"]


def group_phrases(hers: list[Message]) -> dict[str, list[Message]]:
    groups: dict[str, list[Message]] = {}
    for m in hers:
        groups.setdefault(m.text, []).append(m)
    return groups


def write_messages_csv(msgs: list[Message], her: str, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "timestamp", "sender", "is_her", "kind", "text",
                    "n_words", "n_attachments", "edited", "nested_reply",
                    "spelling_fixes", "raw"])
        for m in msgs:
            w.writerow([m.id, m.ts.isoformat(), m.sender, int(m.sender == her),
                        m.kind, m.text, len(words(m.text)), m.n_attachments,
                        int(m.edited), int(m.nested), "; ".join(m.fixes), m.raw])


def write_phrases_csv(groups: dict[str, list[Message]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "count", "first_used", "last_used", "n_words"])
        for text, ms in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            w.writerow([text, len(ms), ms[0].ts.date().isoformat(),
                        ms[-1].ts.date().isoformat(), len(words(text))])


def summary_lines(msgs: list[Message], her: str) -> list[str]:
    hers = her_text_messages(msgs, her)
    kinds = Counter(m.kind for m in msgs if m.sender == her)
    n_words = [len(words(m.text)) for m in hers]
    vocab = {w for m in hers for w in words(m.text)}
    median = sorted(n_words)[len(n_words) // 2] if n_words else 0
    years = Counter(m.ts.year for m in hers)
    return [
        f"Her messages: {sum(kinds.values())} "
        + "(" + ", ".join(f"{k} {v}" for k, v in kinds.most_common()) + ")",
        f"Text messages: {len(hers)}, distinct: {len(group_phrases(hers))}, "
        f"words: {sum(n_words)}, vocabulary: {len(vocab)}, median length: {median}",
        "Years: " + ", ".join(f"{y} {c}" for y, c in sorted(years.items())),
    ]


def review_lines(msgs: list[Message], her: str, long_words: int,
                 spelling: dict[str, str]) -> list[str]:
    hers = her_text_messages(msgs, her)
    # Targets in the spelling map are known words (e.g. "CP" for cerebral palsy).
    dictionary = load_dictionary() | {v.lower() for v in spelling.values()}
    oov = Counter(w for m in hers for w in words(m.text)
                  if dictionary and not in_dictionary(w, dictionary) and len(w) > 1)
    long_msgs = sorted((m for m in hers if len(words(m.text)) >= long_words),
                       key=lambda m: -len(words(m.text)))
    fixed = [m for m in msgs if m.fixes]

    r = ["# Cleaning review", "", *summary_lines(msgs, her),
         "", f"## Long messages (≥ {long_words} words): confirm she wrote them",
         "Add the id to data/exclude.txt to drop one.", ""]
    r += [f"- `{m.id}` {m.ts.date()} ({len(words(m.text))} words): {m.text[:200]}"
          for m in long_msgs] or ["- none"]
    r += ["", "## Words not in the dictionary",
          "Possible autocomplete slips. Add real fixes to data/spelling_map.csv (`wrong,right`).",
          "Names and slang will show up here too; ignore those.", ""]
    for w_, c in oov.most_common():
        ex = next(m.text for m in hers if w_ in words(m.text))
        r.append(f"- **{w_}** ×{c}: {ex[:120]}")
    if not oov:
        r.append("- none" if dictionary else "- (no /usr/share/dict/words found)")
    r += ["", "## Spelling fixes applied", ""]
    r += [f"- `{m.id}` {'; '.join(m.fixes)}: {m.text[:120]}" for m in fixed] or ["- none"]
    return r


def write_outputs(msgs: list[Message], her: str, out_dir: Path, long_words: int,
                  spelling: dict[str, str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    write_messages_csv(msgs, her, out_dir / "messages.csv")
    write_phrases_csv(group_phrases(her_text_messages(msgs, her)), out_dir / "her_phrases.csv")
    review = review_lines(msgs, her, long_words, spelling)
    (out_dir / "review.md").write_text("\n".join(review) + "\n", encoding="utf-8")
