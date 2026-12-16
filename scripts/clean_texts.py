#!/usr/bin/env python3
"""Clean an imessage-exporter .txt thread into one message per row.

Input:  a thread exported by imessage-exporter in txt format, e.g.
        raw/sister_texts/<handle>.txt
Output (in --out-dir, default data/processed/):
    messages.csv      every message from both people, in order, with
                      the cleaned text and a `kind` column
    her_phrases.csv   her distinct text messages with counts, first and
                      last use: the starting point for the phrase bank
    review.md         things to check by hand: long outliers, words not
                      in the dictionary (possible autocomplete slips),
                      and spelling fixes that were applied

Hand-maintained inputs (optional, in data/):
    spelling_map.csv  columns `wrong,right`; applied as whole-word,
                      case-insensitive replacements to her messages
    exclude.txt       one message id per line (from messages.csv) to
                      drop, e.g. long messages she didn't write herself

Everything stays local. Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

# "Oct 25, 2020  9:57:35 PM" plus an optional "(Read by ...)" suffix.
TS_RE = re.compile(r"^([A-Z][a-z]{2} [ \d]\d, \d{4} +\d{1,2}:\d{2}:\d{2} [AP]M)(.*)$")
TS_FMT = "%b %d, %Y %I:%M:%S %p"
INDENTED_TS_RE = re.compile(r"^\s+[A-Z][a-z]{2} [ \d]\d, \d{4} +\d{1,2}:\d{2}:\d{2} [AP]M")
TAPBACK_RE = re.compile(r"^\s+\S+ by .+$")  # "    Loved by Me"
EDIT_LATER_RE = re.compile(r"^Edited .+? later: (.*)$")
EDIT_TO_RE = re.compile(r"^Edited to [“\"](.*)[”\"]\s*$")
URL_RE = re.compile(r"https?://\S+")

ATTACHMENT_EXTS = (
    "jpg jpeg png heic heics heif gif mov mp4 m4v caf m4a mp3 aac amr pdf "
    "pluginpayloadattachment vcf webp tiff"
).split()
# "IMG_0672.jpeg", "Audio Message.caf", "/Users/.../Attachments/..."
ATTACHMENT_RE = re.compile(
    r"^(?:/\S.*|[\w .()-]+\.(?:%s))$" % "|".join(ATTACHMENT_EXTS), re.IGNORECASE
)
SYSTEM_LINES = {
    "Started sharing location!",
    "Stopped sharing location!",
    "This message responded to an earlier message.",
    "Tapbacks:",
}

QUOTE_MAP = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})


@dataclass
class Message:
    ts: datetime
    sender: str
    lines: list[str] = field(default_factory=list)
    nested: bool = False  # a reply the exporter nested inside another message

    id: str = ""
    raw: str = ""
    text: str = ""
    kind: str = ""
    n_attachments: int = 0
    edited: bool = False
    has_url: bool = False
    fixes: list[str] = field(default_factory=list)


def parse_ts(s: str) -> datetime:
    return datetime.strptime(re.sub(r" +", " ", s.strip()), TS_FMT)


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

def split_blocks(lines: list[str]) -> list[Message]:
    """Split the file into messages at each column-0 timestamp line.

    A message body runs until the next column-0 timestamp, not the next
    blank line, because her messages sometimes contain blank lines.
    """
    msgs: list[Message] = []
    cur: Message | None = None
    i = 0
    while i < len(lines):
        line = lines[i]
        m = TS_RE.match(line)
        if m:
            rest = m.group(2).strip()
            if rest.endswith("unsent a message!"):
                cur = None  # skip; nothing to keep
            elif i + 1 < len(lines):
                cur = Message(ts=parse_ts(m.group(1)), sender=lines[i + 1].strip())
                msgs.append(cur)
                i += 1  # consume sender line
        elif cur is not None:
            cur.lines.append(line)
        i += 1
    return msgs


def pull_nested(msg: Message) -> list[Message]:
    """Remove reply blocks the exporter indented inside a message.

    Shape:   <4 spaces><timestamp>
             <4 spaces><sender>
             <4 spaces><text>...
    The block ends at the first line that is blank or not indented.
    """
    kept, nested = [], []
    i = 0
    L = msg.lines
    while i < len(L):
        if INDENTED_TS_RE.match(L[i]) and i + 1 < len(L):
            n = Message(ts=parse_ts(TS_RE.match(L[i].strip()).group(1)),
                        sender=L[i + 1].strip(), nested=True)
            i += 2
            while i < len(L) and L[i].startswith("    ") and L[i].strip():
                n.lines.append(L[i].strip())
                i += 1
            nested.append(n)
            continue
        kept.append(L[i])
        i += 1
    msg.lines = kept
    return nested


def strip_body(msg: Message) -> None:
    """Remove tapbacks, system lines and attachments; apply edits."""
    body: list[str] = []
    in_tapbacks = False
    edit_text = None
    for line in msg.lines:
        s = line.strip()
        if s == "Tapbacks:":
            in_tapbacks = True
            continue
        if in_tapbacks:
            if TAPBACK_RE.match(line):
                continue
            in_tapbacks = False
        if s in SYSTEM_LINES:
            continue
        m = EDIT_LATER_RE.match(s)
        if m:
            edit_text = m.group(1)
            continue
        if URL_RE.search(s):
            msg.has_url = True  # checked first: image URLs end in .jpg too
        elif ATTACHMENT_RE.match(s):
            msg.n_attachments += 1
            continue
        body.append(line)

    if edit_text is not None:
        # The original line is exported as "<timestamp> <original text>";
        # the last "Edited ... later:" line is what the reader ended up seeing.
        msg.edited = True
        body = [edit_text]

    msg.raw = "\n".join(body).strip("\n")


def normalize(text: str) -> str:
    text = text.translate(QUOTE_MAP)
    text = re.sub(r"\s+", " ", text)  # her runs of spaces and blank lines
    return text.strip()


def is_emoji_only(text: str) -> bool:
    return bool(text) and not any(
        unicodedata.category(c)[0] in ("L", "N") for c in text
    )


def classify(msg: Message) -> str:
    if msg.has_url:
        return "link"  # shared links carry pasted preview text, not her words
    if not msg.text:
        return "attachment" if msg.n_attachments else "system"
    if is_emoji_only(msg.text):
        return "emoji"
    return "text"


# --------------------------------------------------------------------------
# Hand-maintained fixes
# --------------------------------------------------------------------------

def load_spelling_map(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {r["wrong"].strip().lower(): r["right"].strip()
                for r in csv.DictReader(f) if r.get("wrong", "").strip()}


def apply_spelling(text: str, spelling: dict[str, str]) -> tuple[str, list[str]]:
    fixes: list[str] = []
    if not spelling:
        return text, fixes
    pattern = re.compile(
        r"\b(%s)\b" % "|".join(re.escape(w) for w in sorted(spelling, key=len, reverse=True)),
        re.IGNORECASE,
    )

    def sub(m: re.Match) -> str:
        right = spelling[m.group(0).lower()]
        if m.group(0)[0].isupper():
            right = right[0].upper() + right[1:]  # "Ceriod" -> "Period"
        fixes.append(f"{m.group(0)}→{right}")
        return right

    return pattern.sub(sub, text), fixes


def load_exclude(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {l.split("#")[0].strip() for l in path.read_text().splitlines()} - {""}


def load_dictionary() -> set[str]:
    p = Path("/usr/share/dict/words")
    return {w.lower() for w in p.read_text().split()} if p.exists() else set()


WORD_RE = re.compile(r"[A-Za-z']+")


def in_dictionary(w: str, dictionary: set[str]) -> bool:
    """/usr/share/dict/words has no plurals, verb forms or contractions."""
    w = re.sub(r"(n't|'s|'ll|'re|'ve|'d|'m)$", "", w)
    if w in dictionary or w in {"i", "im", "ok", "okay", "mom", "dad"}:
        return True
    for suf, add in (("ies", "y"), ("es", ""), ("s", ""), ("ed", ""), ("ed", "e"),
                     ("d", ""), ("ing", ""), ("ing", "e"), ("ers", ""), ("er", "")):
        if w.endswith(suf) and w[: -len(suf)] + add in dictionary:
            return True
    # doubled consonant: "shopping" -> "shop"
    return bool(re.search(r"(.)\1(ing|ed)$", w)) and w[:-len(re.search(r"(ing|ed)$", w).group()) - 1] in dictionary


def words(text: str) -> list[str]:
    return [w.strip("'").lower() for w in WORD_RE.findall(text) if w.strip("'")]


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def clean(path: Path, her: str, spelling: dict[str, str], exclude: set[str]) -> list[Message]:
    lines = path.read_text(encoding="utf-8").splitlines()
    top = split_blocks(lines)

    nested: list[Message] = []
    for m in top:
        nested.extend(pull_nested(m))
        strip_body(m)
    for n in nested:
        strip_body(n)

    # Nested replies normally also appear on their own in the thread.
    # Keep one only if it doesn't, so nothing is lost or doubled.
    seen = {(m.ts, m.sender, normalize(m.raw)) for m in top}
    extra = [n for n in nested if (n.ts, n.sender, normalize(n.raw)) not in seen]
    msgs = sorted(top + extra, key=lambda m: m.ts)

    # A standalone "Edited to “…”" message replaces that sender's last message.
    out: list[Message] = []
    for m in msgs:
        e = EDIT_TO_RE.match(m.raw.strip())
        if e:
            prev = next((p for p in reversed(out) if p.sender == m.sender), None)
            if prev is not None:
                prev.raw, prev.edited = e.group(1), True
            continue
        out.append(m)

    for idx, m in enumerate(out):
        m.id = f"m{idx:05d}"
        m.text = normalize(m.raw)
        if m.sender == her and m.text and not m.has_url:
            m.text, m.fixes = apply_spelling(m.text, spelling)
        m.kind = "excluded" if m.id in exclude else classify(m)
    return out


def write_outputs(msgs: list[Message], her: str, out_dir: Path, long_words: int,
                  spelling: dict[str, str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "messages.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "timestamp", "sender", "is_her", "kind", "text",
                    "n_words", "n_attachments", "edited", "nested_reply",
                    "spelling_fixes", "raw"])
        for m in msgs:
            w.writerow([m.id, m.ts.isoformat(), m.sender, int(m.sender == her),
                        m.kind, m.text, len(words(m.text)), m.n_attachments,
                        int(m.edited), int(m.nested), "; ".join(m.fixes), m.raw])

    hers = [m for m in msgs if m.sender == her and m.kind == "text"]
    groups: dict[str, list[Message]] = {}
    for m in hers:
        groups.setdefault(m.text, []).append(m)
    with (out_dir / "her_phrases.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "count", "first_used", "last_used", "n_words"])
        for text, ms in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            w.writerow([text, len(ms), ms[0].ts.date().isoformat(),
                        ms[-1].ts.date().isoformat(), len(words(text))])

    # ---- review report
    # Targets in the spelling map are known words (e.g. "CP" for cerebral palsy).
    dictionary = load_dictionary() | {v.lower() for v in spelling.values()}
    oov = Counter(w for m in hers for w in words(m.text)
                  if dictionary and not in_dictionary(w, dictionary) and len(w) > 1)
    long_msgs = sorted((m for m in hers if len(words(m.text)) >= long_words),
                       key=lambda m: -len(words(m.text)))
    fixed = [m for m in msgs if m.fixes]

    all_hers = [m for m in msgs if m.sender == her]
    kinds = Counter(m.kind for m in all_hers)
    n_words = [len(words(m.text)) for m in hers]
    vocab = {w for m in hers for w in words(m.text)}
    median = sorted(n_words)[len(n_words) // 2] if n_words else 0

    r = ["# Cleaning review", "",
         f"Her messages: {len(all_hers)} "
         + "(" + ", ".join(f"{k} {v}" for k, v in kinds.most_common()) + ")",
         f"Text messages: {len(hers)}, distinct: {len(groups)}, "
         f"words: {sum(n_words)}, vocabulary: {len(vocab)}, median length: {median}",
         f"Years: " + ", ".join(f"{y} {c}" for y, c in sorted(Counter(m.ts.year for m in hers).items())),
         "", f"## Long messages (≥ {long_words} words): confirm she wrote them",
         "Add the id to data/exclude.txt to drop one.", ""]
    r += [f"- `{m.id}` {m.ts.date()} ({len(words(m.text))} words): {m.text[:200]}" for m in long_msgs] or ["- none"]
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
    (out_dir / "review.md").write_text("\n".join(r) + "\n", encoding="utf-8")

    print(r[2]); print(r[3]); print(r[4])
    print(f"Wrote {out_dir}/messages.csv, her_phrases.csv, review.md", file=sys.stderr)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("thread", type=Path, help="imessage-exporter .txt file for the 1:1 thread")
    ap.add_argument("--her", default="charlotte👯‍♀️",
                    help="her sender name as it appears in the export")
    ap.add_argument("--out-dir", type=Path, default=root / "data" / "processed")
    ap.add_argument("--spelling-map", type=Path, default=root / "data" / "spelling_map.csv")
    ap.add_argument("--exclude", type=Path, default=root / "data" / "exclude.txt")
    ap.add_argument("--long-words", type=int, default=10,
                    help="flag her messages at least this long for review")
    a = ap.parse_args()

    spelling = load_spelling_map(a.spelling_map)
    msgs = clean(a.thread, a.her, spelling, load_exclude(a.exclude))
    if not any(m.sender == a.her for m in msgs):
        senders = Counter(m.sender for m in msgs).most_common()
        sys.exit(f"No messages from {a.her!r}. Senders found: {senders}")
    write_outputs(msgs, a.her, a.out_dir, a.long_words, spelling)


if __name__ == "__main__":
    main()
