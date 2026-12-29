"""Read a thread exported by imessage-exporter in txt format.

Everything specific to that export format lives here: timestamps,
nested replies, tapbacks, edits, attachments and system lines.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from ..text import URL_RE, normalize

# "Oct 25, 2020  9:57:35 PM" plus an optional "(Read by ...)" suffix.
TS_RE = re.compile(r"^([A-Z][a-z]{2} [ \d]\d, \d{4} +\d{1,2}:\d{2}:\d{2} [AP]M)(.*)$")
TS_FMT = "%b %d, %Y %I:%M:%S %p"
INDENTED_TS_RE = re.compile(r"^\s+[A-Z][a-z]{2} [ \d]\d, \d{4} +\d{1,2}:\d{2}:\d{2} [AP]M")
TAPBACK_RE = re.compile(r"^\s+\S+ by .+$")  # "    Loved by Me"
EDIT_LATER_RE = re.compile(r"^Edited .+? later: (.*)$")
EDIT_TO_RE = re.compile(r"^Edited to [“\"](.*)[”\"]\s*$")

ATTACHMENT_EXTS = (
    "jpg jpeg png heic heics heif gif mov mp4 m4v caf m4a mp3 aac amr pdf "
    "pluginpayloadattachment vcf webp tiff"
).split()
# "IMG_0672.jpeg", "Audio Message.caf", "/Users/.../Attachments/..."
ATTACHMENT_RE = re.compile(
    r"^(?:/\S.*|[\w .()-]+\.(?:{}))$".format("|".join(ATTACHMENT_EXTS)), re.IGNORECASE
)
SYSTEM_LINES = {
    "Started sharing location!",
    "Stopped sharing location!",
    "This message responded to an earlier message.",
    "Tapbacks:",
}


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


def merge_nested(top: list[Message], nested: list[Message]) -> list[Message]:
    """Nested replies normally also appear on their own in the thread.
    Keep one only if it doesn't, so nothing is lost or doubled."""
    seen = {(m.ts, m.sender, normalize(m.raw)) for m in top}
    extra = [n for n in nested if (n.ts, n.sender, normalize(n.raw)) not in seen]
    return sorted(top + extra, key=lambda m: m.ts)


def apply_standalone_edits(msgs: list[Message]) -> list[Message]:
    """A standalone "Edited to “…”" message replaces that sender's last message."""
    out: list[Message] = []
    for m in msgs:
        e = EDIT_TO_RE.match(m.raw.strip())
        if e:
            prev = next((p for p in reversed(out) if p.sender == m.sender), None)
            if prev is not None:
                prev.raw, prev.edited = e.group(1), True
            continue
        out.append(m)
    return out


def parse_thread(path: Path) -> list[Message]:
    """Read an export file into messages with `raw` text, in time order."""
    top = split_blocks(path.read_text(encoding="utf-8").splitlines())
    nested: list[Message] = []
    for m in top:
        nested.extend(pull_nested(m))
        strip_body(m)
    for n in nested:
        strip_body(n)
    return apply_standalone_edits(merge_nested(top, nested))
