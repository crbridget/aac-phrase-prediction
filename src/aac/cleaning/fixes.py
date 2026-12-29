"""Hand-maintained fixes and the dictionary check behind review.md.

    data/spelling_map.csv  columns `wrong,right`; whole-word,
                           case-insensitive replacements in her messages
    data/exclude.txt       message ids (from messages.csv) to drop
"""

from __future__ import annotations

import csv
import re
from pathlib import Path


def load_spelling_map(path: Path) -> dict[str, str]:
    """ 
    Loads spelling map, turning it from CSV to dictionary.
    Input: spelling map csv path (path)
    Output: dictionary where key is mispelled word and value is correctly spelled word (dict)
    """
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {r["wrong"].strip().lower(): r["right"].strip()
                for r in csv.DictReader(f) if r.get("wrong", "").strip()}


def apply_spelling(text: str, spelling: dict[str, str]) -> tuple[str, list[str]]:
    """
    Applies spelling fix to word using spelling dict. 
    Input: word to be fixed (str) and spelling map (dict)
    Ouput: tuple with word with new correct spelling (str) and list showing fix (e.g. 'bridet→Bridget') 
    """
    fixes: list[str] = []
    if not spelling:
        return text, fixes
    pattern = re.compile(
        r"\b({})\b".format("|".join(re.escape(w) for w in sorted(spelling, key=len, reverse=True))),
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
    return {line.split("#")[0].strip() for line in path.read_text().splitlines()} - {""}


def load_dictionary() -> set[str]:
    p = Path("/usr/share/dict/words")
    return {w.lower() for w in p.read_text().split()} if p.exists() else set()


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
    m = re.search(r"(.)\1(ing|ed)$", w)
    return bool(m) and w[: -len(m.group(2)) - 1] in dictionary


if __name__ == "__main__":
    spelling_map = load_spelling_map( Path("data") / "spelling_map.csv")

    print(apply_spelling('ceriod', spelling_map))