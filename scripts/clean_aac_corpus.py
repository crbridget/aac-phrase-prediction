"""Clean the downloaded AAC corpora into one message per row.

Input: the corpus files as downloaded into raw/ (see CORPORA). Missing
corpora are skipped with a note.

    Imagine  https://aactext.org/imagine/  aac_comm.zip unzipped into raw/aac_comm/
             Vertanen & Kristensson, EMNLP 2011. CC BY 4.0.
    COMM2    https://aactext.org/comm2/    comm2.zip unzipped into raw/aac_comm/comm2/
             Vertanen, ASSETS 2013 (poster); multilingual release in Vertanen,
             MRL workshop at EMNLP 2026. CC BY 4.0. Test sets only:
               comm2          en/comm2.json: the 1,506 crowd-written messages
                              with spelling and punctuation fixed by Llama 4
               comm2_concise  en/comm2_aac.json: shorter rewrites by Llama 4.
                              LLM-written and sometimes changes the meaning
                              ("How are you doing today?" -> "I'm fine."):
                              a secondary result only.

Output: data/external/<corpus>.csv with columns
    id             <corpus>_<split>_<line number or the source's id>
    corpus, split  train / dev / test, as the authors split them
    text           normalized like her messages (text.normalize); repeats kept
    n_words        len(text.words(text))
    seen_in_train  1 if the same words appear in the training data, as in
                   her splits, so the evaluation harness can read them. For
                   test-only corpora (COMM2) that's Imagine train, which the
                   general models train on.

data/ is gitignored, so nothing downloaded is committed.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from aac.text import match_key, normalize, words

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "raw"
OUT = ROOT / "data" / "external"

TRAIN_CORPUS = "imagine"  # training data for corpora that have no train split

# corpus -> {split: file under raw/}
CORPORA = {
    "imagine": {
        "train": "aac_comm/sent_train_aac.txt",
        "dev": "aac_comm/sent_dev_aac.txt",
        "test": "aac_comm/sent_test_aac.txt",
    },
    "comm2": {
        "test": "aac_comm/comm2/en/comm2.json",
    },
    "comm2_concise": {
        "test": "aac_comm/comm2/en/comm2_aac.json",
    },
}


def read_messages(path: Path) -> list[tuple[str, str]]:
    """(source id, text) pairs from a .txt file (one per line) or a COMM2 .json file."""
    if path.suffix == ".json":
        return [(m["id"].rsplit("_", 1)[-1], m["text"])
                for m in json.loads(path.read_text(encoding="utf-8"))]
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return [(f"{i:05d}", line) for i, line in enumerate(lines, start=1)]


def clean_corpus(name: str, files: dict[str, str], train_keys: set[str] | None = None
                 ) -> pd.DataFrame | None:
    missing = [f for f in files.values() if not (RAW / f).exists()]
    if missing:
        print(f"{name}: skipped, missing {', '.join('raw/' + f for f in missing)}")
        return None

    rows = []
    for split, rel in files.items():
        for source_id, line in read_messages(RAW / rel):
            text = normalize(line)
            if not words(text):
                continue  # nothing to type
            rows.append({"id": f"{name}_{split}_{source_id}", "corpus": name, "split": split,
                         "text": text, "n_words": len(words(text))})
    df = pd.DataFrame(rows)
    if "train" in files:
        train_keys = set(df.loc[df["split"] == "train", "text"].map(match_key))
    df["seen_in_train"] = df["text"].map(match_key).isin(train_keys).astype(int)
    return df


def main():
    argparse.ArgumentParser(description=__doc__.split("\n\n")[0]).parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    shared_train = None  # TRAIN_CORPUS's train messages, for test-only corpora
    for name, files in CORPORA.items():
        if "train" not in files and shared_train is None:
            print(f"{name}: skipped, needs {TRAIN_CORPUS} for seen_in_train")
            continue
        df = clean_corpus(name, files, shared_train)
        if df is None:
            continue
        if name == TRAIN_CORPUS:
            shared_train = set(df.loc[df["split"] == "train", "text"].map(match_key))
        path = OUT / f"{name}.csv"
        df.to_csv(path, index=False)
        print(f"{name}: wrote {path.relative_to(ROOT)}")
        for split, g in df.groupby("split", sort=False):
            repeats = len(g) - g["text"].map(match_key).nunique()
            train_name = "train" if "train" in files else f"{TRAIN_CORPUS} train"
            seen = f", {g['seen_in_train'].sum()} also in {train_name}" if split != "train" else ""
            print(f"  {split:5} {len(g):5} messages, {repeats} repeats, "
                  f"median {int(g['n_words'].median())} words{seen}")


if __name__ == "__main__":
    main()
