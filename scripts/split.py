""" Splits messages.csv into train, testing, and validation sets. """

from pathlib import Path

import pandas as pd

from aac.text import match_key

VAL_START = "2026-06-01"   # val: Jun 1 to Aug 31
TEST_START = "2026-09-01"  # test: Sep 1 onward
WORD_KIND = "text"         # kind value for messages with words

ROOT = Path(__file__).resolve().parent.parent  # repo root, if split.py is in a subfolder
DATA = ROOT / "data" / "processed"
SPLITS = ROOT / "data" / "splits"
SPLITS.mkdir(parents=True, exist_ok=True)  # create if missing

messages = pd.read_csv(DATA / "messages.csv")
messages["timestamp"] = pd.to_datetime(messages["timestamp"])
messages["is_her"] = messages["is_her"].astype(str).str.lower().isin(["1", "true"])
messages = messages.sort_values(["timestamp", "id"]).reset_index(drop=True)

# split by date
messages["split"] = "train"
messages.loc[messages["timestamp"] >= VAL_START, "split"] = "val"
messages.loc[messages["timestamp"] >= TEST_START, "split"] = "test"

# prev_id: the row before
messages["prev_id"] = messages["id"].shift(1)

by_id = messages.set_index("id")
messages["prev_text"] = messages["prev_id"].map(by_id["text"])
messages["prev_is_her"] = messages["prev_id"].map(by_id["is_her"]).astype("Int64")

# seen_in_train: same words as one of her train messages
is_her_words = messages["is_her"] & (messages["kind"] == WORD_KIND)
train_texts = set(messages.loc[is_her_words & (messages["split"] == "train"), "text"].map(match_key))
messages["seen_in_train"] = messages["text"].fillna("").map(match_key).isin(train_texts).astype(int)

messages.to_csv(SPLITS / "messages_split.csv", index=False)  # for debugging, regenerate anytime

her_words = messages[is_her_words]
COLS = ["id", "timestamp", "text", "prev_text", "prev_is_her", "seen_in_train"]  # same for every split
for split in ["train", "val", "test"]:
    rows = her_words[her_words["split"] == split]
    rows[COLS].to_csv(SPLITS / f"{split}.csv", index=False)
    print(f"{split}: {len(rows)} messages")

test = her_words[her_words["split"] == "test"]
print(f"test seen in train: {test['seen_in_train'].sum()} of {len(test)}")