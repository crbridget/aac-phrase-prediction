"""LoRA fine-tune a small language model on AAC messages (step 6).

LoRA freezes the pretrained model and trains small extra matrices beside its
layers (a few percent of the weights), so it is quick on a laptop and can't
forget much of what the model already knows.

Each message is trained in the exact format the scorer reads (models.lm):
the start token, its units (lowercase words and numbers) joined by spaces,
then the end token. The model learns to predict every next piece.

Trains on Imagine train; after each epoch, the loss on Imagine dev picks the
best epoch, which is saved. Her messages are never used unless --her is
given, and her val and test splits never are.

    uv run scripts/finetune_lm.py                 # Imagine only
    uv run scripts/finetune_lm.py --her           # Imagine + her train messages

Writes models/lora/<name>/: the adapter and info.json (settings, dev loss per
epoch). models/ is kept out of git: an adapter trained with --her has learned
from her messages.

Then score it on her val:

    uv run scripts/evaluate.py --setups lm phrase_bank+lm:4 --lm-adapter models/lora/<name>
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from aac.evaluation.setups import LM_MODEL
from aac.models.lm import best_device, context_ids
from aac.text import units

ROOT = Path(__file__).resolve().parent.parent
AAC = ROOT / "data" / "external" / "imagine.csv"
HER_TRAIN = ROOT / "data" / "splits" / "train.csv"
OUT = ROOT / "models" / "lora"


def encode(tok, texts) -> list[list[int]]:
    """Token ids per message: start token, units joined by spaces, end token.
    Messages with no units (emoji only) are skipped."""
    out = []
    for t in texts:
        u = units(t)
        if u:
            out.append(context_ids(tok, u) + [tok.eos_token_id])
    return out


def batches(seqs, size, shuffle, rng):
    """Split the messages into lists of `size`, in a new random order each call if shuffle."""
    order = list(range(len(seqs)))
    if shuffle:
        rng.shuffle(order)
    for s in range(0, len(order), size):
        yield [seqs[i] for i in order[s:s + size]]


def collate(batch, pad_id, device):
    """Pad a batch of messages to one length and move it to the device.

    Returns input ids, labels (what to predict) and the attention mask. Padding
    and the start token get label -100, which the loss skips.
    """
    n = max(len(b) for b in batch)
    ids = torch.full((len(batch), n), pad_id)
    labels = torch.full((len(batch), n), -100)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        ids[i, :len(b)] = torch.tensor(b)
        labels[i, :len(b)] = torch.tensor(b)
        mask[i, :len(b)] = 1
    labels[:, 0] = -100  # the start token isn't predicted
    return ids.to(device), labels.to(device), mask.to(device)


@torch.no_grad()
def dev_loss(model, seqs, size, pad_id, device) -> float:
    """Average loss per predicted token on the dev messages."""
    model.eval()
    total, count = 0.0, 0
    for batch in batches(seqs, size, False, None):
        ids, labels, mask = collate(batch, pad_id, device)
        n = (labels[:, 1:] != -100).sum().item()
        total += model(input_ids=ids, attention_mask=mask, labels=labels).loss.item() * n
        count += n
    model.train()
    return total / count


def main():
    """Train, keep the epoch with the lowest dev loss, and save it with its settings."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default=LM_MODEL)
    parser.add_argument("--her", action="store_true", help="also train on her train messages")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank: size of the extra matrices")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", help="output folder name (default from the settings)")
    args = parser.parse_args()

    if not AAC.exists():
        raise SystemExit("No data/external/imagine.csv: run clean_aac_corpus.py first.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = best_device()

    aac = pd.read_csv(AAC).fillna({"text": ""})
    train_texts = list(aac.loc[aac["split"] == "train", "text"])
    dev_texts = list(aac.loc[aac["split"] == "dev", "text"])
    if args.her:
        train_texts += list(pd.read_csv(HER_TRAIN)["text"].fillna(""))

    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    train, dev = encode(tok, train_texts), encode(tok, dev_texts)

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                      target_modules="all-linear", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora).to(device)
    model.train()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    short = args.model.split("/")[-1].lower()
    name = args.name or f"{short}_{'imagine+her' if args.her else 'imagine'}_r{args.rank}_lr{args.lr:g}"
    out = OUT / name
    print(f"{len(train)} train / {len(dev)} dev messages on {device}; "
          f"training {trainable / 1e6:.1f}M of {total / 1e6:.0f}M weights ({trainable / total:.1%})")

    steps = args.epochs * math.ceil(len(train) / args.batch)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1 - s / steps)  # linear decay to 0

    history = [{"epoch": 0, "dev_loss": dev_loss(model, dev, 64, pad_id, device)}]
    print(f"epoch 0  dev loss {history[0]['dev_loss']:.3f}  (pretrained, no fine-tuning)")
    best = history[0]["dev_loss"]
    for epoch in range(1, args.epochs + 1):
        start, total_loss, n = time.time(), 0.0, 0
        for batch in batches(train, args.batch, True, rng):
            ids, labels, mask = collate(batch, pad_id, device)
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            total_loss, n = total_loss + loss.item(), n + 1
        d = dev_loss(model, dev, 64, pad_id, device)
        history.append({"epoch": epoch, "train_loss": total_loss / n, "dev_loss": d})
        saved = d < best
        if saved:  # keep the epoch with the lowest dev loss
            best = d
            model.save_pretrained(out)
        print(f"epoch {epoch}  train loss {total_loss / n:.3f}  dev loss {d:.3f}  "
              f"({time.time() - start:.0f}s){'  saved' if saved else ''}")

    if best == history[0]["dev_loss"]:
        raise SystemExit("Fine-tuning never beat the pretrained model on dev; nothing saved.")
    best_epoch = min(history, key=lambda h: h["dev_loss"])["epoch"]
    info = {"base_model": args.model, "her": args.her, "epochs": args.epochs, "lr": args.lr,
            "rank": args.rank, "batch": args.batch, "seed": args.seed,
            "best_epoch": best_epoch, "history": history}
    (out / "info.json").write_text(json.dumps(info, indent=2))
    print(f"\nBest: epoch {best_epoch}, dev loss {best:.3f}. Wrote {out.relative_to(ROOT)}/")
    print(f"Score it: uv run scripts/evaluate.py --lm-adapter {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
