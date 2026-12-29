"""Time candidate language models for next-word prediction on this computer.

For each model and device, times the top 10 next words (WordScorer.top) out of
every candidate word (her train words plus Imagine train's):
    word_start_ms  a new word: a pass over the message so far, plus scoring the
                   few multi-piece words that could make the top 10
    letter_ms      each letter typed after that: mostly filtering, sometimes a
                   few more words to score
    all_words_ms   scoring every word in full, for comparison

Her iPad will be slower than this Mac: compare against the latency budget with a
margin (the plan's budget is 150 ms per prediction on her iPad).

Downloads the models from Hugging Face on first run. No data is uploaded.
"""

import argparse
import statistics
import time
from pathlib import Path

import pandas as pd
import torch

from aac.models.lm import WordScorer
from aac.text import units

ROOT = Path(__file__).resolve().parent.parent
MODELS = ["HuggingFaceTB/SmolLM2-135M", "HuggingFaceTB/SmolLM2-360M", "Qwen/Qwen2.5-0.5B"]
CONTEXTS = [[], ["i"], ["charlotte", "i", "need", "a"],
            ["i", "will", "make", "an", "appointment", "for", "the", "covid"]]
LETTERS = ["s", "st", "sta", "c", "a"]  # letters typed after the word starts
BUDGET_MS = 150


def p95(xs):
    """95th percentile: the slow case, beaten by only 1 in 20."""
    return sorted(xs)[int(0.95 * (len(xs) - 1))]


def candidate_words() -> list[str]:
    """The words the harness ranks: her train messages plus Imagine train."""
    her = pd.read_csv(ROOT / "data" / "splits" / "train.csv")["text"].fillna("")
    aac = pd.read_csv(ROOT / "data" / "external" / "imagine.csv")
    aac = aac[aac["split"] == "train"]["text"].fillna("")
    return sorted({u for t in list(her) + list(aac) for u in units(t)})


def time_ms(fn, runs: int) -> list[float]:
    """Milliseconds for each of `runs` calls to fn."""
    out = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        if torch.backends.mps.is_available():
            torch.mps.synchronize()
        out.append((time.perf_counter() - t0) * 1000)
    return out


def main():
    """Time each model on each device and print one table."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--devices", nargs="+", default=["mps", "cpu"])
    parser.add_argument("--runs", type=int, default=5, help="timed runs per context")
    args = parser.parse_args()

    words = candidate_words()
    print(f"{len(words)} candidate words\n")
    rows = []
    for name in args.models:
        for device in args.devices:
            if device == "mps" and not torch.backends.mps.is_available():
                continue
            scorer = WordScorer(name, words, device=device)
            n_params = sum(p.numel() for p in scorer.model.parameters()) / 1e6
            for ctx in CONTEXTS:  # warm up
                scorer.scores(ctx)
            start, letter, full = [], [], []
            for _ in range(args.runs):
                for ctx in CONTEXTS:  # each context differs from the last, so nothing is cached
                    start += time_ms(lambda s=scorer, c=ctx: s.top(c, "", 10), 1)
                    for partial in LETTERS:
                        letter += time_ms(lambda s=scorer, c=ctx, p=partial: s.top(c, p, 10), 1)
            for ctx in CONTEXTS:
                full += time_ms(lambda s=scorer, c=ctx: s.scores(c), 1)
            rows.append({
                "model": name.split("/")[-1], "params_M": round(n_params), "device": device,
                "multi_piece_words": scorer.n_multi_piece(),
                "word_start_ms": round(statistics.median(start), 1),
                "word_start_p95_ms": round(p95(start), 1),
                "letter_ms": round(statistics.median(letter), 1),
                "letter_p95_ms": round(p95(letter), 1),
                "all_words_ms": round(statistics.median(full), 1),
            })
            print(pd.DataFrame(rows[-1:]).to_string(index=False, header=len(rows) == 1))
            del scorer
            if device == "mps":
                torch.mps.empty_cache()

    print(f"\nbudget on her iPad: {BUDGET_MS} ms per prediction")


if __name__ == "__main__":
    main()
