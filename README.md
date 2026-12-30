# AAC phrase prediction

Personalized word and phrase prediction for **AAC** (augmentative and alternative
communication): a typing app for someone who can't speak, here a nonverbal user
with cerebral palsy for whom typing is slow and tiring. As she types, the app
suggests her own frequent phrases and likely next words, so a message takes
fewer taps, and then speaks it aloud.

![CI](https://github.com/crbridget/aac-phrase-prediction/actions/workflows/ci.yml/badge.svg)

```
 ┌───────────────────────────────────────────────┐
 │  I want pizza▌             [⌫ Undo] [🔊 Speak] │
 ├───────────────────────────────────────────────┤
 │  yes  │  no  │  want  │  help  │  stop         │  core words (never move)
 ├───────────────────────────────────────────────┤
 │ I want pizza for dinner │ to │ a │ you │ ...   │  her phrases + next words
 ├───────────────────────────────────────────────┤
 │  q w e r t y u i o p  ...  [   space   ] [⌫]  │  big keys
 └───────────────────────────────────────────────┘
```

## How it works

```
 her texts (iMessage export)          public AAC corpora (Imagine, COMM2)
          │                                        │
   scripts/clean_texts.py                 scripts/clean_aac_corpus.py
   parse, clean, normalize                         │
          │                                        │
   scripts/split.py                                │
   train / val / test by date                      │
          │                                        │
          ├────────────┬───────────────────────────┤
          ▼            ▼                           ▼
     phrase bank    n-gram models           fine-tuned language model
     (phrases.py)   (models/ngram.py)       (models/lm.py, scripts/finetune_lm.py)
     her repeated   Kneser-Ney, hand-       SmolLM2-135M + LoRA, ranks ~2,300
     messages       written in numpy        candidate words in ~40 ms
          │            │                           │
          └────────────┴─────────┬─────────────────┘
                                 ▼
                       predictors + setups  (evaluation/)
                       e.g. "phrase_bank+lm:4" = 4 phrase slots + words
                          │                  │
                          ▼                  ▼
                evaluation harness       web app (app/)
                simulate typing          FastAPI + HTML/JS keyboard
                held-out messages        scripts/demo.py
```

1. **Data.** Her text messages are parsed from an iMessage export and cleaned:
   attachments, reactions and emoji-only messages are dropped, and text is
   normalized to the words that would be spoken. The messages are split by date,
   so the model is always tested on messages written *after* everything it
   learned from.
2. **Phrase bank.** She repeats herself a lot, so her messages are grouped into
   phrases (near-duplicates such as typos are merged) and ranked by how often and
   how recently she used them.
3. **Word prediction.** Three generations of models:
   - interpolated **Kneser-Ney n-grams**, written from scratch with numpy, trained
     on her messages and on an AAC corpus, and blended;
   - a small **language model** (SmolLM2-135M) **fine-tuned with LoRA** on AAC
     sentences and her messages. It scores whole candidate words (summing their
     subword pieces), with an exact top-k search that reuses the model's
     key-value cache, so a prediction takes about 40 ms;
   - a **kNN-LM** that boosts words she used next in similar past moments.
4. **Evaluation.** A harness replays held-out messages one tap at a time and
   counts the taps saved (see below).
5. **App.** A FastAPI server wraps the predictor; an iPad-style page calls it
   after every tap and speaks the message.

## Evaluation

The harness simulates her typing each held-out message: at every step it either
types a letter or taps a suggestion that matches what comes next. The rules were
fixed before any results, so the winner isn't picked by whatever looks best.

- **Keystroke savings (KSR)** = 1 − taps used / taps to type every letter.
  Primary metric: KSR with 10 suggestions, refreshed after every letter.
- **Time saved** (secondary): research on word prediction for people with motor
  impairments (Koester & Levine) found reading the suggestions can cancel the taps
  saved. So each time the suggestions change, a look costs time too.
- **Two test sets.** Her messages show how well a setup knows her. But they're
  limited by how hard typing is for her, so a setup could score well by copying
  her phrasing. A public AAC corpus (Imagine) checks it still suggests
  well-phrased messages.

| Setup | KSR, her val | KSR, Imagine dev | Time saved @5, her val | Time saved @5, Imagine dev |
|---|---|---|---|---|
| phrase bank alone | 47.1% | 2.4% | 34.0% | −8.7% |
| n-gram, AAC corpus | 47.9% | 60.4% | 3.1% | 22.9% |
| n-gram, blend (her + AAC) | 66.1% | 55.6% | 37.1% | 13.0% |
| phrase bank + n-gram blend | **70.5%** | 55.1% | **42.4%** | 8.8% |
| LM, not fine-tuned | 49.9% | 57.6% | – | – |
| LM, fine-tuned on AAC | 53.8% | 65.0% | – | – |
| LM, fine-tuned on AAC + her | 61.0% | **65.1%** | 27.4% | **32.3%** |
| **phrase bank + fine-tuned LM (main)** | 68.9% | 64.4% | **42.2%** | 27.9% |

What the numbers say:

- **The phrase bank matters most for her:** one tap can say a whole message.
- **The fine-tuned LM is the better all-rounder.** It nearly matches the n-gram
  setup on her messages and is about 9 points better on general AAC messages (19
  points on time saved), so it's the main setup.
- **5 suggestions beat 10 on time** for every setup, even though 10 save more
  taps: each extra button costs reading time.
- **Tried, and didn't help (yet):** a kNN-LM over her messages (+1 point on hers,
  −1.5 on general), and reading the other person's last message first (no change
  without training on reply pairs).

Val scores are used for choosing; the test sets are kept for final scores.

## Privacy

Her messages never leave the computer and are never committed: `data/`, `raw/`,
`models/` (her fine-tuned adapter) and per-message results are git-ignored, and
local settings like the contact's thread live in an ignored `data/local.json`.
The app listens on `127.0.0.1` only. `--lan` (for testing on her iPad) requires a
secret link. `--public` runs with **no private data**: a fake sample of messages
(`sample/messages.csv`) and a model fine-tuned on the public corpus only.

## Usage log

The evaluation simulates a perfect typist; `--log` records the real thing. Each
message she writes, with every tap (letter, space, undo, pick, core word,
Speak) and its timing, goes into a local SQLite file, `data/usage.db`
(git-ignored, like her messages; the public demo logs to its own file):

```
sessions   one row per server run: mode, prediction setup
messages   one row per message: text, taps, taps to type every letter, seconds
events     one row per tap: kind, ms since the first tap, grid slot for picks
```

From these, `scripts/usage_report.py` (or `GET /api/usage`) gives the real
versions of the harness metrics: keystroke savings, words per minute, which
grid slots she actually picks, and her seconds per tap, which replaces the
harness's assumed 1.5 s. Logging is off unless the app starts with `--log`,
and the page shows "logging" in its badge while it is on.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Python 3.10.

```bash
uv sync
uv run pytest                       # 46 tests: typing simulation, n-grams, API, usage log
uv run scripts/demo.py --public     # the app, with no private data
```

The app needs the public Imagine corpus (`scripts/clean_aac_corpus.py`) and,
for the LM, an adapter from `scripts/finetune_lm.py`; without one it falls back
to the n-gram setup. API docs are at `/api/docs`.

The pipeline, for her data:

```bash
uv run scripts/clean_texts.py       # iMessage export -> data/processed/
uv run scripts/split.py             # train / val / test by date
uv run scripts/clean_aac_corpus.py  # public AAC corpora -> data/external/
uv run scripts/finetune_lm.py --her # LoRA fine-tune (about 5 min on an M4 Mac)
uv run scripts/evaluate.py          # score setups on her val + Imagine dev
uv run scripts/demo.py              # the app, on her data
uv run scripts/demo.py --log        # ...and log real use to data/usage.db
uv run scripts/usage_report.py      # real savings and speed from that log
```

## Layout

```
src/aac/
  text.py              normalizing: what counts as a word, what gets spoken
  cleaning/            iMessage export parsing and cleaning
  phrases.py           the phrase bank
  models/
    ngram.py           Kneser-Ney n-grams (numpy)
    lm.py              WordScorer: ranks candidate words with a causal LM
    knn.py             kNN-LM datastore
  evaluation/
    predictors.py      the Predictor interface and its implementations
    setups.py          builds predictors by name, e.g. "phrase_bank+lm:4"
    harness.py         the typing simulation and metrics
  app/
    server.py          FastAPI: /api/predict, /api/health, the page
    schemas.py         request/response models
    build.py           loads data and builds the predictor (private/public)
    usage.py           the SQLite usage log (--log)
    static/index.html  the keyboard page
scripts/               one entry point per pipeline step
tests/                 hand-counted typing simulations, n-gram checks, API and log tests
results/               scores (numbers only, no messages)
```

## Next

- Run the predictor on the iPad itself (MLX or Core ML), and make it faster by
  computing only the tokens the candidate words use.
- Turn a few letters or a keyword into a whole sentence, ranked by the LM.
- Fine-tune on reply pairs so the app can use what the other person just said.
- A pilot with her speech-language pathologist, measuring real time per message
  with the usage log.
