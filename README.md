GPT
====

This folder contains a **minimal, modular GPT implementation** using PyTorch.
It is inspired by projects like `nanochat` but is intentionally simpler and
focused on being easy to understand and extend.

### Layout

- `gpt/` – core model code
  - `config.py` – GPT configuration dataclass and presets.
  - `model.py` – Transformer blocks and the `GPT` model.
- `data/` – tokenization + dataset helpers
  - `core.py` – `Tokenizer`, `TextDataset`, and text loading/tokenization.
- `training/` – training loops and CLI entry point
  - `train.py` – CLI and helper functions for training/eval.
  - (You can later add notebooks, sampling scripts, etc. here.)

---

### Quickstart

1. Create a virtualenv and install dependencies:

```bash
cd GPT
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Run a tiny overfit-on-a-file experiment:

```bash
python -m GPT.training.train --data-path=./sample.txt --epochs=2 --model-size=tiny
```

---

### Where to get data

The training script expects **one plain text file** and treats it as a long stream
of characters/tokens:

- **Local toy data**:
  - Create a small file directly: `echo "some text..." > sample.txt`.
  - Good for sanity-checking that the model can overfit tiny data.
- **Own corpus**:
  - Concatenate files into one text file, for example:

```bash
cat notes/*.txt > corpus.txt
python -m GPT.training.train --data-path=./corpus.txt --epochs=3 --model-size=small
```

- **Public datasets**:
  - Download any text dataset (e.g. from Hugging Face Datasets) and dump it to a
    single `.txt` file, then point `--data-path` to it.
  - For research-grade setups, you could follow ideas from projects like
    [`nanochat`](https://github.com/karpathy/nanochat) later, but this repo keeps
    data handling minimal on purpose.

Internally, `data/core.py`:

- uses `Tokenizer` (prefers `tiktoken` GPT-2 BPE, with a character-level fallback),
- turns the full text into a sequence of token ids,
- wraps it in `TextDataset(block_size=...)` for next-token prediction.


