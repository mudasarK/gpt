from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    import tiktoken  # type: ignore
except Exception:  # pragma: no cover - optional dep
    tiktoken = None


@dataclass
class Tokenizer:
    """Simple tokenizer wrapper with tiktoken + char fallback."""

    encoder: object
    is_char_level: bool
    vocab_size: int

    @staticmethod
    def build(text: str, model_name: str = "gpt2") -> "Tokenizer":
        if tiktoken is not None:
            enc = tiktoken.get_encoding(model_name)
            return Tokenizer(encoder=enc, is_char_level=False, vocab_size=enc.n_vocab)

        # character-level fallback
        vocab = sorted(set(text))
        stoi = {ch: i for i, ch in enumerate(vocab)}
        itos = {i: ch for ch, i in stoi.items()}

        class CharEncoder:
            def encode(self, s: str) -> list[int]:
                return [stoi[c] for c in s]

            def decode(self, ids: list[int]) -> str:
                return "".join(itos[i] for i in ids)

        enc = CharEncoder()
        return Tokenizer(encoder=enc, is_char_level=True, vocab_size=len(vocab))

    def encode(self, text: str) -> list[int]:
        if hasattr(self.encoder, "encode"):
            return self.encoder.encode(text)
        raise RuntimeError("Encoder does not implement encode.")

    def decode(self, ids: list[int]) -> str:
        if hasattr(self.encoder, "decode"):
            return self.encoder.decode(ids)
        raise RuntimeError("Encoder does not implement decode.")


class TextDataset(Dataset):
    """Simple contiguous text dataset for next-token prediction."""

    def __init__(self, data: np.ndarray, block_size: int) -> None:
        assert data.ndim == 1
        self.data = data
        self.block_size = block_size

    def __len__(self) -> int:  # type: ignore[override]
        return len(self.data) - self.block_size

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:  # type: ignore[override]
        x = torch.from_numpy(
            self.data[idx : idx + self.block_size].astype(np.int64)
        )
        y = torch.from_numpy(
            self.data[idx + 1 : idx + 1 + self.block_size].astype(np.int64)
        )
        return x, y


def load_text_file(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def tokenize_text(
    text: str, tokenizer: Optional[Tokenizer] = None
) -> Tuple[np.ndarray, Tokenizer]:
    if tokenizer is None:
        tokenizer = Tokenizer.build(text)
    ids = tokenizer.encode(text)
    return np.array(ids, dtype=np.int64), tokenizer

