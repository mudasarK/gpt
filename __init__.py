"""
Minimal, modular GPT package.

Public entrypoints:
- GPTConfig, GPT under `GPT.gpt`
- Tokenizer/TextDataset under `GPT.data`
- Training helpers under `GPT.training`
"""

from .gpt import GPTConfig, GPT

__all__ = ["GPTConfig", "GPT"]


