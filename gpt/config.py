from dataclasses import dataclass


@dataclass
class GPTConfig:
    """Configuration for a GPT-style Transformer language model."""

    vocab_size: int
    block_size: int

    n_layer: int = 8
    n_head: int = 8
    d_model: int = 512
    d_ff: int = 2048

    dropout: float = 0.1
    bias: bool = True  # use bias in Linear/LayerNorm like GPT-2

    @staticmethod
    def tiny(vocab_size: int, block_size: int) -> "GPTConfig":
        """Very small config suitable for CPU experiments and quick tests."""
        return GPTConfig(
            vocab_size=vocab_size,
            block_size=block_size,
            n_layer=4,
            n_head=4,
            d_model=256,
            d_ff=1024,
            dropout=0.1,
        )

    @staticmethod
    def small(vocab_size: int, block_size: int) -> "GPTConfig":
        """Small config loosely reminiscent of GPT-2 small, but cheaper."""
        return GPTConfig(
            vocab_size=vocab_size,
            block_size=block_size,
            n_layer=8,
            n_head=8,
            d_model=512,
            d_ff=2048,
            dropout=0.1,
        )

