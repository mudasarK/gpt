import argparse
from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from GPT.gpt import GPTConfig, GPT
from GPT.data import TextDataset, load_text_file, tokenize_text


def create_dataloaders(
    data_path: Path,
    block_size: int,
    batch_size: int,
    val_fraction: float = 0.1,
) -> Tuple[DataLoader, DataLoader, int]:
    text = load_text_file(str(data_path))
    token_ids, tokenizer = tokenize_text(text)

    dataset = TextDataset(token_ids, block_size=block_size)
    n_val = int(len(dataset) * val_fraction)
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, tokenizer.vocab_size


def train_one_epoch(
    model: GPT,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0

    for x, y in tqdm(loader, desc="train", leave=False):
        x = x.to(device)
        y = y.to(device)

        _, loss = model(x, y)
        assert loss is not None

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)

    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model: GPT, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        _, loss = model(x, y)
        assert loss is not None
        total_loss += loss.item() * x.size(0)

    return total_loss / len(loader.dataset)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a minimal GPT on text.")
    parser.add_argument(
        "--data-path",
        type=str,
        required=True,
        help="Path to a plain text file to train on.",
    )
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument(
        "--lr", type=float, default=3e-4, help="Learning rate for AdamW."
    )
    parser.add_argument(
        "--model-size",
        choices=["tiny", "small"],
        default="tiny",
        help="Preset model size.",
    )

    args = parser.parse_args()

    data_path = Path(args.data_path)
    if not data_path.is_file():
        raise SystemExit(f"data-path does not exist: {data_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, vocab_size = create_dataloaders(
        data_path=data_path,
        block_size=args.block_size,
        batch_size=args.batch_size,
    )

    if args.model_size == "tiny":
        config = GPTConfig.tiny(vocab_size=vocab_size, block_size=args.block_size)
    else:
        config = GPTConfig.small(vocab_size=vocab_size, block_size=args.block_size)

    model = GPT(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss = evaluate(model, val_loader, device)
        print(
            f"epoch {epoch}/{args.epochs} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f}"
        )


if __name__ == "__main__":
    main()

