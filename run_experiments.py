"""CS728 PA2: Information-bottleneck experiments on CLINC150.

Runs every required bottleneck width for Parts 1--3 and creates
outputs/results.json and outputs/accuracy_comparison.png.
"""
import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup


WIDTHS = (8, 32, 64, 128)
NUM_LABELS = 150


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class MLP(nn.Module):
    """Two-layer MLP required for the encoder and decoder in Parts 2/3."""
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(input_dim, 512), nn.GELU(), nn.Linear(512, output_dim))

    def forward(self, x):
        return self.layers(x)


class IBClassifier(nn.Module):
    def __init__(self, width: int, variant: str, model_name: str, noise_std: float):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.variant, self.noise_std = variant, noise_std
        if variant == "part1":
            self.down_project = MLP(hidden, width)
        else:
            self.down_project, self.up_project = MLP(hidden, width), MLP(width, hidden)
        self.classifier = nn.Linear(width, NUM_LABELS)

    def forward(self, input_ids, attention_mask):
        cls = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        z = self.down_project(cls)
        # Noise is deliberately active only in training mode (Part 3).
        z_for_tasks = z + torch.randn_like(z) * self.noise_std if self.variant == "part3" and self.training else z
        logits = self.classifier(z_for_tasks)
        reconstruction = self.up_project(z_for_tasks) if self.variant != "part1" else None
        return logits, reconstruction, cls


@dataclass
class Result:
    part: str
    width: int
    test_accuracy: float
    best_validation_accuracy: float
    best_epoch: int
    test_loss: float


def make_loaders(model_name, batch_size, max_length, workers):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    dataset = load_dataset("DeepPavlov/clinc150")

    def normalize_label(batch):
        normalized = []
        for value in batch["label"]:
            try:
                label = int(value)
            except (TypeError, ValueError):
                label = -1
            normalized.append(label if 0 <= label < NUM_LABELS else -1)
        return {"label": normalized}

    def tokenize(batch):
        return tokenizer(batch["utterance"], truncation=True, padding="max_length", max_length=max_length)
    dataset = dataset.map(normalize_label, batched=True)
    before_counts = {split: len(dataset[split]) for split in dataset}
    dataset = dataset.filter(lambda item: 0 <= item["label"] < NUM_LABELS)
    for split in dataset:
        dropped = before_counts[split] - len(dataset[split])
        if dropped:
            print(f"Filtered {dropped} invalid labels from {split} split.")
    dataset = dataset.map(tokenize, batched=True, remove_columns=["utterance"])
    dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])
    kwargs = dict(batch_size=batch_size, num_workers=workers, pin_memory=torch.cuda.is_available())
    return (DataLoader(dataset["train"], shuffle=True, **kwargs),
            DataLoader(dataset["validation"], **kwargs), DataLoader(dataset["test"], **kwargs))


def prepare_batch(batch, device):
    batch = {k: v.to(device) for k, v in batch.items()}
    batch["label"] = batch["label"].long()
    invalid = (batch["label"] < 0) | (batch["label"] >= NUM_LABELS)
    if invalid.any():
        bad_labels = batch["label"][invalid]
        raise ValueError(
            "Found invalid label(s) in batch: "
            f"min={bad_labels.min().item()}, max={bad_labels.max().item()}, "
            f"count={bad_labels.numel()}"
        )
    return batch


def score(model, loader, device, reconstruction_weight):
    model.eval(); correct = count = 0; total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            batch = prepare_batch(batch, device)
            logits, reconstructed, cls = model(batch["input_ids"], batch["attention_mask"])
            loss = nn.functional.cross_entropy(logits, batch["label"])
            if reconstructed is not None:
                loss = loss + reconstruction_weight * nn.functional.mse_loss(reconstructed, cls)
            total_loss += loss.item() * len(batch["label"])
            correct += (logits.argmax(1) == batch["label"]).sum().item(); count += len(batch["label"])
    return total_loss / count, correct / count


def run_one(part, width, loaders, args, device):
    train_loader, val_loader, test_loader = loaders
    seed_everything(args.seed)
    model = IBClassifier(width, part, args.model, args.noise_std).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * args.warmup_ratio), steps)
    best_acc, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in tqdm(train_loader, desc=f"{part}, width={width}, epoch={epoch}", leave=False):
            batch = prepare_batch(batch, device)
            logits, reconstructed, cls = model(batch["input_ids"], batch["attention_mask"])
            loss = nn.functional.cross_entropy(logits, batch["label"])
            if reconstructed is not None:
                loss = loss + args.reconstruction_weight * nn.functional.mse_loss(reconstructed, cls)
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step(); scheduler.step()
        _, val_acc = score(model, val_loader, device, args.reconstruction_weight)
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    test_loss, test_acc = score(model, test_loader, device, args.reconstruction_weight)
    return Result(part, width, test_acc, best_acc, best_epoch, test_loss)


def plot_accuracy(results, output):
    labels = {"part1": "Part 1: bottleneck", "part2": "Part 2: reconstruction", "part3": "Part 3: reconstruction + noise"}
    plt.figure(figsize=(8, 5))
    for part in labels:
        subset = sorted((r for r in results if r.part == part), key=lambda r: r.width)
        if not subset:
            continue
        plt.plot([r.width for r in subset], [100*r.test_accuracy for r in subset], marker="o", linewidth=2, label=labels[part])
    plt.xscale("symlog", linthresh=8); plt.xticks(WIDTHS, WIDTHS)
    plt.xlabel("Bottleneck width"); plt.ylabel("Test accuracy (%)"); plt.title("CLINC150: information bottleneck comparison")
    plt.grid(alpha=.3); plt.legend(); plt.tight_layout(); plt.savefig(output, dpi=200); plt.close()


def plot_loss(results, output):
    labels = {"part1": "Part 1: bottleneck", "part2": "Part 2: reconstruction", "part3": "Part 3: reconstruction + noise"}
    plt.figure(figsize=(8, 5))
    for part in labels:
        subset = sorted((r for r in results if r.part == part), key=lambda r: r.width)
        if not subset:
            continue
        plt.plot([r.width for r in subset], [r.test_loss for r in subset], marker="o", linewidth=2, label=labels[part])
    plt.xscale("symlog", linthresh=8); plt.xticks(WIDTHS, WIDTHS)
    plt.xlabel("Bottleneck width"); plt.ylabel("Test loss"); plt.title("CLINC150: test loss across bottleneck widths")
    plt.grid(alpha=.3); plt.legend(); plt.tight_layout(); plt.savefig(output, dpi=200); plt.close()


def write_results_report(results, output):
    """Create a report-ready table from the actual held-out scores."""
    parts = [part for part in ("part1", "part2", "part3") if any(r.part == part for r in results)]
    part_names = {"part1": "Part 1", "part2": "Part 2", "part3": "Part 3"}
    by_key = {(r.part, r.width): r for r in results}
    lines = ["# Experimental results", "", "All values are held-out test accuracies; the selected epoch used validation accuracy.", "",
             "| Width | " + " | ".join(part_names[p] for p in parts) + " |",
             "|---:|" + "---:|" * len(parts)]
    widths = sorted({r.width for r in results})
    for width in widths:
        values = " | ".join("%.2f%%" % (100 * by_key[(part, width)].test_accuracy) for part in parts)
        lines.append("| %d | %s |" % (width, values))
    output.write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="bert-base-uncased"); p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32); p.add_argument("--max-length", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5); p.add_argument("--weight-decay", type=float, default=.01)
    p.add_argument("--warmup-ratio", type=float, default=.1); p.add_argument("--reconstruction-weight", type=float, default=.1)
    p.add_argument("--noise-std", type=float, default=.1); p.add_argument("--max-grad-norm", type=float, default=1.)
    p.add_argument("--seed", type=int, default=42); p.add_argument("--workers", type=int, default=2)
    p.add_argument("--parts", nargs="+", choices=("part1", "part2", "part3"), default=("part1", "part2", "part3"),
                   help="Assignment parts to run (default: all three).")
    p.add_argument("--widths", nargs="+", type=int, choices=WIDTHS, default=WIDTHS,
                   help="Bottleneck widths to run (default: 8 32 64 128).")
    args = p.parse_args()
    
    seed_everything(args.seed); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device}")
    loaders = make_loaders(args.model, args.batch_size, args.max_length, args.workers)
    results = [run_one(part, width, loaders, args, device) for part in args.parts for width in args.widths]
    out = Path("outputs"); out.mkdir(exist_ok=True)
    payload = {"configuration": vars(args) | {"device": str(device)}, "results": [asdict(r) for r in results]}
    (out / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    plot_accuracy(results, out / "accuracy_comparison.png")
    plot_loss(results, out / "loss_comparison.png")
    write_results_report(results, out / "RESULTS_FOR_REPORT.md")
    print(json.dumps(payload, indent=2))

if __name__ == "__main__": main()
