"""Train a custom PCB defect CNN from scratch using CPU or CUDA."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from cnn_model import PCBDefectCNN, count_parameters

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["Normal", "Open", "Short", "Mousebite", "Spur", "Spurious copper", "Pin hole"]


def load_split(path: Path) -> dict[str, np.ndarray]:
    """Load only the specified split and validate array types and labels."""
    with np.load(path, allow_pickle=False) as file:
        required = {"images", "labels", "sample_ids", "groups"}
        if not required.issubset(file.files):
            raise ValueError(f"Missing required arrays in {path}")
        data = {key: file[key] for key in required}
    images, labels = data["images"], data["labels"]
    if images.ndim != 3 or images.shape[1:] != (64, 64) or images.dtype != np.uint8:
        raise ValueError(f"Unexpected image array in {path}: {images.shape}, {images.dtype}")
    if labels.ndim != 1 or len(images) != len(labels) or not len(images):
        raise ValueError(f"Invalid image/label counts in {path}")
    if not np.issubdtype(labels.dtype, np.integer) or set(labels.tolist()) != set(range(len(CLASS_NAMES))):
        raise ValueError(f"Invalid or missing classes in {path}")
    if any(len(data[key]) != len(labels) for key in ("sample_ids", "groups")):
        raise ValueError(f"Invalid metadata lengths in {path}")
    return data


class PCBPatchDataset(Dataset):
    """Grayscale patches, normalized with training statistics only."""

    def __init__(self, images: np.ndarray, labels: np.ndarray,
                 mean: float, std: float, augment: bool = False) -> None:
        self.images = images
        self.labels = labels
        self.mean = mean
        self.std = std
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image = torch.from_numpy(self.images[index]).unsqueeze(0).float() / 255.0
        if self.augment:
            if torch.rand(()) < 0.5:
                image = torch.flip(image, dims=(-1,))
            if torch.rand(()) < 0.5:
                image = torch.flip(image, dims=(-2,))
            image = torch.rot90(image, int(torch.randint(0, 4, ()).item()), dims=(-2, -1))
        image = (image - self.mean) / self.std
        return image, int(self.labels[index])


def train_one_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module,
                    optimizer: torch.optim.Optimizer, device: torch.device) -> dict:
    model.train()
    loss_sum = 0.0
    actual, predicted = [], []
    for images, labels in tqdm(loader, desc="Training", leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss.")
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(labels)
        actual.extend(labels.detach().cpu().tolist())
        predicted.extend(logits.detach().argmax(1).cpu().tolist())
    return compute_metrics(loss_sum, actual, predicted)


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module,
             device: torch.device) -> dict:
    model.eval()
    loss_sum = 0.0
    actual, predicted = [], []
    for images, labels in tqdm(loader, desc="Validation", leave=False):
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite validation loss.")
        loss_sum += loss.item() * len(labels)
        actual.extend(labels.cpu().tolist())
        predicted.extend(logits.argmax(1).cpu().tolist())
    return compute_metrics(loss_sum, actual, predicted)


def compute_metrics(loss_sum: float, actual: list[int], predicted: list[int]) -> dict:
    return {
        "loss": loss_sum / len(actual),
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(
            actual, predicted, labels=list(range(len(CLASS_NAMES))),
            average="macro", zero_division=0
        )),
    }


def write_history(history: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def plot_history(history: list[dict], path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for axis, metric, title in zip(
        axes, ["loss", "accuracy", "macro_f1"], ["Loss", "Accuracy", "Macro F1"]
    ):
        axis.plot(epochs, [row[f"train_{metric}"] for row in history], marker="o", label="Train")
        axis.plot(epochs, [row[f"val_{metric}"] for row in history], marker="o", label="Validation")
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
        axis.legend()
        if metric != "loss":
            axis.set_ylim(0, 1.03)
    fig.suptitle("Custom CNN training history")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data/processed/cnn")
    parser.add_argument("--model-dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results/cnn")
    parser.add_argument("--run-name", default="cnn_baseline")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    parser.add_argument("--smoke-test", action="store_true", help="Run one train and validation batch without saving")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads, args.patience) < 1 or args.learning_rate <= 0:
        raise ValueError("Training settings must be positive.")
    if not args.run_name or any(not (c.isalnum() or c in "_-") for c in args.run_name):
        raise ValueError("Run name must contain only letters, digits, underscores or hyphens.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but is unavailable.")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )

    # Never load the test split during development or model selection.
    train = load_split(args.data_dir / "train.npz")
    val = load_split(args.data_dir / "val.npz")
    if set(train["sample_ids"]) & set(val["sample_ids"]) or set(train["groups"]) & set(val["groups"]):
        raise ValueError("Training and validation data overlap.")
    mean = float(train["images"].mean(dtype=np.float64) / 255.0)
    std = max(float(train["images"].std(dtype=np.float64) / 255.0), 1e-6)

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        PCBPatchDataset(train["images"], train["labels"], mean, std, augment=True),
        batch_size=args.batch_size, shuffle=True, num_workers=0, generator=generator
    )
    val_loader = DataLoader(
        PCBPatchDataset(val["images"], val["labels"], mean, std),
        batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    model = PCBDefectCNN(num_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)

    print("=" * 64)
    print("CUSTOM PCB DEFECT CNN")
    print("=" * 64)
    print(f"Device: {device}; CPU threads: {args.threads}")
    print(f"Training patches: {len(train['labels'])}")
    print(f"Validation patches: {len(val['labels'])}")
    print(f"Trainable parameters: {count_parameters(model):,}")
    print(f"Training mean/std: {mean:.4f} / {std:.4f}")
    print("Training/validation group overlap: 0")
    print("Test data: not loaded")

    if args.smoke_test:
        images, labels = next(iter(train_loader))
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        assert tuple(logits.shape) == (len(labels), len(CLASS_NAMES))
        loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite smoke-test loss.")
        loss.backward()
        optimizer.step()
        model.eval()
        val_images, _ = next(iter(val_loader))
        with torch.inference_mode():
            val_logits = model(val_images.to(device))
        print(f"Input shape: {tuple(images.shape)}")
        print(f"Output shape: {tuple(logits.shape)}")
        print(f"Validation output shape: {tuple(val_logits.shape)}")
        print(f"Smoke-test loss: {loss.item():.4f}")
        print("SMOKE TEST PASSED: forward pass, backward pass, optimizer and validation.")
        return

    run_dir = args.results_dir / args.run_name
    checkpoint = args.model_dir / f"{args.run_name}_best.pt"
    if checkpoint.exists() or (run_dir / "training_history.csv").exists():
        raise FileExistsError("Run already exists. Choose a new --run-name to preserve earlier results.")
    run_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)

    history = []
    best_f1, best_loss, best_epoch = -1.0, float("inf"), 0
    no_improvement = 0
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, val_loader, criterion, device)
        elapsed = time.perf_counter() - start
        row = {"epoch": epoch, "seconds": round(elapsed, 3)}
        row.update({f"train_{key}": value for key, value in train_metrics.items()})
        row.update({f"val_{key}": value for key, value in val_metrics.items()})
        history.append(row)
        write_history(history, run_dir / "training_history.csv")

        improved = val_metrics["macro_f1"] > best_f1 or (
            val_metrics["macro_f1"] == best_f1 and val_metrics["loss"] < best_loss
        )
        if improved:
            best_f1, best_loss, best_epoch = val_metrics["macro_f1"], val_metrics["loss"], epoch
            no_improvement = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": CLASS_NAMES,
                "input_size": 64,
                "normalization_mean": mean,
                "normalization_std": std,
                "best_epoch": best_epoch,
                "validation_macro_f1": best_f1,
                "validation_loss": best_loss,
                "architecture": "PCBDefectCNN",
                "seed": args.seed,
                "trainable_parameters": count_parameters(model),
            }, checkpoint)
        else:
            no_improvement += 1

        suffix = " | Best checkpoint saved" if improved else ""
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train loss {train_metrics['loss']:.4f} | Train acc {train_metrics['accuracy']:.2%} | "
            f"Val loss {val_metrics['loss']:.4f} | Val acc {val_metrics['accuracy']:.2%} | "
            f"Val F1 {val_metrics['macro_f1']:.4f} | {elapsed:.1f}s{suffix}", flush=True
        )
        if no_improvement >= args.patience:
            print("Early stopping: no validation F1 improvement.")
            break

    plot_history(history, run_dir / "training_curves.png")
    summary = {
        "run_name": args.run_name, "seed": args.seed,
        "device": str(device), "trainable_parameters": count_parameters(model),
        "training_patches": len(train["labels"]), "validation_patches": len(val["labels"]),
        "train_groups": sorted(set(train["groups"].tolist())),
        "validation_groups": sorted(set(val["groups"].tolist())),
        "normalization_mean": mean, "normalization_std": std,
        "epochs_completed": len(history), "best_epoch": best_epoch,
        "best_validation_macro_f1": best_f1, "best_validation_loss": best_loss,
        "best_validation_accuracy": history[best_epoch - 1]["val_accuracy"],
        "batch_size": args.batch_size, "learning_rate": args.learning_rate,
        "test_data_used": False,
    }
    (run_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("=" * 64)
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation macro F1: {best_f1:.4f}")
    print(f"Validation accuracy at best epoch: {summary['best_validation_accuracy']:.2%}")
    print(f"Checkpoint: {checkpoint.resolve()}")
    print(f"Results: {run_dir.resolve()}")
    print("TRAINING COMPLETE — test evaluation remains a separate step.")


if __name__ == "__main__":
    main()
