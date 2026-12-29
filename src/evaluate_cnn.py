"""Evaluate a frozen PCB CNN checkpoint on the untouched official test patches."""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

from cnn_model import PCBDefectCNN
from train_cnn import PCBPatchDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> dict:
    """Macro metrics give equal importance to every class."""
    labels = list(range(num_classes))
    return {
        "samples": int(len(y_true)),
        "correct": int(np.sum(y_true == y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
    }


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, names: list[str], path: Path) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(names))))
    normalized = np.divide(matrix, matrix.sum(axis=1, keepdims=True),
                           out=np.zeros_like(matrix, dtype=float),
                           where=matrix.sum(axis=1, keepdims=True) != 0)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for axis, data, title, fmt in (
        (axes[0], matrix, "Test confusion matrix — counts", "d"),
        (axes[1], normalized, "Test confusion matrix — row normalized", ".1%"),
    ):
        image = axis.imshow(data, cmap="Blues", vmin=0)
        axis.set_xticks(range(len(names)), names, rotation=45, ha="right")
        axis.set_yticks(range(len(names)), names)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class")
        axis.set_title(title)
        limit = max(float(data.max()) * 0.55, 0.01)
        for i in range(len(names)):
            for j in range(len(names)):
                axis.text(j, i, format(data[i, j], fmt), ha="center", va="center", fontsize=8,
                          color="white" if data[i, j] > limit else "#17233c")
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_errors(images: np.ndarray, actual: np.ndarray, predicted: np.ndarray,
                confidence: np.ndarray, names: list[str], path: Path) -> None:
    wrong = np.flatnonzero(actual != predicted)
    if not len(wrong):
        return
    # High-confidence errors are informative; the score is not calibrated.
    selected = wrong[np.argsort(-confidence[wrong])[:12]]
    fig, axes = plt.subplots(3, 4, figsize=(13, 10))
    for axis in axes.flat:
        axis.axis("off")
    for axis, idx in zip(axes.flat, selected):
        axis.imshow(images[idx], cmap="gray", vmin=0, vmax=255)
        axis.set_title(f"True: {names[actual[idx]]}\nPred: {names[predicted[idx]]} ({confidence[idx]:.0%})",
                       fontsize=10)
    fig.suptitle("Examples of CNN classification errors")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


@torch.inference_mode()
def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    predictions, confidences = [], []
    elapsed = 0.0

    # Warm up one forward pass outside the measurement.
    warmup, _ = next(iter(loader))
    model(warmup.to(device))
    if device.type == "cuda":
        torch.cuda.synchronize()

    for images, _ in loader:
        inputs = images.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        logits = model(inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed += time.perf_counter() - start
        probabilities = torch.softmax(logits, dim=1)
        confidence, predicted = probabilities.max(dim=1)
        predictions.extend(predicted.cpu().tolist())
        confidences.extend(confidence.cpu().tolist())
    return np.asarray(predictions, dtype=np.int64), np.asarray(confidences), elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data/processed/cnn")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "models/cnn_baseline_best.pt")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results/cnn/cnn_baseline/test")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        raise ValueError("Batch size and thread count must be positive.")
    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")
    device = torch.device(args.device)

    # Load the checkpoint produced by our own training script.
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    names = list(checkpoint["class_names"])
    if checkpoint["input_size"] != 64 or len(names) != 7:
        raise ValueError("Checkpoint is not the expected seven-class 64x64 PCB CNN.")
    model = PCBDefectCNN(num_classes=len(names)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    mean = float(checkpoint["normalization_mean"])
    std = float(checkpoint["normalization_std"])
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
        raise ValueError("Invalid saved normalization parameters.")

    with np.load(args.data_dir / "test.npz", allow_pickle=False) as data:
        images = data["images"]
        labels = data["labels"]
        groups = data["groups"]
        sample_ids = data["sample_ids"]
        subsets = data["test_subsets"]
        crop_boxes = data["crop_boxes"]
    if images.shape != (len(labels), 64, 64) or images.dtype != np.uint8 or not len(labels):
        raise ValueError("Invalid test image arrays.")
    if labels.ndim != 1 or set(labels.tolist()) != set(range(len(names))):
        raise ValueError("Invalid or missing test classes.")
    if any(len(a) != len(labels) for a in (groups, sample_ids, subsets, crop_boxes)):
        raise ValueError("Invalid test metadata lengths.")
    if set(subsets.tolist()) != {"seen_trainval_group", "unseen_trainval_group"}:
        raise ValueError("Expected the two official test subsets.")

    loader = DataLoader(PCBPatchDataset(images, labels, mean, std),
                        batch_size=args.batch_size, shuffle=False, num_workers=0)
    predictions, confidence, forward_seconds = predict(model, loader, device)
    overall = metrics(labels, predictions, len(names))
    subset_results = {}
    for name in sorted(set(subsets.tolist())):
        mask = subsets == name
        subset_results[name] = metrics(labels[mask], predictions[mask], len(names))
    class_results = classification_report(labels, predictions, labels=list(range(len(names))),
                                          target_names=names, output_dict=True, zero_division=0)
    summary = {
        "checkpoint": args.checkpoint.name,
        "best_epoch": int(checkpoint["best_epoch"]),
        "checkpoint_validation_macro_f1": float(checkpoint["validation_macro_f1"]),
        "overall": overall, "test_subsets": subset_results,
        "device": str(device), "batch_size": args.batch_size,
        "model_forward_seconds": forward_seconds,
        "batched_forward_ms_per_patch": forward_seconds * 1000 / len(labels),
        "scope": "Patch classification on unambiguous, annotated defect crops and sampled normal patches.",
        "limitation": "The official split shares some PCB groups with trainval. The unseen_trainval_group subset contains groups absent from both training and validation.",
        "confidence_note": "Softmax scores are not calibrated probabilities.",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "test_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "classification_report.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["class", "precision", "recall", "f1-score", "support"])
        for name in names:
            stats = class_results[name]
            writer.writerow([name, stats["precision"], stats["recall"], stats["f1-score"], int(stats["support"])])
    with (args.output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["sample_id", "group", "test_subset", "crop_box", "true_class", "predicted_class",
                         "softmax_score", "correct"])
        for i in range(len(labels)):
            writer.writerow([sample_ids[i], groups[i], subsets[i], ",".join(map(str, crop_boxes[i])),
                             names[labels[i]], names[predictions[i]], float(confidence[i]),
                             bool(labels[i] == predictions[i])])
    plot_confusion(labels, predictions, names, args.output_dir / "confusion_matrix.png")
    plot_errors(images, labels, predictions, confidence, names, args.output_dir / "misclassified_examples.png")

    print("=" * 64)
    print("CUSTOM PCB DEFECT CNN — OFFICIAL TEST EVALUATION")
    print("=" * 64)
    print(f"Checkpoint epoch: {checkpoint['best_epoch']}")
    print(f"Test patches: {overall['samples']}")
    print(f"Correct predictions: {overall['correct']}")
    print(f"Test accuracy: {overall['accuracy']:.2%}")
    print(f"Macro precision: {overall['macro_precision']:.4f}")
    print(f"Macro recall: {overall['macro_recall']:.4f}")
    print(f"Macro F1: {overall['macro_f1']:.4f}")
    print("\nGROUP SUBSETS")
    for name, result in subset_results.items():
        print(f"{name}: {result['samples']} patches | accuracy {result['accuracy']:.2%} | macro F1 {result['macro_f1']:.4f}")
    print("\nPER-CLASS METRICS")
    print(f"{'Class':<18} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>9}")
    for name in names:
        stats = class_results[name]
        print(f"{name:<18} {stats['precision']:>10.4f} {stats['recall']:>10.4f} "
              f"{stats['f1-score']:>10.4f} {int(stats['support']):>9}")
    print(f"\nBatched model-forward time: {summary['batched_forward_ms_per_patch']:.3f} ms/patch")
    print(f"Misclassified patches: {overall['samples'] - overall['correct']}")
    print(f"Results saved in: {args.output_dir.resolve()}")
    print("TEST EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
