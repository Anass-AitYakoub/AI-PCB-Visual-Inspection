"""Prepare reproducible, group-disjoint CNN datasets from DeepPCB."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = [
    "Normal", "Open", "Short", "Mousebite", "Spur",
    "Spurious copper", "Pin hole",
]
PATCH_SIZE = 64


def read_manifest(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    required = {"split", "sample_id", "group", "test_image", "annotation", "width", "height"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("Invalid input manifest. Run inspect_dataset.py first.")
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate sample IDs in dataset manifest.")
    if {row["split"] for row in rows} != {"trainval", "test"}:
        raise ValueError("Dataset must contain the official trainval and test splits.")
    return rows


def choose_validation_groups(rows: list[dict], fraction: float) -> set[str]:
    """Choose a whole-group validation split close to the target image count."""
    counts = Counter(row["group"] for row in rows if row["split"] == "trainval")
    names = sorted(counts)
    if len(names) < 2:
        raise ValueError("At least two trainval PCB groups are needed.")
    target = fraction * sum(counts.values())
    combinations = (
        combo for k in range(1, len(names))
        for combo in itertools.combinations(names, k)
    )
    best = min(combinations, key=lambda combo: (
        abs(sum(counts[name] for name in combo) - target), len(combo), combo
    ))
    return set(best)


def load_boxes(path: Path) -> list[tuple[int, int, int, int, int]]:
    boxes = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            values = tuple(map(int, line.replace(",", " ").split()))
            if len(values) != 5 or not 1 <= values[4] <= 6:
                raise ValueError(f"Invalid annotation in {path}: {line}")
            boxes.append(values)
    return boxes


def intersects(a: tuple, b: tuple) -> bool:
    """True when two axis-aligned boxes overlap with positive area."""
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def centered_crop(box: tuple, width: int, height: int) -> tuple[int, int, int, int]:
    """Include the defect and nearby copper traces in a square patch."""
    x1, y1, x2, y2 = box[:4]
    size = min(width, height, max(48, math.ceil(1.5 * max(x2 - x1, y2 - y1))))
    left = max(0, min(width - size, (x1 + x2 - size) // 2))
    top = max(0, min(height - size, (y1 + y2 - size) // 2))
    return left, top, left + size, top + size


def normal_crop(
    boxes: list[tuple], size: int, width: int, height: int,
    rng: np.random.Generator, previous: list[tuple],
) -> tuple | None:
    """Sample from the inspected image, rejecting all annotated defects."""
    for _ in range(200):
        x = int(rng.integers(0, width - size + 1))
        y = int(rng.integers(0, height - size + 1))
        candidate = (x, y, x + size, y + size)
        if not any(intersects(candidate, box) for box in [*boxes, *previous]):
            return candidate
    return None


def image_patch(image: Image.Image, crop: tuple) -> np.ndarray:
    patch = image.crop(crop).resize((PATCH_SIZE, PATCH_SIZE), Image.Resampling.BILINEAR)
    return np.array(patch, dtype=np.uint8)


def save_preview(images: np.ndarray, labels: np.ndarray, path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    for class_id, axis in enumerate(axes.flat):
        axis.axis("off")
        if class_id < len(CLASS_NAMES):
            indices = np.flatnonzero(labels == class_id)
            if len(indices):
                axis.imshow(images[indices[0]], cmap="gray", vmin=0, vmax=255)
                axis.set_title(CLASS_NAMES[class_id])
    fig.suptitle("CNN training patches — seven classes")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data/processed/dataset_manifest.csv")
    parser.add_argument("--dataset-root", type=Path, default=PROJECT_ROOT / "data/raw/DeepPCB/PCBData")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data/processed/cnn")
    parser.add_argument("--preview-dir", type=Path, default=PROJECT_ROOT / "results/dataset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--normal-per-image", type=int, default=1)
    args = parser.parse_args()
    if not 0 < args.validation_fraction < 1 or args.normal_per_image < 1:
        raise ValueError("Invalid split or normal-patch setting.")

    rows = read_manifest(args.manifest)
    rng = np.random.default_rng(args.seed)
    val_groups = choose_validation_groups(rows, args.validation_fraction)
    official_train_groups = {row["group"] for row in rows if row["split"] == "trainval"}
    train_groups = official_train_groups - val_groups
    assert not train_groups & val_groups
    print(f"Training groups: {sorted(train_groups)}")
    print(f"Validation groups: {sorted(val_groups)}")
    print("Train/validation group overlap: 0")

    data = {split: {"images": [], "labels": [], "sample_ids": [], "groups": [],
                    "test_subsets": [], "crop_boxes": []}
            for split in ("train", "val", "test")}
    patch_records = []
    skipped_ambiguous = Counter()
    skipped_normal = Counter()
    pair_counts = Counter()

    for index, row in enumerate(rows, 1):
        group = row["group"]
        if row["split"] == "test":
            split = "test"
            subset = "seen_trainval_group" if group in official_train_groups else "unseen_trainval_group"
        else:
            split = "val" if group in val_groups else "train"
            subset = ""
        pair_counts[split] += 1
        boxes = load_boxes(args.dataset_root / row["annotation"])
        with Image.open(args.dataset_root / row["test_image"]) as source:
            image = source.convert("L")
        width, height = image.size

        def add_patch(crop: tuple, label: int, original_box: tuple | None) -> None:
            bucket = data[split]
            bucket["images"].append(image_patch(image, crop))
            bucket["labels"].append(label)
            bucket["sample_ids"].append(row["sample_id"])
            bucket["groups"].append(group)
            bucket["test_subsets"].append(subset)
            bucket["crop_boxes"].append(crop)
            patch_records.append({
                "split": split, "sample_id": row["sample_id"], "group": group,
                "test_subset": subset, "label_id": label, "label": CLASS_NAMES[label],
                "crop_x1": crop[0], "crop_y1": crop[1], "crop_x2": crop[2], "crop_y2": crop[3],
                "defect_box": "" if original_box is None else ",".join(map(str, original_box[:4])),
            })

        sizes = []
        for box_index, box in enumerate(boxes):
            crop = centered_crop(box, width, height)
            sizes.append(crop[2] - crop[0])
            if any(intersects(crop, other) for i, other in enumerate(boxes) if i != box_index):
                skipped_ambiguous[split] += 1
                continue
            add_patch(crop, box[4], box)

        previous_normal = []
        for _ in range(args.normal_per_image):
            size = int(rng.choice(sizes)) if sizes else min(48, width, height)
            crop = normal_crop(boxes, size, width, height, rng, previous_normal)
            if crop is None:
                skipped_normal[split] += 1
                continue
            previous_normal.append(crop)
            add_patch(crop, 0, None)

        if index % 250 == 0:
            print(f"Processed {index}/{len(rows)} images")

    # Validate all sets before writing anything.
    arrays = {}
    class_counts = {}
    for split, bucket in data.items():
        labels = np.asarray(bucket["labels"], dtype=np.int64)
        if not labels.size:
            raise ValueError(f"No usable patches in {split}")
        counts = Counter(labels.tolist())
        missing = [CLASS_NAMES[c] for c in range(len(CLASS_NAMES)) if c not in counts]
        if missing:
            raise ValueError(f"{split} has missing classes: {missing}")
        arrays[split] = {
            "images": np.stack(bucket["images"]),
            "labels": labels,
            "sample_ids": np.asarray(bucket["sample_ids"]),
            "groups": np.asarray(bucket["groups"]),
            "test_subsets": np.asarray(bucket["test_subsets"]),
            "crop_boxes": np.asarray(bucket["crop_boxes"], dtype=np.int32),
        }
        class_counts[split] = {CLASS_NAMES[c]: counts[c] for c in range(len(CLASS_NAMES))}
    assert not set(arrays["train"]["sample_ids"]) & set(arrays["val"]["sample_ids"])
    assert not set(arrays["train"]["sample_ids"]) & set(arrays["test"]["sample_ids"])
    assert not set(arrays["val"]["sample_ids"]) & set(arrays["test"]["sample_ids"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.preview_dir.mkdir(parents=True, exist_ok=True)
    for split, array in arrays.items():
        np.savez_compressed(args.output_dir / f"{split}.npz", **array)
        print(f"{split.upper()}: {pair_counts[split]} PCB images, {len(array['labels'])} patches")
        print(f"  Image array: {array['images'].shape}; dtype: {array['images'].dtype}")
        print(f"  Classes: {class_counts[split]}")
        print(f"  Skipped ambiguous defect crops: {skipped_ambiguous[split]}")
        print(f"  Skipped normal crops: {skipped_normal[split]}")
    test_subset_counts = Counter(arrays["test"]["test_subsets"].tolist())
    print(f"Test subsets: {dict(test_subset_counts)}")

    summary = {
        "seed": args.seed,
        "patch_size": PATCH_SIZE,
        "normal_per_image": args.normal_per_image,
        "class_names": CLASS_NAMES,
        "validation_fraction_target": args.validation_fraction,
        "training_groups": sorted(train_groups),
        "validation_groups": sorted(val_groups),
        "pair_counts": dict(pair_counts),
        "class_counts": class_counts,
        "patch_counts": {s: len(a["labels"]) for s, a in arrays.items()},
        "skipped_ambiguous": dict(skipped_ambiguous),
        "skipped_normal": dict(skipped_normal),
        "test_subset_counts": dict(test_subset_counts),
        "scope": "Patch classification; normal = no overlap with annotated defects.",
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "patch_manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(patch_records[0]))
        writer.writeheader()
        writer.writerows(patch_records)
    save_preview(arrays["train"]["images"], arrays["train"]["labels"],
                 args.preview_dir / "cnn_training_patches.png")
    print(f"CNN dataset ready: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
