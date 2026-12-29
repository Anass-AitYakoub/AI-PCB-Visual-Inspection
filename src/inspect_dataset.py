"""Validate DeepPCB's official manifests and visualize training annotations."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASSES = {
    1: "Open",
    2: "Short",
    3: "Mousebite",
    4: "Spur",
    5: "Spurious copper",
    6: "Pin hole",
}
COLORS = {
    1: "#ff4d4d", 2: "#00d8ff", 3: "#ffd740",
    4: "#6cf36c", 5: "#d68bff", 6: "#ff9f43",
}


def load_manifest(root: Path, filename: str, split: str) -> list[dict]:
    """Resolve the original image stem to tested/reference images."""
    records = []
    manifest = root / filename
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 2:
            raise ValueError(f"{manifest}:{line_number}: expected an image and an annotation path")
        nominal_image = root / fields[0]
        stem = nominal_image.with_suffix("")
        records.append({
            "split": split,
            "sample_id": fields[0],
            "group": Path(fields[0]).parts[0],
            "test_image": stem.with_name(stem.name + "_test.jpg"),
            "reference_image": stem.with_name(stem.name + "_temp.jpg"),
            "annotation": root / fields[1],
        })
    if not records:
        raise ValueError(f"Empty manifest: {manifest}")
    return records


def load_boxes(path: Path, width: int, height: int) -> list[tuple[int, int, int, int, int]]:
    """Read pixel-coordinate bounding boxes and validate class IDs."""
    boxes = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        values = line.replace(",", " ").split()
        if len(values) != 5:
            raise ValueError(f"{path}:{number}: expected five annotation values")
        x1, y1, x2, y2, class_id = map(int, values)
        if class_id not in CLASSES:
            raise ValueError(f"{path}:{number}: unsupported class ID {class_id}")
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"{path}:{number}: invalid box {(x1, y1, x2, y2)}")
        boxes.append((x1, y1, x2, y2, class_id))
    return boxes


def image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        size = image.size
        image.verify()
    return size


def save_example(record: dict, boxes: list[tuple], output: Path) -> None:
    """Plot one training pair and its ground-truth annotations."""
    with Image.open(record["reference_image"]) as reference:
        reference = reference.convert("RGB")
    with Image.open(record["test_image"]) as tested:
        tested = tested.convert("RGB")
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    axes[0].imshow(reference)
    axes[0].set_title("Reference PCB")
    axes[1].imshow(tested)
    axes[1].set_title("Test PCB — ground-truth defects")
    for x1, y1, x2, y2, class_id in boxes:
        color = COLORS[class_id]
        axes[1].add_patch(Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            linewidth=2, edgecolor=color, facecolor="none"
        ))
        axes[1].text(
            x1, max(0, y1 - 5), CLASSES[class_id],
            color="black", fontsize=7,
            bbox={"facecolor": color, "edgecolor": "none", "pad": 1.5},
        )
    for axis in axes:
        axis.axis("off")
    fig.suptitle(f"DeepPCB training example: {record['sample_id']}", fontsize=12)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_distribution(counts: Counter, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar([CLASSES[c] for c in CLASSES], [counts[c] for c in CLASSES],
                  color=[COLORS[c] for c in CLASSES], edgecolor="#263238")
    ax.bar_label(bars, padding=4)
    ax.set_title("DeepPCB training / validation defect annotations")
    ax.set_ylabel("Annotated defect instances")
    ax.margins(y=0.2)
    ax.tick_params(axis="x", labelrotation=20)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path,
                        default=PROJECT_ROOT / "data" / "raw" / "DeepPCB" / "PCBData")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "results" / "dataset")
    parser.add_argument("--manifest-dir", type=Path,
                        default=PROJECT_ROOT / "data" / "processed")
    args = parser.parse_args()

    root = args.dataset_root.resolve()
    output = args.output_dir.resolve()
    manifest_dir = args.manifest_dir.resolve()
    train = load_manifest(root, "trainval.txt", "trainval")
    test = load_manifest(root, "test.txt", "test")
    train_ids = {r["sample_id"] for r in train}
    test_ids = {r["sample_id"] for r in test}
    if len(train_ids) != len(train) or len(test_ids) != len(test):
        raise ValueError("Duplicate sample IDs within an official manifest")
    if train_ids & test_ids:
        raise ValueError("A sample appears in both trainval and test manifests")
    groups_train = {r["group"] for r in train}
    groups_test = {r["group"] for r in test}
    print(f"Train/val pairs: {len(train)}")
    print(f"Official test pairs: {len(test)}")
    print(f"Exact sample overlap: {len(train_ids & test_ids)}")
    print(f"Shared PCB groups (not a group-independent split): {sorted(groups_train & groups_test)}")

    counts = {"trainval": Counter(), "test": Counter()}
    sizes = Counter()
    issues = []
    rows = []
    example = None
    for index, record in enumerate(train + test, 1):
        try:
            tested_size = image_size(record["test_image"])
            reference_size = image_size(record["reference_image"])
            if tested_size != reference_size:
                raise ValueError(f"Image size mismatch: {tested_size} vs {reference_size}")
            boxes = load_boxes(record["annotation"], *tested_size)
            sizes[tested_size] += 1
            counts[record["split"]].update(box[4] for box in boxes)
            rows.append({
                "split": record["split"],
                "sample_id": record["sample_id"],
                "group": record["group"],
                "test_image": record["test_image"].relative_to(root).as_posix(),
                "reference_image": record["reference_image"].relative_to(root).as_posix(),
                "annotation": record["annotation"].relative_to(root).as_posix(),
                "width": tested_size[0],
                "height": tested_size[1],
                "defect_count": len(boxes),
            })
            if example is None and record["split"] == "trainval" and boxes:
                example = (record, boxes)
        except (OSError, ValueError) as exc:
            issues.append(f"{record['sample_id']}: {exc}")
        if index % 250 == 0:
            print(f"Checked {index}/{len(train) + len(test)} pairs")

    output.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    print(f"Valid pairs: {len(rows)}")
    print(f"Invalid pairs: {len(issues)}")
    print(f"Image sizes: {dict(sizes)}")
    for class_id, label in CLASSES.items():
        print(f"{label:<17} {counts['trainval'][class_id]:>6} training annotations")
    if issues:
        (output / "validation_issues.txt").write_text("\n".join(issues) + "\n", encoding="utf-8")
        raise SystemExit(f"Validation failed: review {output / 'validation_issues.txt'}")

    with (manifest_dir / "dataset_manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "trainval_pairs": len(train),
        "test_pairs": len(test),
        "valid_pairs": len(rows),
        "shared_groups": sorted(groups_train & groups_test),
        "image_sizes": {f"{w}x{h}": n for (w, h), n in sizes.items()},
        "trainval_class_counts": {CLASSES[c]: counts["trainval"][c] for c in CLASSES},
    }
    (output / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if example:
        save_example(*example, output / "annotated_example.png")
    save_distribution(counts["trainval"], output / "class_distribution.png")
    print(f"Inspection complete. Results: {output}")
    print(f"Manifest: {manifest_dir / 'dataset_manifest.csv'}")


if __name__ == "__main__":
    main()
