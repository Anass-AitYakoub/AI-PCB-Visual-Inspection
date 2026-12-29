"""Export DeepPCB full images and bounding boxes for YOLO and Faster R-CNN."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")
CLASSES = {
    1: "Open",
    2: "Short",
    3: "Mousebite",
    4: "Spur",
    5: "Spurious copper",
    6: "Pin hole",
}


def read_annotations(path: Path, width: int, height: int) -> list[tuple[int, int, int, int, int]]:
    boxes = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.replace(",", " ").split()
        if len(fields) != 5:
            raise ValueError(f"{path}:{number}: expected five fields.")
        x1, y1, x2, y2, class_id = map(int, fields)
        if class_id not in CLASSES or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"{path}:{number}: invalid bounding box or category.")
        boxes.append((x1, y1, x2, y2, class_id))
    return boxes


def yolo_line(box: tuple, width: int, height: int) -> str:
    """Convert 1-based DeepPCB class and pixel xyxy to YOLO 0-based normalized xywh."""
    x1, y1, x2, y2, class_id = box
    xc = (x1 + x2) / (2 * width)
    yc = (y1 + y2) / (2 * height)
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    return f"{class_id - 1} {xc:.8f} {yc:.8f} {bw:.8f} {bh:.8f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data/processed/dataset_manifest.csv")
    parser.add_argument("--cnn-metadata", type=Path, default=PROJECT_ROOT / "data/processed/cnn/metadata.json")
    parser.add_argument("--dataset-root", type=Path, default=PROJECT_ROOT / "data/raw/DeepPCB/PCBData")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data/processed/detection")
    args = parser.parse_args()

    with args.manifest.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError("Empty image manifest. Run inspect_dataset.py first.")
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate sample IDs.")
    metadata = json.loads(args.cnn_metadata.read_text(encoding="utf-8"))
    train_groups = set(metadata["training_groups"])
    val_groups = set(metadata["validation_groups"])
    if not train_groups or not val_groups or train_groups & val_groups:
        raise ValueError("Invalid CNN group split.")
    known_groups = train_groups | val_groups
    observed_trainval = {row["group"] for row in rows if row["split"] == "trainval"}
    if observed_trainval != known_groups:
        raise ValueError("CNN group split does not cover the official trainval groups.")

    final = args.output_dir.resolve()
    if final.exists() and (not final.is_dir() or any(final.iterdir())):
        raise FileExistsError(f"Output already contains data: {final}. Choose a new --output-dir to preserve it.")
    final.mkdir(parents=True, exist_ok=True)

    counts = Counter()
    class_counts = {split: Counter() for split in SPLITS}
    split_ids = {split: set() for split in SPLITS}
    test_subsets = Counter()
    used_filenames = set()
    index_rows = []
    categories = [{"id": c, "name": name, "supercategory": "pcb_defect"}
                  for c, name in CLASSES.items()]
    coco = {split: {"images": [], "annotations": [], "categories": categories}
            for split in SPLITS}
    annotation_id = 0

    # Write directly to the output folder: no directory rename on OneDrive.
    # The summary is written last, only after all images and labels are verified.
    stage = final
    for split in SPLITS:
        (stage / "images" / split).mkdir(parents=True)
        (stage / "labels" / split).mkdir(parents=True)
    (stage / "annotations").mkdir()

    for image_id, row in enumerate(rows, 1):
        group = row["group"]
        official = row["split"]
        if official == "test":
            split = "test"
            subset = "seen_trainval_group" if group in known_groups else "unseen_trainval_group"
            test_subsets[subset] += 1
        elif official == "trainval":
            split = "val" if group in val_groups else "train"
            subset = ""
        else:
            raise ValueError(f"Unexpected official split {official}")

        width, height = int(row["width"]), int(row["height"])
        image_source = args.dataset_root / row["test_image"]
        annotation_source = args.dataset_root / row["annotation"]
        boxes = read_annotations(annotation_source, width, height)
        sample_filename = f"{group}__{Path(row['test_image']).name}"
        if sample_filename in used_filenames:
            raise ValueError(f"Filename collision: {sample_filename}")
        used_filenames.add(sample_filename)
        image_rel = Path("images") / split / sample_filename
        label_rel = Path("labels") / split / Path(sample_filename).with_suffix(".txt")

        shutil.copyfile(image_source, stage / image_rel)
        label_text = "\n".join(yolo_line(box, width, height) for box in boxes)
        (stage / label_rel).write_text(label_text + ("\n" if label_text else ""), encoding="utf-8")

        counts[split] += 1
        split_ids[split].add(row["sample_id"])
        coco[split]["images"].append({
            "id": image_id, "file_name": image_rel.as_posix(),
            "width": width, "height": height,
        })
        for x1, y1, x2, y2, class_id in boxes:
            annotation_id += 1
            class_counts[split][class_id] += 1
            coco[split]["annotations"].append({
                "id": annotation_id, "image_id": image_id, "category_id": class_id,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "area": (x2 - x1) * (y2 - y1), "iscrowd": 0,
            })
        index_rows.append({
            "image_id": image_id, "sample_id": row["sample_id"], "group": group,
            "split": split, "test_subset": subset, "image_path": image_rel.as_posix(),
            "label_path": label_rel.as_posix(), "defects": len(boxes),
        })
        if image_id % 250 == 0:
            print(f"Converted {image_id}/{len(rows)} full PCB images")

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if split_ids[a] & split_ids[b]:
            raise ValueError(f"Duplicate samples between {a} and {b}.")
    for split in SPLITS:
        if not counts[split]:
            raise ValueError(f"Empty {split} split.")
        if set(class_counts[split]) != set(CLASSES):
            raise ValueError(f"Missing defect categories in {split}.")
        (stage / "annotations" / f"{split}.json").write_text(
            json.dumps(coco[split], indent=2) + "\n", encoding="utf-8"
        )

    config = {
        "path": final.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {class_id - 1: name for class_id, name in CLASSES.items()},
    }
    (stage / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    with (stage / "split_manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(index_rows[0]))
        writer.writeheader()
        writer.writerows(index_rows)
    summary = {
        "source": "DeepPCB official manifests; CNN group-disjoint training/validation split.",
        "train_groups": sorted(train_groups),
        "validation_groups": sorted(val_groups),
        "image_counts": dict(counts),
        "annotation_counts": {
            split: {CLASSES[c]: class_counts[split][c] for c in CLASSES}
            for split in SPLITS
        },
        "total_boxes": {split: sum(class_counts[split].values()) for split in SPLITS},
        "test_subset_image_counts": dict(test_subsets),
        "notes": "All annotated boxes retained. Normal is background, not an object class. YOLO class IDs 0-5; COCO category IDs 1-6.",
    }
    (stage / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("=" * 64)
    print("DEEPPCB FULL-IMAGE OBJECT DETECTION DATASET")
    print("=" * 64)
    print(f"Training groups: {sorted(train_groups)}")
    print(f"Validation groups: {sorted(val_groups)}")
    print("Train/validation group overlap: 0")
    for split in SPLITS:
        print(f"{split.upper()}: {counts[split]} images, {sum(class_counts[split].values())} bounding boxes")
        print("  " + ", ".join(f"{CLASSES[c]}={class_counts[split][c]}" for c in CLASSES))
    print(f"Test subsets: {dict(test_subsets)}")
    print(f"YOLO dataset YAML: {final / 'data.yaml'}")
    print(f"COCO annotations: {final / 'annotations'}")
    print("DETECTION DATASET READY")


if __name__ == "__main__":
    main()
