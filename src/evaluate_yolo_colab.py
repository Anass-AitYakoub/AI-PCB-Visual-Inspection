"""Evaluate the frozen YOLO11n PCB detector with a shared COCO bbox protocol."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

NAMES = ["Open", "Short", "Mousebite", "Spur", "Spurious copper", "Pin hole"]
EXPECTED_COUNTS = [659, 478, 586, 483, 464, 470]
SUBSETS = {"seen_trainval_group": 168, "unseen_trainval_group": 332}
KNOWN_GROUPS = {"group00041", "group13000", "group20085", "group44000",
                "group50600", "group77000", "group92000"}
SCORE_FLOOR = 0.001
NMS_IOU = 0.7
MAX_DETECTIONS = 100


def unpack(archive: Path, root: Path) -> None:
    """Extract only the expected official-test files, without touching training data."""
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Test directory already contains files: {root}")
    root.mkdir(parents=True, exist_ok=True)
    seen = set()
    with ZipFile(archive) as z:
        for entry in z.infolist():
            if entry.is_dir():
                continue
            p = PurePosixPath(entry.filename)
            allowed = (
                p.as_posix() in {"annotations/test.json", "split_manifest.csv"}
                or (len(p.parts) == 3 and p.parts[:2] in
                    {("images", "test"), ("labels", "test")}
                    and p.suffix.lower() in {".jpg", ".txt"})
            )
            if not allowed or p.name in {".", ".."} or "\\" in entry.filename or p in seen:
                raise ValueError(f"Unexpected or duplicate archive member: {entry.filename}")
            seen.add(p)
            dest = root.joinpath(*p.parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(entry) as source, dest.open("wb") as target:
                shutil.copyfileobj(source, target)


def verify(root: Path):
    """Verify the exact official test manifest, categories, and ground truth."""
    gt_path = root / "annotations/test.json"
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    images = {int(im["id"]): im for im in gt["images"]}
    if len(gt["images"]) != 500 or len(images) != 500:
        raise ValueError("Expected exactly 500 unique official test images.")
    categories = {int(cat["id"]): cat["name"] for cat in gt["categories"]}
    if categories != dict(enumerate(NAMES, 1)):
        raise ValueError("Unexpected COCO category mapping.")
    boxes = Counter(int(a["category_id"]) for a in gt["annotations"])
    if boxes != Counter(dict(enumerate(EXPECTED_COUNTS, 1))):
        raise ValueError(f"Unexpected ground-truth counts: {boxes}")
    if len({int(a["id"]) for a in gt["annotations"]}) != 3140:
        raise ValueError("Duplicate/missing annotation IDs.")
    for a in gt["annotations"]:
        if int(a["image_id"]) not in images:
            raise ValueError("Annotation not associated with a test image.")
        x, y, w, h = a["bbox"]
        if not (0 <= x < x+w <= 640 and 0 <= y < y+h <= 640):
            raise ValueError("Invalid ground-truth box.")
    with (root / "split_manifest.csv").open(newline="", encoding="utf-8-sig") as f:
        test_rows = [row for row in csv.DictReader(f) if row["split"] == "test"]
    rows = {int(r["image_id"]): r for r in test_rows}
    if len(test_rows) != 500 or set(rows) != set(images):
        raise ValueError("COCO images do not match the official test manifest.")
    subsets = {name: [] for name in SUBSETS}
    expected_files = set()
    for image_id, im in images.items():
        row = rows[image_id]
        rel = PurePosixPath(im["file_name"])
        if len(rel.parts) != 3 or rel.parts[:2] != ("images", "test") or rel.suffix.lower() != ".jpg":
            raise ValueError(f"Unexpected image path: {rel}")
        if rel.as_posix() != row["image_path"] or (im["width"], im["height"]) != (640, 640):
            raise ValueError("Image/manifest mismatch.")
        path = root.joinpath(*rel.parts)
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)
        expected_files.add(path.resolve())
        subset = "seen_trainval_group" if row["group"] in KNOWN_GROUPS else "unseen_trainval_group"
        if row["test_subset"] != subset:
            raise ValueError("Incorrect test group assignment.")
        subsets[subset].append(image_id)
    actual = {p.resolve() for p in (root / "images/test").glob("*.jpg")}
    if actual != expected_files or len(expected_files) != 500:
        raise ValueError("Unexpected/duplicate test files.")
    if {key: len(ids) for key, ids in subsets.items()} != SUBSETS:
        raise ValueError("Unexpected test subset counts.")
    return gt, images, subsets


def mean_valid(values):
    values = values[values > -1]
    return float(values.mean()) if values.size else None


def coco_evaluate(gt_path, predictions, subsets, output):
    """Use the same COCO evaluator for YOLO and future Faster R-CNN predictions."""
    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO(str(gt_path))
    gt.dataset.setdefault("info", {})
    if predictions:
        dt = gt.loadRes(predictions)
    else:
        dt = COCO()
        dt.dataset = {"images": gt.dataset["images"], "categories": gt.dataset["categories"], "annotations": []}
        dt.createIndex()
    result = {}
    class_rows = []
    for subset, ids in subsets.items():
        print("\n" + "=" * 64)
        print(f"COCO EVALUATION: {subset} ({len(ids)} images)")
        evaluator = COCOeval(gt, dt, "bbox")
        evaluator.params.imgIds = sorted(ids)
        evaluator.params.catIds = sorted(gt.getCatIds())
        evaluator.params.maxDets = [1, 10, 100]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        stats = evaluator.stats
        result[subset] = {"images": len(ids), "annotations": len(gt.getAnnIds(imgIds=ids)),
                          "mAP50_95": float(stats[0]), "mAP50": float(stats[1]),
                          "mAP75": float(stats[2]), "AR100": float(stats[8])}
        precision = evaluator.eval["precision"]
        area_index = evaluator.params.areaRngLbl.index("all")
        max_index = evaluator.params.maxDets.index(100)
        iou50_index = int(np.flatnonzero(np.isclose(evaluator.params.iouThrs, 0.5))[0])
        for k, cid in enumerate(evaluator.params.catIds):
            class_rows.append({"subset": subset, "category": gt.cats[cid]["name"],
                               "support": len(gt.getAnnIds(imgIds=ids, catIds=[cid])),
                               "AP50": mean_valid(precision[iou50_index, :, k, area_index, max_index]),
                               "AP50_95": mean_valid(precision[:, :, k, area_index, max_index])})
    with (output / "per_class_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(class_rows[0]))
        w.writeheader()
        w.writerows(class_rows)
    return result


def make_examples(root, gt, images, subsets, predictions, output):
    """Save fixed, reproducible examples with ground truth and predicted boxes."""
    from PIL import Image, ImageDraw
    truth_by_id = {}
    pred_by_id = {}
    for a in gt["annotations"]:
        truth_by_id.setdefault(a["image_id"], []).append(a)
    for a in predictions:
        if a["score"] >= 0.25:
            pred_by_id.setdefault(a["image_id"], []).append(a)
    palette = ["#00d2ff", "#ff5252", "#ffca28", "#66ff66", "#ff80ff", "#ff9c44"]
    examples = output / "examples"
    examples.mkdir()
    for subset, ids in subsets.items():
        for i, image_id in enumerate(sorted(ids)[:3], 1):
            source = Image.open(root / images[image_id]["file_name"]).convert("RGB")
            canvas = Image.new("RGB", (1284, 672), "#15212b")
            for offset, caption, items in [(0, "GROUND TRUTH", truth_by_id.get(image_id, [])),
                                           (644, "PREDICTIONS (score >= 0.25)", pred_by_id.get(image_id, []))]:
                canvas.paste(source, (offset, 32))
                d = ImageDraw.Draw(canvas)
                d.text((offset+8, 10), caption, fill="white")
                for a in items:
                    x, y, w, h = a["bbox"]
                    c = palette[a["category_id"] - 1]
                    d.rectangle((x+offset, y+32, x+w+offset, y+h+32), outline=c, width=2)
                    label = NAMES[a["category_id"]-1]
                    if "score" in a:
                        label += f" {a['score']:.2f}"
                    d.text((x+offset, max(32, y+20)), label, fill=c, stroke_width=1, stroke_fill="black")
            canvas.save(examples / f"{subset}_{i}.jpg", quality=90)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("/content/detection_test.zip"))
    parser.add_argument("--weights", type=Path, default=Path("/content/yolo11n_baseline_best.pt"))
    parser.add_argument("--root", type=Path, default=Path("/content/deep_pcb_official_test"))
    parser.add_argument("--output", type=Path, default=Path("/content/yolo11n_test_results"))
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    import torch
    import ultralytics
    from ultralytics import YOLO
    if args.device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available. Select a GPU runtime or use --device cpu.")
    if not args.weights.is_file():
        raise FileNotFoundError(f"Upload your trained checkpoint: {args.weights}")
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}. Preserve it and choose a new --output.")
    if not args.root.exists() or not any(args.root.iterdir()):
        unpack(args.archive, args.root)
    gt, images, subsets = verify(args.root)
    print("OFFICIAL TEST DATA VERIFIED: 500 images, 3140 boxes; subsets 168 / 332.")
    args.output.mkdir(parents=True)
    model = YOLO(str(args.weights))
    if dict(model.names) != dict(enumerate(NAMES)):
        raise ValueError(f"Wrong checkpoint categories: {model.names}")

    predictions = []
    inference_ms = []
    ids = sorted(images)
    for start in range(0, len(ids), 8):
        batch_ids = ids[start:start+8]
        paths = [str(args.root / images[i]["file_name"]) for i in batch_ids]
        results = model.predict(source=paths, imgsz=640, batch=8, conf=SCORE_FLOOR,
                                iou=NMS_IOU, max_det=MAX_DETECTIONS,
                                device=args.device, verbose=False, save=False)
        if len(results) != len(batch_ids):
            raise RuntimeError("Unexpected prediction batch size.")
        for image_id, path, result in zip(batch_ids, paths, results):
            if Path(result.path).name != Path(path).name:
                raise RuntimeError("Prediction order mismatch.")
            for box, score, cls in zip(result.boxes.xyxy.cpu().tolist(),
                                       result.boxes.conf.cpu().tolist(),
                                       result.boxes.cls.cpu().tolist()):
                x1, y1, x2, y2 = box
                if x2 <= x1 or y2 <= y1:
                    continue
                category = int(cls) + 1
                if category not in range(1, 7):
                    raise ValueError("Unexpected predicted class.")
                predictions.append({"image_id": image_id, "category_id": category,
                                    "bbox": [x1, y1, x2-x1, y2-y1], "score": float(score)})
            inference_ms.append(float(result.speed["inference"]))
        if min(start+8, len(ids)) % 100 == 0 or start+8 >= len(ids):
            print(f"Predicted {min(start+8, len(ids))}/{len(ids)} images")
    (args.output / "predictions_coco.json").write_text(json.dumps(predictions), encoding="utf-8")
    scores = coco_evaluate(args.root / "annotations/test.json", predictions,
                           {"all": ids, **subsets}, args.output)
    make_examples(args.root, gt, images, subsets, predictions, args.output)
    summary = {
        "model": "YOLO11n",
        "checkpoint_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "test_images": len(ids), "test_boxes": len(gt["annotations"]),
        "num_predictions": len(predictions),
        "protocol": {"evaluator": "pycocotools COCOeval bbox", "imgsz": 640,
                     "score_floor": SCORE_FLOOR, "nms_iou": NMS_IOU, "prediction_cap_per_image": MAX_DETECTIONS,
                     "coco_maxDets": [1, 10, 100]},
        "metrics": scores,
        "batched_model_inference_ms_per_image": sum(inference_ms)/len(inference_ms),
        "ultralytics_version": ultralytics.__version__, "torch_version": str(torch.__version__),
        "device": torch.cuda.get_device_name(int(args.device)) if args.device != "cpu" else "CPU",
    }
    (args.output / "test_summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    for name, metrics in scores.items():
        print(f"{name:25s} | AP50 {metrics['mAP50']:.4f} | AP50-95 {metrics['mAP50_95']:.4f} | AR100 {metrics['AR100']:.4f}")
    archive = shutil.make_archive(str(args.output), "zip", root_dir=args.output)
    print(f"TEST EVALUATION COMPLETE — {archive}")


if __name__ == "__main__":
    main()
