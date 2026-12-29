"""Evaluate the frozen Faster R-CNN detector with the exact YOLO COCO evaluator."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path


def load_module(path: Path, name: str):
    if not path.is_file():
        raise FileNotFoundError(f"Required source file not found: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def choose_common_evaluator(parent: Path) -> Path:
    # The Colab training session ran the suffixed copy of the YOLO evaluator.
    for name in ("evaluate_yolo_colab (1).py", "evaluate_yolo_colab.py"):
        path = parent / name
        if path.is_file():
            return path
    raise FileNotFoundError("Upload the evaluate_yolo_colab.py script from the project src folder.")


def main():
    parent = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("/content/fasterrcnn_baseline_results/fasterrcnn_baseline_best.pt"))
    parser.add_argument("--archive", type=Path, default=Path("/content/detection_test.zip"))
    parser.add_argument("--root", type=Path, default=Path("/content/deep_pcb_official_test"))
    parser.add_argument("--output", type=Path, default=Path("/content/fasterrcnn_test_results"))
    parser.add_argument("--training-script", type=Path, default=parent / "train_fasterrcnn_colab.py")
    parser.add_argument("--common-evaluator", type=Path)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    import torch
    import torchvision
    from torch.utils.data import DataLoader

    if args.batch_size < 1:
        raise ValueError("Batch size must be positive.")
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}. Choose a new --output.")
    if not args.weights.is_file():
        raise FileNotFoundError(f"Trained checkpoint not found: {args.weights}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Enable a Colab GPU runtime or use --device cpu.")
    training = load_module(args.training_script, "pcb_frcnn_training")
    common = load_module(args.common_evaluator or choose_common_evaluator(parent), "pcb_shared_coco_evaluator")

    # Only trusted project-generated state dictionary and metadata; no model retraining.
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    if checkpoint["config"] != training.CONFIG:
        raise ValueError("Checkpoint architecture configuration does not match the training script.")
    if int(checkpoint["epoch"]) != 7:
        raise ValueError("Expected the validation-selected epoch 7 checkpoint.")
    if training.CONFIG["classes"] != common.NAMES:
        raise ValueError("Category mappings differ.")
    if (training.CONFIG["score_floor"], training.CONFIG["nms_iou"],
        training.CONFIG["max_detections"]) != (common.SCORE_FLOOR, common.NMS_IOU, common.MAX_DETECTIONS):
        raise ValueError("Post-processing protocol differs from the YOLO evaluation.")

    model = training.build_model(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    params = sum(p.numel() for p in model.parameters())
    if params != 41_324_786:
        raise ValueError(f"Unexpected parameter count after restoring checkpoint: {params:,}")
    model = model.to(device).eval()
    print(f"FROZEN CHECKPOINT LOADED | epoch {checkpoint['epoch']} | {params:,} parameters")
    print("Validation selection metrics:", checkpoint["validation_metrics"])

    # Reuse the exact 500-image test set and the same subset verification.
    if not args.root.exists() or not any(args.root.iterdir()):
        common.unpack(args.archive, args.root)
    gt, images, subsets = common.verify(args.root)
    print("OFFICIAL TEST DATA VERIFIED: 500 images, 3140 boxes; subsets 168 / 332.")
    dataset = training.PCBDataset(args.root, gt, training=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=0, pin_memory=device.type == "cuda",
                        collate_fn=training.collate)
    args.output.mkdir(parents=True)
    predictions, forward_ms = training.predict(model, loader, device, progress=True)
    print(f"Generated {len(predictions)} scored predictions.")
    (args.output / "predictions_coco.json").write_text(json.dumps(predictions), encoding="utf-8")

    scores = common.coco_evaluate(args.root / "annotations/test.json", predictions,
                                  {"all": sorted(images), **subsets}, args.output)
    common.make_examples(args.root, gt, images, subsets, predictions, args.output)

    summary = {
        "model": "Faster R-CNN ResNet-50-FPN",
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "checkpoint_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "test_images": len(images), "test_boxes": len(gt["annotations"]),
        "num_predictions": len(predictions), "parameters": params,
        "protocol": {
            "evaluator": "pycocotools COCOeval bbox", "imgsz": 640,
            "score_floor": common.SCORE_FLOOR, "nms_iou": common.NMS_IOU,
            "prediction_cap_per_image": common.MAX_DETECTIONS, "coco_maxDets": [1, 10, 100],
        },
        "metrics": scores,
        "batched_model_forward_ms_per_image": forward_ms,
        "timing_batch_size": args.batch_size,
        "timing_note": "Model forward + native ROI/RPN postprocessing; not directly comparable to YOLO wrapper inference timer.",
        "torch_version": str(torch.__version__), "torchvision_version": torchvision.__version__,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
    }
    (args.output / "test_summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    for name, metrics in scores.items():
        print(f"{name:25s} | AP50 {metrics['mAP50']:.4f} | AP50-95 {metrics['mAP50_95']:.4f} | AR100 {metrics['AR100']:.4f}")
    print(f"Model forward time: {forward_ms:.3f} ms/image at batch size {args.batch_size}")
    archive = shutil.make_archive(str(args.output), "zip", root_dir=args.output)
    print(f"TEST EVALUATION COMPLETE — {archive}")


if __name__ == "__main__":
    main()
