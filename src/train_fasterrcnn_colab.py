"""Train a COCO-pretrained Faster R-CNN ResNet-50-FPN PCB detector (train/val only)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

NAMES = ["Open", "Short", "Mousebite", "Spur", "Spurious copper", "Pin hole"]
EXPECTED = {
    "train": (800, [1005, 825, 1032, 888, 778, 810]),
    "val": (200, [278, 203, 347, 254, 232, 221]),
}
GROUPS = {
    "train": {"group13000", "group20085", "group44000", "group50600", "group77000", "group92000"},
    "val": {"group00041"},
}
CONFIG = {
    "architecture": "fasterrcnn_resnet50_fpn",
    "classes": NAMES,
    "num_classes_including_background": 7,
    "imgsz": 640,
    "anchors": [16, 32, 64, 128, 256],
    "aspect_ratios": [0.5, 1.0, 2.0],
    "score_floor": 0.001,
    "nms_iou": 0.7,
    "max_detections": 100,
    "trainable_backbone_layers": 3,
}


def unpack(archive, root):
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Dataset directory already exists: {root}")
    root.mkdir(parents=True, exist_ok=True)
    seen = set()
    with ZipFile(archive) as z:
        for entry in z.infolist():
            if entry.is_dir():
                continue
            p = PurePosixPath(entry.filename)
            allowed = (
                p.as_posix() in {"annotations/train.json", "annotations/val.json"}
                or (len(p.parts) == 3 and p.parts[:2] in
                    {("images", "train"), ("images", "val")} and p.suffix.lower() == ".jpg")
            )
            if not allowed or p in seen or "\\" in entry.filename or p.name in {".", ".."}:
                raise ValueError(f"Unexpected archive member: {entry.filename}")
            seen.add(p)
            target = root.joinpath(*p.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(entry) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)


def verify(root):
    gt_by_split = {}
    seen_ids = set()
    seen_files = set()
    for split, (n, counts) in EXPECTED.items():
        gt = json.loads((root / "annotations" / f"{split}.json").read_text(encoding="utf-8"))
        images = gt["images"]
        ids = {int(im["id"]) for im in images}
        if len(images) != n or len(ids) != n or ids & seen_ids:
            raise ValueError(f"{split}: unexpected image count or duplicate IDs")
        seen_ids |= ids
        if {int(c["id"]): c["name"] for c in gt["categories"]} != dict(enumerate(NAMES, 1)):
            raise ValueError("Unexpected COCO category mapping")
        observed_groups, image_paths = set(), set()
        for im in images:
            p = PurePosixPath(im["file_name"])
            if len(p.parts) != 3 or p.parts[:2] != ("images", split) or p.suffix.lower() != ".jpg":
                raise ValueError(f"Invalid image path: {p}")
            f = root.joinpath(*p.parts)
            if not f.is_file() or not f.stat().st_size or (im["width"], im["height"]) != (640, 640):
                raise ValueError(f"Invalid image metadata or missing file: {f}")
            observed_groups.add(p.name.split("__", 1)[0])
            image_paths.add(f.resolve())
            if p.name in seen_files:
                raise ValueError(f"Duplicate sample filename: {p.name}")
            seen_files.add(p.name)
        if observed_groups != GROUPS[split] or image_paths != {p.resolve() for p in (root / "images" / split).glob("*.jpg")}:
            raise ValueError(f"{split}: unexpected groups or files: {observed_groups}")
        ann = gt["annotations"]
        if len({a["id"] for a in ann}) != len(ann):
            raise ValueError("Duplicate annotation IDs")
        if Counter(int(a["category_id"]) for a in ann) != Counter(dict(enumerate(counts, 1))):
            raise ValueError(f"{split}: unexpected annotation counts")
        for a in ann:
            x, y, w, h = a["bbox"]
            if int(a["image_id"]) not in ids or not (0 <= x < x+w <= 640 and 0 <= y < y+h <= 640):
                raise ValueError(f"Invalid annotation: {a['id']}")
        gt_by_split[split] = gt
        print(f"{split.upper()}: {n} images, {len(ann)} bounding boxes")
    assert not GROUPS["train"] & GROUPS["val"]
    print("DATASET VERIFIED — zero train/validation group overlap; test not loaded.")
    return gt_by_split


class PCBDataset:
    def __init__(self, root, gt, training=False):
        self.root = root
        self.images = sorted(gt["images"], key=lambda x: x["id"])
        self.annotations = defaultdict(list)
        self.training = training
        for a in gt["annotations"]:
            self.annotations[int(a["image_id"])].append(a)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        import torch
        from PIL import Image
        from torchvision.transforms.functional import pil_to_tensor
        im = self.images[index]
        image_id = int(im["id"])
        with Image.open(self.root / im["file_name"]) as file:
            image = pil_to_tensor(file.convert("RGB")).float().div_(255.0)
        if image.shape != (3, 640, 640):
            raise ValueError(f"Unexpected size: {im['file_name']}")
        entries = self.annotations[image_id]
        boxes = torch.tensor([[x, y, x+w, y+h] for x,y,w,h in (a["bbox"] for a in entries)], dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor([a["category_id"] for a in entries], dtype=torch.int64)
        # Flips preserve tiny PCB defects and transform boxes in pixel coordinates.
        if self.training and random.random() < 0.5:
            image = image.flip(-1)
            boxes[:, [0, 2]] = 640 - boxes[:, [2, 0]]
        if self.training and random.random() < 0.5:
            image = image.flip(-2)
            boxes[:, [1, 3]] = 640 - boxes[:, [3, 1]]
        return image, {"boxes": boxes, "labels": labels, "image_id": torch.tensor(image_id)}


def collate(batch):
    return tuple(zip(*batch))


def build_model(pretrained=True):
    from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
    from torchvision.models.detection.anchor_utils import AnchorGenerator
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.ops.misc import FrozenBatchNorm2d
    anchors = AnchorGenerator(
        sizes=tuple((s,) for s in CONFIG["anchors"]),
        aspect_ratios=(tuple(CONFIG["aspect_ratios"]),) * 5,
    )
    kwargs = dict(min_size=640, max_size=640, rpn_anchor_generator=anchors,
                  box_score_thresh=CONFIG["score_floor"], box_nms_thresh=CONFIG["nms_iou"],
                  box_detections_per_img=CONFIG["max_detections"])
    if pretrained:
        model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1,
                                        trainable_backbone_layers=3, **kwargs)
        model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, 7)
    else:
        # Use FrozenBatchNorm for compatibility with the pretrained COCO backbone.
        # Pretrained backbone path is normally used when training. On checkpoint
        # reconstruction no weight downloads are needed; normalize BN to frozen.
        from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
        from torchvision.models.detection import FasterRCNN
        backbone = resnet_fpn_backbone(backbone_name="resnet50", weights=None,
                                       norm_layer=FrozenBatchNorm2d, trainable_layers=3)
        model = FasterRCNN(backbone, num_classes=7, **kwargs)
    # COCO V1 uses zero epsilon in FrozenBatchNorm; preserve it on reconstruction.
    for module in model.modules():
        if isinstance(module, FrozenBatchNorm2d):
            module.eps = 0.0
    return model


def move_batch(images, targets, device):
    return ([im.to(device, non_blocking=True) for im in images],
            [{k: v.to(device, non_blocking=True) for k,v in t.items()} for t in targets])


def train_step(model, imgs, targets, optimizer, scaler, device):
    import torch
    imgs, targets = move_batch(imgs, targets, device)
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
        terms = model(imgs, targets)
        loss = sum(terms.values())
    if not torch.isfinite(loss).item():
        raise RuntimeError(f"Non-finite loss: {terms}")
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 10.0)
    scaler.step(optimizer)
    scaler.update()
    return {"loss": float(loss.detach()), **{k: float(v.detach()) for k,v in terms.items()}}


def predict(model, loader, device, progress=False):
    import torch
    model.eval()
    predictions = []
    seconds, n = 0.0, 0
    with torch.inference_mode():
        for imgs, targets in loader:
            imgs = [im.to(device, non_blocking=True) for im in imgs]
            if device.type == "cuda":
                torch.cuda.synchronize()
            begin = time.perf_counter()
            outputs = model(imgs)
            if device.type == "cuda":
                torch.cuda.synchronize()
            seconds += time.perf_counter() - begin
            for out, target in zip(outputs, targets):
                image_id = int(target["image_id"])
                for box, score, label in zip(out["boxes"].cpu().tolist(), out["scores"].cpu().tolist(), out["labels"].cpu().tolist()):
                    x1,y1,x2,y2 = box
                    if x2 <= x1 or y2 <= y1 or not 1 <= label <= 6:
                        continue
                    predictions.append(dict(image_id=image_id, category_id=int(label),
                        bbox=[x1,y1,x2-x1,y2-y1], score=float(score)))
                n += 1
            if progress and n % 100 == 0:
                print(f"Predicted {n}/{len(loader.dataset)} images", flush=True)
    return predictions, 1000.0 * seconds / max(n, 1)


def evaluate(gt_path, predictions, ids=None, quiet=False):
    """Same COCO bbox evaluation, IoU thresholds and maxDets as YOLO test."""
    import contextlib
    import io
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
        gt = COCO(str(gt_path)); gt.dataset.setdefault("info", {})
        if predictions:
            dt = gt.loadRes(predictions)
        else:
            dt = COCO()
            dt.dataset = dict(images=gt.dataset["images"], categories=gt.dataset["categories"], annotations=[])
            dt.createIndex()
        evaluator = COCOeval(gt, dt, "bbox")
        if ids is not None:
            evaluator.params.imgIds = sorted(ids)
        evaluator.params.maxDets = [1, 10, 100]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    s = evaluator.stats
    return {"mAP50_95": float(s[0]), "mAP50": float(s[1]), "mAP75": float(s[2]), "AR100": float(s[8])}


def save_checkpoint(path, model, epoch, metrics):
    import torch
    payload = {"model_state_dict": {k: v.detach().cpu() for k,v in model.state_dict().items()},
               "epoch": epoch, "validation_metrics": metrics, "config": CONFIG}
    torch.save(payload, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("/content/detection_frcnn_trainval.zip"))
    parser.add_argument("--root", type=Path, default=Path("/content/deep_pcb_frcnn_trainval"))
    parser.add_argument("--output", type=Path, default=Path("/content/fasterrcnn_baseline_results"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    import torch
    import torchvision
    import numpy as np
    from torch.utils.data import DataLoader
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available; select a Colab GPU runtime.")
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("Positive epochs/batch-size required")
    if not args.smoke_test and args.output.exists():
        raise FileExistsError(f"Output exists: {args.output}. Choose a fresh --output.")
    device = torch.device("cuda:0")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    if not args.root.exists() or not any(args.root.iterdir()):
        unpack(args.archive, args.root)
    gt = verify(args.root)
    train = PCBDataset(args.root, gt["train"], training=True)
    val = PCBDataset(args.root, gt["val"], training=False)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                              pin_memory=True, collate_fn=collate, generator=generator)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                            pin_memory=True, collate_fn=collate)
    model = build_model(pretrained=True).to(device)
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                                lr=0.0025, momentum=0.9, weight_decay=0.0005)
    scaler = torch.amp.GradScaler("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | torchvision {torchvision.__version__}")
    print(f"Faster R-CNN | parameters: {params:,} | trainable: {trainable:,} | batch size: {args.batch_size}")
    print("640x640; 6 foreground classes + background; small-object anchors: 16/32/64/128/256.")
    if args.smoke_test:
        model.train()
        imgs, targets = next(iter(train_loader))
        terms = train_step(model, imgs, targets, optimizer, scaler, device)
        model.eval()
        imgs, _ = next(iter(val_loader))
        with torch.inference_mode():
            outputs = model([img.to(device) for img in imgs])
        print(f"Smoke loss: {terms['loss']:.4f} | validation outputs: {len(outputs)}")
        print("SMOKE TEST PASSED — forward, backward, optimizer and inference.")
        return
    args.output.mkdir(parents=True)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[6, 8], gamma=0.2)
    best_ap = -1.0
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs+1):
        model.train()
        epoch_started = time.perf_counter()
        sums = defaultdict(float)
        for i, (imgs, targets) in enumerate(train_loader, 1):
            # Warm up the first epoch to reduce divergence after head replacement.
            if epoch == 1:
                factor = min(1.0, 0.1 + 0.9 * i / min(100, len(train_loader)))
                for group in optimizer.param_groups:
                    group["lr"] = 0.0025 * factor
            terms = train_step(model, imgs, targets, optimizer, scaler, device)
            for k,v in terms.items():
                sums[k] += v
            if i % 100 == 0 or i == len(train_loader):
                print(f"Epoch {epoch:02d}/{args.epochs} | batch {i}/{len(train_loader)} | loss {sums['loss']/i:.4f}", flush=True)
        preds, inference = predict(model, val_loader, device)
        metrics = evaluate(args.root / "annotations/val.json", preds, quiet=True)
        row = {"epoch": epoch, **{k: v/len(train_loader) for k,v in sums.items()}, **metrics,
               "lr": optimizer.param_groups[0]["lr"], "seconds": time.perf_counter()-epoch_started}
        history.append(row)
        improved = metrics["mAP50_95"] > best_ap
        if improved:
            best_ap = metrics["mAP50_95"]
            save_checkpoint(args.output / "fasterrcnn_baseline_best.pt", model, epoch, metrics)
            (args.output / "best_validation_predictions.json").write_text(json.dumps(preds), encoding="utf-8")
            best_summary = {"best_epoch": epoch, **metrics, "validation_forward_ms_per_image": inference}
            (args.output / "best_validation_metrics.json").write_text(json.dumps(best_summary, indent=2), encoding="utf-8")
        with (args.output / "training_history.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader(); writer.writerows(history)
        print(f"EPOCH {epoch:02d} | loss {row['loss']:.4f} | val AP50 {metrics['mAP50']:.4f} | val AP50-95 {metrics['mAP50_95']:.4f} | {row['seconds']:.1f}s" + (" | BEST SAVED" if improved else ""), flush=True)
        scheduler.step()

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(11,4))
    epochs = [r["epoch"] for r in history]
    axes[0].plot(epochs,[r["loss"] for r in history],marker="o")
    axes[0].set(title="Training loss",xlabel="Epoch",ylabel="Loss")
    for name in ["mAP50","mAP50_95"]:
        axes[1].plot(epochs,[r[name] for r in history],marker="o",label=name)
    axes[1].set(title="Group-held-out validation",xlabel="Epoch",ylabel="COCO AP",ylim=(0,1))
    axes[1].legend(); fig.tight_layout(); fig.savefig(args.output / "training_curves.png",dpi=150); plt.close(fig)
    summary = {"model": "COCO-pretrained Faster R-CNN ResNet-50-FPN", "config": CONFIG,
               "parameters": params, "trainable_parameters": trainable,
               "epochs": args.epochs, "batch_size": args.batch_size, "seed": args.seed,
               "optimizer": "SGD", "initial_lr": 0.0025, "train_images": 800, "val_images": 200,
               "official_test_evaluated": False, "training_seconds": time.perf_counter()-started,
               "torch_version": str(torch.__version__), "torchvision_version": torchvision.__version__,
               "gpu": torch.cuda.get_device_name(0),
               **json.loads((args.output / "best_validation_metrics.json").read_text())}
    (args.output / "training_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))
    archive = shutil.make_archive(str(args.output), "zip", root_dir=args.output)
    print(f"TRAINING COMPLETE — {archive}")


if __name__ == "__main__":
    main()
