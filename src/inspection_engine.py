"""Local inference and visualization utilities for the trained PCB models."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DEFECT_NAMES = ["Open", "Short", "Mousebite", "Spur", "Spurious copper", "Pin hole"]
CNN_NAMES = ["Normal", *DEFECT_NAMES]
MODEL_FILES = {
    "YOLO11n": "yolo11n_baseline_best.pt",
    "Faster R-CNN": "fasterrcnn_baseline_best.pt",
    "Custom CNN": "cnn_baseline_best.pt",
}
COLORS = dict(zip(DEFECT_NAMES, ["#42c9ff", "#ff657a", "#ffc84f", "#70e5a1", "#e1a2ff", "#ffa85b"]))
MAX_PIXELS = 16_000_000


@dataclass(frozen=True)
class Detection:
    class_name: str
    score: float
    xyxy: tuple[float, float, float, float]


def decode_image(data: bytes) -> Image.Image:
    """Read a user-selected raster safely and match grayscale DeepPCB input."""
    if not data or len(data) > 20 * 1024 * 1024:
        raise ValueError("Select a nonempty image up to 20 MB.")
    with Image.open(io.BytesIO(data)) as im:
        if im.format not in {"JPEG", "PNG", "BMP", "TIFF"}:
            raise ValueError("Choose a JPEG, PNG, BMP or TIFF image.")
        if im.width * im.height > MAX_PIXELS or min(im.size) < 8:
            raise ValueError("Image must be at least 8×8 and at most 16 million pixels.")
        return ImageOps.exif_transpose(im).convert("L").convert("RGB")


def image_identity(image: Image.Image) -> str:
    return hashlib.sha256(f"{image.size}|{image.mode}|".encode() + image.tobytes()).hexdigest()


def clipped_detection(name, score, bbox, size) -> Detection | None:
    values = tuple(map(float, bbox))
    score = float(score)
    if name not in DEFECT_NAMES or len(values) != 4 or not math.isfinite(score) or not 0 <= score <= 1:
        return None
    if not all(math.isfinite(x) for x in values):
        return None
    w, h = size
    x1, y1, x2, y2 = values
    x1, x2 = (min(w, max(0.0, x)) for x in (x1, x2))
    y1, y2 = (min(h, max(0.0, y)) for y in (y1, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return Detection(name, score, (x1, y1, x2, y2))


def filter_detections(detections, threshold: float) -> list[Detection]:
    if not 0 <= threshold <= 1:
        raise ValueError("Display threshold must be between zero and one.")
    return sorted((d for d in detections if d.score >= threshold), key=lambda d: -d.score)


def counts_by_class(detections) -> dict[str, int]:
    counts = Counter(d.class_name for d in detections)
    return {name: counts[name] for name in DEFECT_NAMES}


def context_crop(image: Image.Image, box) -> Image.Image:
    """Use the same surrounding square-crop concept as CNN dataset preparation."""
    x1, y1, x2, y2 = box
    size = min(min(image.size), max(48, math.ceil(1.5 * max(x2-x1, y2-y1))))
    left = max(0, min(image.width - size, int((x1+x2-size)/2)))
    top = max(0, min(image.height - size, int((y1+y2-size)/2)))
    return image.crop((left, top, left+size, top+size))


def patch_pixels(image: Image.Image) -> np.ndarray:
    return np.array(image.convert("L").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.uint8)


def draw_detections(image: Image.Image, detections: list[Detection], *, ground_truth=False) -> Image.Image:
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    width = max(2, round(min(canvas.size) / 320))
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size=max(12, round(min(canvas.size) / 48)))
    except OSError:
        font = ImageFont.load_default()
    for d in detections:
        x1,y1,x2,y2 = d.xyxy
        color = COLORS[d.class_name]
        draw.rectangle((x1,y1,x2,y2), outline=color, width=width)
        label = d.class_name if ground_truth else f"{d.class_name} {d.score:.0%}"
        box = draw.textbbox((0,0), label, font=font)
        tw, th = box[2]-box[0]+8, box[3]-box[1]+6
        left = max(0, min(int(x1), canvas.width-tw))
        top = max(0, int(y1)-th)
        draw.rectangle((left,top,left+tw,top+th),fill="#10202b")
        draw.text((left+4,top+3-box[1]),label,fill=color,font=font)
    return canvas


def png_bytes(image: Image.Image) -> bytes:
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def detection_report(model, source, image_size, threshold, elapsed_ms, detections):
    return {
        "model": model, "image": source, "image_size": list(image_size),
        "display_score_threshold": threshold, "detected_boxes": len(detections),
        "counts": counts_by_class(detections), "inference_call_ms": round(elapsed_ms, 3),
        "detections": [asdict(d) for d in detections],
        "scope": "Experimental DeepPCB visual inspection; not an industrial quality-control certification.",
        "notes": "Uncalibrated model scores; absence of displayed boxes does not prove absence of defects.",
    }


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_manifest(root: Path = ROOT):
    return read_json(root / "data/processed/detection/annotations/test.json")


def load_model(name: str, root: Path = ROOT):
    """Load only the project's own trained checkpoints. No retraining or remote weights."""
    if name not in MODEL_FILES:
        raise ValueError(f"Unknown model: {name}")
    path = root / "models" / MODEL_FILES[name]
    if not path.is_file():
        raise FileNotFoundError(f"Missing trained checkpoint: {path.name}")
    import torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if name == "YOLO11n":
        from ultralytics import YOLO
        model = YOLO(str(path))
        if dict(model.names) != dict(enumerate(DEFECT_NAMES)):
            raise ValueError("YOLO checkpoint class mapping mismatch.")
        return model
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if name == "Faster R-CNN":
        from train_fasterrcnn_colab import CONFIG, build_model
        if checkpoint["config"] != CONFIG:
            raise ValueError("Faster R-CNN checkpoint architecture mismatch.")
        model = build_model(pretrained=False)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        return model.eval()
    from cnn_model import PCBDefectCNN
    if list(checkpoint["class_names"]) != CNN_NAMES or checkpoint["input_size"] != 64:
        raise ValueError("CNN checkpoint class mapping/input mismatch.")
    model = PCBDefectCNN(num_classes=7)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    mean, std = float(checkpoint["normalization_mean"]), float(checkpoint["normalization_std"])
    if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
        raise ValueError("Invalid CNN normalization.")
    return (model.eval(), mean, std)


def detect(name: str, model, image: Image.Image):
    """Run inference with the fixed evaluation post-processing settings."""
    import torch
    image = image.convert("L").convert("RGB")
    start = time.perf_counter()
    if name == "YOLO11n":
        result = model.predict(source=image, imgsz=640, conf=0.001, iou=0.7,
                               max_det=100, device="cpu", verbose=False, save=False)[0]
        raw = zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist(),
                  [int(x)+1 for x in result.boxes.cls.cpu().tolist()])
    elif name == "Faster R-CNN":
        from torchvision.transforms.functional import pil_to_tensor
        tensor = pil_to_tensor(image).float().div_(255)
        with torch.inference_mode():
            result = model([tensor])[0]
        raw = zip(result["boxes"].cpu().tolist(), result["scores"].cpu().tolist(), result["labels"].cpu().tolist())
    else:
        raise ValueError("Select a full-image detector.")
    elapsed = 1000 * (time.perf_counter() - start)
    detections = []
    for box, score, category in raw:
        if 1 <= category <= 6:
            d = clipped_detection(DEFECT_NAMES[category-1], score, box, image.size)
            if d:
                detections.append(d)
    return sorted(detections, key=lambda x: -x.score), elapsed


def classify_patch(bundle, image: Image.Image):
    import torch
    model, mean, std = bundle
    pixels = patch_pixels(image)
    tensor = torch.from_numpy(pixels.copy()).float().div_(255).sub_(mean).div_(std)[None, None]
    with torch.inference_mode():
        start = time.perf_counter()
        scores = torch.softmax(model(tensor), 1)[0].cpu().tolist()
        elapsed = 1000 * (time.perf_counter() - start)
    return dict(zip(CNN_NAMES, scores)), elapsed
