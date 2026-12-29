"""Paired, warmed single-image CPU latency comparison for YOLO11n and Faster R-CNN."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import statistics
import time
from pathlib import Path

import numpy as np

from inspection_engine import ROOT, MODEL_FILES, decode_image, detect, load_model, read_csv

MODELS = ["YOLO11n", "Faster R-CNN"]
SUBSETS = ["seen_trainval_group", "unseen_trainval_group"]


def choose_samples(rows, count, seed):
    """Select an equal-size deterministic sample from the two official test subsets."""
    rng = random.Random(seed)
    selected = []
    for subset in SUBSETS:
        candidates = sorted((r for r in rows if r["split"] == "test" and r["test_subset"] == subset),
                            key=lambda r: r["image_path"])
        if len(candidates) < count:
            raise ValueError(f"{subset}: only {len(candidates)} samples, need {count}")
        selected.extend(rng.sample(candidates, count))
    identities = [r["image_path"] for r in selected]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate test samples.")
    rng.shuffle(selected)
    return selected


def summarize(values):
    if not values or any(not np.isfinite(x) or x <= 0 for x in values):
        raise ValueError("Expected positive finite timings.")
    mean = statistics.mean(values)
    return {"calls": len(values), "mean_ms": mean, "median_ms": statistics.median(values),
            "p95_ms": float(np.percentile(values, 95)), "min_ms": min(values), "max_ms": max(values),
            "std_ms": statistics.stdev(values) if len(values) > 1 else 0.0,
            "images_per_second": 1000.0 / mean}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-subset", type=int, default=15)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/benchmark/cpu_single_image")
    args = parser.parse_args()
    if min(args.per_subset,args.repeats,args.warmup) < 1 or args.threads not in range(1,5):
        raise ValueError("Positive sample/repeat/warm-up counts and 1–4 threads are required.")
    if args.output_dir.exists():
        raise FileExistsError(f"Output already exists: {args.output_dir}. Use --output-dir to preserve prior results.")

    # Set common limits before importing the inference backends.
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    import torch
    import torchvision
    import ultralytics
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    rows = read_csv(ROOT / "data/processed/detection/split_manifest.csv")
    selected = choose_samples(rows, args.per_subset,args.seed)
    print(f"Paired benchmark: {len(selected)} unique test images, {args.repeats} repeats, {args.warmup} warm-up calls/model, CPU batch 1.")
    images = {}
    data_root = ROOT / "data/processed/detection"
    for row in selected:
        rel = Path(row["image_path"])
        if rel.parts[:2] != ("images","test") or rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"Unexpected test image path: {rel}")
        image = decode_image((data_root/rel).read_bytes())
        if image.size != (640,640):
            raise ValueError(f"Unexpected image size: {rel}")
        images[row["image_path"]] = image
    # Warm-ups use validation images, not timed test inputs.
    validation = sorted((data_root/"images/val").glob("*.jpg"))
    if not validation:
        raise FileNotFoundError("Missing validation images for warm-up.")
    warm = [decode_image(validation[i % len(validation)].read_bytes()) for i in range(args.warmup)]
    models = {}
    load_ms = {}
    for name in MODELS:
        print(f"Loading {name}...",flush=True)
        start = time.perf_counter_ns()
        models[name] = load_model(name)
        load_ms[name] = (time.perf_counter_ns()-start)/1e6
        torch.set_num_threads(args.threads)
        for image in warm:
            detect(name,models[name],image)
        print(f"Warm-up complete: {name}",flush=True)

    args.output_dir.mkdir(parents=True)
    fieldnames = ["model","image","subset","repeat","order","elapsed_ms","detections"]
    timings = []
    print("MEASURING INFERENCE...",flush=True)
    with (args.output_dir/"timings.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=fieldnames)
        writer.writeheader()
        for rep in range(args.repeats):
            for i,row in enumerate(selected):
                # Alternate order to reduce systematic first/second-model bias.
                order = MODELS if (i+rep)%2 == 0 else list(reversed(MODELS))
                for position,name in enumerate(order,1):
                    torch.set_num_threads(args.threads)
                    start = time.perf_counter_ns()
                    predictions,_ = detect(name,models[name],images[row["image_path"]])
                    elapsed = (time.perf_counter_ns()-start)/1e6
                    result = {"model":name,"image":row["image_path"],"subset":row["test_subset"],
                              "repeat":rep+1,"order":position,"elapsed_ms":elapsed,"detections":len(predictions)}
                    timings.append(result)
                    writer.writerow(result); f.flush()
                if (i+1)%5 == 0 or i+1 == len(selected):
                    print(f"Repeat {rep+1}/{args.repeats} | {i+1}/{len(selected)} paired images",flush=True)

    results = {name:summarize([row["elapsed_ms"] for row in timings if row["model"] == name]) for name in MODELS}
    summary = {
        "protocol": "Warmed CPU batch-1 end-to-end detection call; in-memory decoded image through final Python detections; excludes model loading, disk I/O, rendering and export.",
        "sample_count":len(selected),"samples_per_subset":args.per_subset,"seed":args.seed,
        "repeats":args.repeats,"warmup_calls_per_model":args.warmup,
        "torch_threads_requested":args.threads,"torch_threads_actual":torch.get_num_threads(),
        "torch_interop_threads":torch.get_num_interop_threads(),"device":"CPU","batch_size":1,"image_size":[640,640],
        "score_floor":0.001,"nms_iou":0.7,"max_detections":100,
        "versions":{"python":platform.python_version(),"torch":str(torch.__version__),"torchvision":torchvision.__version__,
                    "ultralytics":ultralytics.__version__},
        "hardware":{"processor":platform.processor(),"logical_cpus":os.cpu_count(),"platform":platform.system()},
        "checkpoint_sha256":{name:hashlib.sha256((ROOT/"models"/MODEL_FILES[name]).read_bytes()).hexdigest() for name in MODELS},
        "model_load_ms":load_ms,"models":results,
        "note":"Latency on this machine only; no accuracy tuning or model training. CNN patch classification is a different task and is excluded from the detector comparison.",
    }
    (args.output_dir/"benchmark_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print("="*72)
    print("STANDARDIZED CPU BENCHMARK — 640×640, BATCH 1")
    for name,values in results.items():
        print(f"{name:15s} | calls {values['calls']:3d} | mean {values['mean_ms']:.2f} ms | median {values['median_ms']:.2f} ms | P95 {values['p95_ms']:.2f} ms | {values['images_per_second']:.2f} img/s")
    print(f"BENCHMARK COMPLETE — {args.output_dir}")


if __name__ == "__main__":
    main()
