# AI-Based PCB Visual Inspection System

A deep-learning inspection system for detecting and classifying printed circuit board (PCB) defects from aligned images. The project combines a custom convolutional neural network trained from scratch, two transfer-learned object detectors, a controlled performance benchmark, and a local interactive application.

## Results at a glance

### Full-image detection

Both detectors were evaluated with the same COCO bounding-box evaluation protocol on all 500 official DeepPCB test images (3,140 annotated defects).

| Model | mAP@50 | mAP@50–95 | AR100 | CPU mean latency | Checkpoint size |
|---|---:|---:|---:|---:|---:|
| YOLO11n | 95.32% | 66.55% | 72.49% | **76.79 ms** | **5.51 MB** |
| Faster R-CNN ResNet-50-FPN | **95.64%** | **74.51%** | **81.84%** | 1,370.90 ms | 165.82 MB |

The local CPU latency benchmark uses 30 identical test images, two repetitions, three warm-up calls per model, batch size one, 640×640 inputs, and alternated model order. YOLO11n is approximately 17.85× faster in mean latency on this specific computer. Faster R-CNN yields 7.96 percentage points higher mAP@50–95.

### Custom CNN — patch classification

- 95.26% test accuracy (3,255 correct predictions out of 3,417 patches)
- 95.20% macro F1
- 155,511 trainable parameters
- Seven classes, including normal background, with 64×64 grayscale input

Classification accuracy is **not** directly comparable to object detection mAP.

## System architecture

```mermaid
flowchart LR
    A[DeepPCB dataset] --> B[Dataset inspection and group-disjoint validation]
    B --> C[64 x 64 contextual patches]
    B --> D[640 x 640 full images and boxes]
    C --> E[Custom CNN]
    D --> F[YOLO11n]
    D --> G[Faster R-CNN]
    E --> H[Classification evaluation]
    F --> I[Shared COCO bbox evaluation]
    G --> I
    F --> J[Paired CPU benchmark]
    G --> J
    E --> K[Streamlit inspection app]
    F --> K
    G --> K
```

The six annotated defect types are Open, Short, Mousebite, Spur, Spurious copper and Pin hole. Normal is a seventh class only for the patch classifier; it is background for the detectors.

## Features

- Reproducible dataset validation and conversion to NumPy, YOLO and COCO formats.
- PCB-group-disjoint validation and an independent official test evaluation.
- Custom lightweight CNN implemented with PyTorch.
- Fine-tuning of YOLO11n and Faster R-CNN with small-object anchors.
- Shared COCO bounding-box metrics, per-class scores and separate shared/unseen PCB group reports.
- A local Streamlit application for single-image inspection, side-by-side detector comparison, candidate crop classification, confidence filtering and PNG/JSON exports.
- Standardized warmed CPU latency benchmark and offline utility tests.

## Project layout

```text
AI-PCB-Visual-Inspection/
├── src/
│   ├── inspect_dataset.py
│   ├── prepare_cnn_dataset.py
│   ├── cnn_model.py
│   ├── train_cnn.py
│   ├── evaluate_cnn.py
│   ├── prepare_detection_dataset.py
│   ├── evaluate_yolo_colab.py
│   ├── train_fasterrcnn_colab.py
│   ├── evaluate_fasterrcnn_colab.py
│   ├── inspection_engine.py
│   ├── inspection_app.py
│   └── benchmark_detectors.py
├── notebooks/
│   └── train_yolo11n_colab.ipynb
├── tests/
│   └── test_inspection_engine.py
├── docs/
│   ├── TECHNICAL_REPORT.md
│   ├── REPRODUCIBILITY.md
│   ├── THIRD_PARTY_NOTICES.md
│   └── results_summary.csv
├── data/                  # generated locally; excluded from Git
├── models/                # trained locally/in Colab; excluded from Git
├── results/               # generated locally; excluded from Git
├── APP_GUIDE.md
└── requirements_app.txt
```

## Run the local application

The project was developed with Python 3.12 on Windows. Follow the [reproduction guide](docs/REPRODUCIBILITY.md) to prepare the dataset and checkpoints. Install application dependencies into the existing CPU PyTorch environment:

```powershell
python -m pip install -r requirements_app.txt
python -m unittest discover -s tests -p test_inspection_engine.py -v
python -m streamlit run .\src\inspection_app.py --server.address 127.0.0.1
```

Open the local URL printed in the terminal. Select a benchmark image or upload an aligned PCB image, choose a detector and run inspection. The CNN workspace classifies contextual crops or previously prepared patches. The Model results workspace reads the generated evaluation files.

Expected checkpoint filenames inside `models/`:

- `cnn_baseline_best.pt`
- `yolo11n_baseline_best.pt`
- `fasterrcnn_baseline_best.pt`

## Documentation

- [Technical report](docs/TECHNICAL_REPORT.md)
- [Reproducibility and training workflow](docs/REPRODUCIBILITY.md)
- [Third-party model and dataset notices](docs/THIRD_PARTY_NOTICES.md)
- [Recorded numerical results](docs/results_summary.csv)
- [Application guide](APP_GUIDE.md)

## Limitations and provenance

DeepPCB contains aligned, thresholded PCB image pairs, including artificially introduced defects. Some official test PCB groups also occur in the training/validation split. We report the 332-image unseen-group subset separately. The results describe this specific benchmark, not production-ready industrial inspection or performance on arbitrary camera images. Confidence scores are not calibrated probabilities.

## License

The original project source code is licensed under the [GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE). Third-party software, datasets and model assets retain their respective licenses and terms.

This is a source-only repository: dataset images, pretrained and fine-tuned checkpoints, and generated full evaluation outputs are not bundled. Follow the reproduction guide to obtain data and train models locally, subject to applicable terms. Consult the [third-party notices](docs/THIRD_PARTY_NOTICES.md) before distributing checkpoints, dataset images, or a hosted derivative.

## Author

**Anass Ait Yakoub**  
Electrical Engineering Student, Concordia University

[GitHub profile](https://github.com/Anass-AitYakoub)
