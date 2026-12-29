# Technical Report — AI-Based PCB Visual Inspection System

**Author:** Anass Ait Yakoub  
**Project:** Electrical Engineering Portfolio · December 2026

## 1. Objective

The system explores automated visual quality inspection of printed circuit boards using computer vision. Its objectives are to identify six defect types, compare lightweight and heavier object-detection architectures under a common evaluation protocol, quantify CPU inference latency, and demonstrate local inference in a usable inspection interface.

Three models were implemented or fine-tuned: a custom CNN for cropped-region classification, YOLO11n for single-stage full-image detection, and Faster R-CNN with ResNet-50 and a feature pyramid network for two-stage full-image detection. The classifier and detectors address different prediction tasks. This report does not rank classification accuracy against detection average precision.

## 2. Data and experimental design

The public [DeepPCB project](https://github.com/tangsanli5201/DeepPCB) provides paired aligned reference/test images. The experiment uses the test-side image of each pair and its annotated bounding boxes. The source images are thresholded and 640×640 pixels. Some defect examples in the source dataset were introduced artificially.

The official lists contain 1,000 train/validation and 500 test image pairs. Inspection verified all 1,500 pairs, consistent image sizes, and no duplicate sample IDs across the official partitions. Seven PCB groups are shared between the official train/validation and test lists; consequently, the official test is not wholly group-independent.

The training/validation split holds out group00041. The six training groups are group13000, group20085, group44000, group50600, group77000 and group92000. There is zero group overlap between training and validation.

| Split | Images | Annotated boxes |
|---|---:|---:|
| Train | 800 | 5,338 |
| Validation | 200 | 1,535 |
| Official test | 500 | 3,140 |
| **Total** | **1,500** | **10,013** |

| Defect | Training boxes | Validation boxes | Test boxes |
|---|---:|---:|---:|
| Open | 1,005 | 278 | 659 |
| Short | 825 | 203 | 478 |
| Mousebite | 1,032 | 347 | 586 |
| Spur | 888 | 254 | 483 |
| Spurious copper | 778 | 232 | 464 |
| Pin hole | 810 | 221 | 470 |

The official test subsets comprise 168 images from groups present in train/validation and 332 images from groups absent from both. The detectors use the identical split and annotation sets. The dataset is exported in YOLO normalized center/width/height format and COCO pixel bounding-box format. The annotation importer also reconciles dataset image IDs and class IDs.

### 2.1 Patch-classification dataset

Contextual crops are centered on annotated defect boxes, scaled to include surrounding PCB traces, and resized to 64×64 grayscale. Ambiguous crops containing other annotations are excluded. A normal crop is sampled from each full image in a region without an annotated defect.

| Split | Patches |
|---|---:|
| Train | 5,490 |
| Validation | 1,559 |
| Test | 3,417 |
| Total | 10,466 |

The train/validation/test preparation excluded 648/176/223 ambiguous defect crops, respectively. The CNN result therefore applies to selected unambiguous patches and sampled normal regions, not to arbitrary regions throughout a board.

## 3. Model architecture and training

| Setting | Custom CNN | YOLO11n | Faster R-CNN |
|---|---|---|---|
| Task | Patch classification | Object detection | Object detection |
| Input | 1×64×64 grayscale | 640×640 | 640×640 |
| Output | 7 classes | 6 defect categories + boxes | 6 foreground categories + background + boxes |
| Initialization | From scratch | COCO-pretrained | COCO-pretrained |
| Model parameters | 155,511 trainable | 2,591,010 total before fusion | 41,324,786 total |
| Training epochs | 10 | 30 | 10 |
| Batch size | 64 | 8 | 2 |
| Optimizer | AdamW | AdamW | SGD |
| Training compute | Local CPU | Tesla T4 | Tesla T4 |
| Checkpoint selection | Validation macro F1 | Native validation AP fitness | Validation COCO AP50–95 |
| Best epoch | 10 | Best validation checkpoint (epoch not verified) | 7 |

The CNN contains three convolution/batch-normalization/ReLU/max-pooling blocks (16, 32 and 64 channels), adaptive 4×4 pooling, a 128-unit fully connected classifier and dropout, followed by seven class logits. Its training normalization statistics are saved in the checkpoint. The detector training uses transfer learning without acquiring hardware.

YOLO uses flip augmentation and limited scale variation, with mosaic disabled to preserve small defect regions. Faster R-CNN uses flip augmentation, a ResNet-50/FPN feature extractor, a region proposal network, and a seven-class ROI head including background. Smaller anchor sizes (16, 32, 64, 128 and 256 pixels) were chosen to improve handling of small defects. Its initial learning rate was 0.0025, with first-epoch warm-up and learning-rate reduction during training. Both detector experiments use seed 42. Faster R-CNN selects the epoch 7 checkpoint, not the final epoch.

Measured training times were approximately 71 seconds for the CNN, 396 seconds for YOLO11n and 804.76 seconds for Faster R-CNN. They reflect different devices, model configurations and tasks and are not controlled training-speed comparisons.

## 4. Frozen test evaluation

### 4.1 Patch-classification performance

| Metric | Test result |
|---|---:|
| Correct predictions | 3,255 / 3,417 |
| Accuracy | 95.26% |
| Macro precision | 95.55% |
| Macro recall | 95.11% |
| Macro F1 | 95.20% |

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal | 92.58% | 94.80% | 93.68% | 500 |
| Open | 98.43% | 93.38% | 95.84% | 604 |
| Short | 98.58% | 83.78% | 90.58% | 413 |
| Mousebite | 90.53% | 98.73% | 94.45% | 552 |
| Spur | 92.28% | 98.00% | 95.05% | 451 |
| Spurious copper | 98.67% | 98.89% | 98.78% | 450 |
| Pin hole | 97.77% | 98.21% | 97.99% | 447 |

The CNN confusion matrix and error examples were generated from the fixed official test patches. Short has the lowest recall, indicating that some short-circuit defects are confused with other classes or normal regions. A future study could address this using more representative training data and a new held-out evaluation.

| PCB group subset | Patches | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Shared train/val groups | 1,066 | 94.84% | 94.93% |
| Unseen train/val groups | 2,351 | 95.45% | 95.33% |

### 4.2 Full-image detection protocol

Inference used frozen validation-selected checkpoints on the 500-image official test split. The evaluation was carried out using the same `pycocotools.COCOeval` bbox evaluator and all categories. Both detector wrappers use a low candidate-score floor of 0.001, final box NMS IoU threshold 0.7, and a maximum of 100 predictions per image. These settings preserve scored candidates for precision–recall calculations. The internal proposal-generation mechanisms are architecture-specific.

mAP@50 summarizes average precision at IoU 0.50; mAP@50–95 averages AP over IoU 0.50, 0.55, …, 0.95. AR100 is COCO average recall across IoU thresholds with its maxDets=100 convention. None is a simple fraction of correctly classified images.

| Model | Test mAP@50 | Test mAP@50–95 | Test mAP@75 (rounded) | AR100 |
|---|---:|---:|---:|---:|
| YOLO11n | 95.32% | 66.55% | 84.3% | 72.49% |
| Faster R-CNN | 95.64% | 74.51% | 88.1% | 81.84% |

| Model | PCB groups | Images | mAP@50 | mAP@50–95 | AR100 |
|---|---|---:|---:|---:|---:|
| YOLO11n | Shared | 168 | 95.26% | 65.83% | 71.07% |
| YOLO11n | Unseen | 332 | 95.52% | 67.13% | 73.21% |
| Faster R-CNN | Shared | 168 | 97.07% | 75.33% | 81.29% |
| Faster R-CNN | Unseen | 332 | 95.39% | 74.63% | 82.13% |

Faster R-CNN achieved 7.96 percentage points higher overall mAP@50–95 and 9.35 points higher AR100 than YOLO11n. On unseen groups, Faster R-CNN also achieved higher strict-localization AP (74.63% versus 67.13%), while YOLO's AP50 was marginally higher (95.52% versus 95.39%). These results are descriptive; no statistical confidence interval or multi-seed sensitivity analysis was calculated.

The difference in strict-localization mAP and recall, combined with the detector architecture and CPU benchmark, supports a performance/resource trade-off. Per-class AP files and qualitative comparisons are generated by both evaluation scripts.

## 5. Controlled local CPU benchmark

The same 30 deterministic full-image samples were selected from the official test set: 15 images from shared groups and 15 from unseen groups. Each detector processed every image twice after three excluded warm-up calls using validation images. Batch size was one, resolution 640×640 and requested PyTorch CPU thread count four. The model order alternated within paired measurements to reduce ordering bias. The timer wraps the complete detection function from a decoded in-memory image to final Python detections, including model-specific preprocessing and postprocessing; loading checkpoints, disk I/O, drawing and export are excluded.

| Metric | YOLO11n | Faster R-CNN |
|---|---:|---:|
| Timed calls | 60 | 60 |
| Mean latency | 76.79 ms | 1,370.90 ms |
| Median latency | 69.71 ms | 1,331.43 ms |
| P95 latency | 114.28 ms | 1,714.23 ms |
| Serial throughput estimate | 13.02 images/s | 0.73 images/s |
| Checkpoint size | 5.51 MB | 165.82 MB |

The mean latency ratio is approximately 17.85:1 in favor of YOLO11n. The checkpoint size ratio is approximately 30.1:1. Actual throughput depends on the machine and end-to-end application workload. This benchmark is not a GPU comparison; earlier interactive timings and GPU validation timers use different measurement boundaries and are not substituted for the controlled result.

## 6. Application and validation

The Streamlit interface runs locally on Windows with the three trained checkpoints. It supports:

1. Full-image defect detection on benchmark images or uploaded aligned PCB imagery.
2. Side-by-side YOLO11n and Faster R-CNN inspection with bounding boxes, class counts and score filtering.
3. Exploratory CNN classification of a detector's candidate crop, as well as classification of individually uploaded patches.
4. Annotated PNG and structured JSON export.
5. Official-test metrics and stored CPU benchmark visualization.

All three models were successfully exercised in the local app. On one benchmark sample, the two detectors displayed six boxes each at a score threshold of 0.25. A candidate region associated with spurious copper was classified by the CNN as Spurious copper; the displayed score rounded to 100%. This is a qualitative demonstration, not a separate accuracy measurement or proof that the candidate classification is always correct.

Seven offline utility tests were executed successfully in the development environment, covering image decoding, invalid inputs, bounding-box handling, filtering, contextual crops, overlays and report generation. The training and evaluation scripts also performed dataset integrity checks and smoke/inference tests. GPU training, checkpoint restoration and local inference were verified through their actual execution logs. The GUI comparison-cluster correction requires a final visual recheck.

## 7. Engineering conclusions and constraints

- **YOLO11n** is preferable when latency and model size constrain a CPU-oriented inspection prototype.
- **Faster R-CNN** provides better strict localization and average recall on the measured benchmark when higher latency is acceptable.
- **The custom CNN** is useful for compact-region classification and studying defect features, but it does not localize defects in a complete board on its own.
- The experiments used existing hardware and free Colab GPU access; no additional inspection hardware was purchased.

The application is a research prototype. The dataset's aligned and thresholded images differ from unconstrained images of assembled PCB hardware. Some synthetic defects and official split group overlap restrict external validity. Test results do not establish industrial safety, reliability, calibrated uncertainty, or performance on unseen manufacturing processes. A production system would require representative optical acquisition, new boards and defect distributions, independent prospective evaluation, controlled confidence thresholds, and measured false-negative rates under operational conditions.

## 8. References

- DeepPCB dataset and source descriptions: https://github.com/tangsanli5201/DeepPCB
- Ultralytics YOLO11 documentation: https://docs.ultralytics.com/models/yolo11/
- Torchvision Faster R-CNN / ResNet-50-FPN: https://docs.pytorch.org/vision/main/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn.html
- COCO evaluation implementation: https://github.com/cocodataset/cocoapi
- Streamlit documentation: https://docs.streamlit.io/
- [Third-party notices](THIRD_PARTY_NOTICES.md)
