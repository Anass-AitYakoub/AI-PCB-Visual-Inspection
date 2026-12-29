# Local PCB Visual Inspection app

This package adds new files to the existing AI-PCB-Visual-Inspection project. It does not replace the models or dataset.

## Setup (Windows PowerShell, project root, active .venv)

```powershell
python -m pip install -r .\requirements_app.txt
python -m unittest discover -s .\tests -p "test_inspection_engine.py" -v
python -m streamlit run .\src\inspection_app.py --server.address 127.0.0.1
```

Open the local address printed in the terminal. Press Ctrl+C in the terminal to stop the app. Use the local project checkpoints only. The model loaders require the existing `src/cnn_model.py` and `src/train_fasterrcnn_colab.py`.

## Workspaces

- **Full-image detection**: select a held-out DeepPCB test image or upload similar PCB imagery, select YOLO11n / Faster R-CNN / both, and run inference. Filter the display by score, inspect boxes and class counts, compare a candidate crop with the CNN, export annotated PNG and JSON.
- **CNN patch classification**: select a test patch or upload a cropped region. Displays seven class scores and allows JSON export.
- **Model results**: reads the stored official-test JSONs, per-class COCO CSVs and CNN confusion matrix from the existing project. If artifacts are missing, the app shows a warning rather than inventing metrics.

The models are loaded lazily on the CPU from the existing project. The display filter is independent from the official-test evaluation protocol. Per-call latency is an interactive wall-clock measurement, not a standardized benchmark. Checkpoint file sizes, classification accuracy and detection mAP are reported separately.

## Limitations

Research demonstration only: trained on aligned grayscale DeepPCB imagery, including some artificially augmented defects. Test groups include both shared and unseen groups. No verified production inspection or uncalibrated probability guarantees. The absence of detections does not prove the board is defect-free. The CNN applied to a detector's candidate is an exploratory view, not a validated cascaded system.

The offline unit tests check image processing and reporting; the real checkpoint inference and app layout must be exercised in the user's existing Python environment.
