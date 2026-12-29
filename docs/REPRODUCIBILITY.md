# Reproduction guide

This project uses local Windows PowerShell for data preparation, CNN training and the application, and Colab GPU training for the larger detectors. Free GPU availability is not guaranteed. All commands below assume the project root.

## 1. Python environment

Use Python 3.12. Example fresh environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy pandas scipy matplotlib scikit-learn Pillow opencv-python tqdm PyYAML
python -m pip install -r requirements_app.txt
```

The verified local environment was Python 3.12.10, CPU PyTorch 2.16.0 and Torchvision 0.29.2. The detector Colab runtime reported PyTorch 2.14.1+cu130, Torchvision 0.29.1+cu130, Ultralytics 8.4.263 and Tesla T4. Use the compatible package versions available for the platform. Record your actual installed versions with `python -m pip freeze`.

## 2. Dataset and CNN

```powershell
git clone --depth 1 https://github.com/tangsanli5201/DeepPCB.git data/raw/DeepPCB
python .\src\inspect_dataset.py
python .\src\prepare_cnn_dataset.py
python .\src\train_cnn.py --smoke-test
python .\src\train_cnn.py --epochs 10 --batch-size 64 --threads 4
python .\src\evaluate_cnn.py
python .\src\prepare_detection_dataset.py
```

Expected official counts: 1,000 train/validation and 500 test images. The group-held-out validation contains 200 images from group00041; training contains 800 images. Do not tune on the official test results. The converter refuses a nonempty output directory; choose a separate destination for new experiments instead of overwriting existing results.

## 3. YOLO11n training and evaluation

Create archives with the Windows tar utility:

```powershell
tar.exe -a -cf .\data\processed\detection_trainval.zip -C .\data\processed\detection images/train images/val labels/train labels/val
tar.exe -a -cf .\data\processed\detection_test.zip -C .\data\processed\detection images/test labels/test annotations/test.json split_manifest.csv
```

Open `notebooks/train_yolo11n_colab.ipynb` in Colab, select a GPU runtime, and execute the cells in order. Upload only the train/validation archive for training. Download the training results ZIP; extract into `results/yolo/yolo11n_baseline` and copy the selected weight to `models/yolo11n_baseline_best.pt`.

For final evaluation, in the GPU runtime install `pycocotools` and upload `src/evaluate_yolo_colab.py`, the test archive and the frozen YOLO checkpoint. Run:

```python
!pip install -q pycocotools
!python /content/evaluate_yolo_colab.py
```

If the upload is suffixed by Colab, use the actual uploaded filename. The test results archive should be downloaded and extracted into `results/yolo/yolo11n_baseline/test`.

## 4. Faster R-CNN

```powershell
tar.exe -a -cf .\data\processed\detection_frcnn_trainval.zip -C .\data\processed\detection images/train images/val annotations/train.json annotations/val.json
```

Upload `src/train_fasterrcnn_colab.py` and the train/validation archive to a Colab GPU session, and ensure `pycocotools` is installed.

```python
!pip install -q pycocotools
!python /content/train_fasterrcnn_colab.py --smoke-test
!python /content/train_fasterrcnn_colab.py --epochs 10 --batch-size 2
```

Download the training archive and extract it into `results/fasterrcnn/fasterrcnn_baseline`. Copy the selected checkpoint to `models/fasterrcnn_baseline_best.pt`. Faster R-CNN's large ZIP may require downloading through the Colab file panel or splitting the archive into smaller sequential parts and validating the reconstructed ZIP.

For evaluation, upload `src/evaluate_fasterrcnn_colab.py`, `src/evaluate_yolo_colab.py` (shared COCO evaluator), `src/train_fasterrcnn_colab.py`, and the official test archive if not already present. Use the same Colab session containing the selected checkpoint or specify its uploaded location:

```python
!python /content/evaluate_fasterrcnn_colab.py
```

The evaluation script deliberately verifies epoch 7, the selected run's checkpoint. A separately reproduced training run may select a different epoch; adapt that explicit checkpoint identity guard only after validation, not using test metrics. The test archive should be downloaded and extracted into `results/fasterrcnn/fasterrcnn_baseline/test`.

## 5. Local checks and benchmark

```powershell
python -m unittest discover -s tests -p test_inspection_engine.py -v
python .\src\benchmark_detectors.py
python -m streamlit run .\src\inspection_app.py --server.address 127.0.0.1
```

The benchmark reads the same test manifest, chooses a balanced 30-image sample using seed 42, measures both detectors twice per image after three warm-up calls each, and writes `results/benchmark/cpu_single_image/benchmark_summary.json` and `timings.csv`. Use `--output-dir` for a separate repeat. Results depend on CPU, package versions and background workloads.

## 6. Repository preparation

Keep raw/processed data, full results directories and checkpoints out of the source repository by default. The documentation contains a compact recorded results table without shipping binaries. The source files and notebook enable the experiment to be reproduced subject to model/data availability and third-party terms. The original project source is licensed under [AGPL-3.0](../LICENSE). Review [third-party notices](THIRD_PARTY_NOTICES.md) and determine permitted model-weight distribution before releasing checkpoints or hosting a derivative. If a project-specific `.gitignore` already exists, merge the supplied template rather than overwriting it blindly.
