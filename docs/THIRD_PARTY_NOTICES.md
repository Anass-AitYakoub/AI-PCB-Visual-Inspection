# Third-party notices and distribution review

This document records upstream provenance; it does not itself grant a license or establish legal compliance.

- **DeepPCB:** https://github.com/tangsanli5201/DeepPCB — the upstream repository displays an MIT license. Verify the scope of the repository license for dataset images/annotations and preserve applicable notices when redistributing. The project documentation links to the source rather than bundling the dataset.
- **Ultralytics YOLO11n:** https://docs.ultralytics.com/models/yolo11/ — Ultralytics' [license guidance](https://www.ultralytics.com/license) describes AGPL-3.0 and Enterprise licensing. Its [training documentation](https://docs.ultralytics.com/modes/train/) identifies resulting YOLO weights as AGPL-3.0 by default. Check the applicable terms, including source/weight availability obligations, before public release, integration or commercial use; excluding weights from Git is not itself sufficient for compliance.
- **Torchvision Faster R-CNN:** https://docs.pytorch.org/vision/main/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn.html — the COCO V1 checkpoint is provided by Torchvision. Torchvision's [pretrained-weight notice](https://github.com/pytorch/vision/blob/main/README.md) warns that pretrained models may have additional terms based on the datasets. Verify those terms before redistribution.
- **PyTorch, Torchvision, NumPy, pandas, scikit-learn, Pillow, Streamlit, COCO API:** use and preserve applicable upstream licenses.
- **GitHub storage limits:** [GitHub documentation](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github) indicates normal Git pushes are blocked for files over 100 MiB. The Faster R-CNN checkpoint is about 165.82 MB. Even permitted model distribution would require an appropriate method instead of ordinary Git tracking.

No source license has been selected for this project by the documentation package. Confirm the author's licensing choice and applicable upstream obligations before publication. This package deliberately does not include model weights, DeepPCB images, or copied upstream license files.
