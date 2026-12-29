"""PCB Visual Inspection — interactive local portfolio demonstration."""
from __future__ import annotations

import io
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from inspection_engine import (
    ROOT, CNN_NAMES, DEFECT_NAMES, MODEL_FILES, classify_patch, clipped_detection,
    context_crop, counts_by_class, decode_image, detect, detection_report,
    draw_detections, filter_detections, image_identity, load_model, patch_pixels,
    png_bytes, read_json, test_manifest,
)

st.set_page_config(page_title="PCB Visual Inspection", page_icon="🛠", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
:root { --pcb-teal: #0b837b; }
.block-container {max-width: 1450px; padding-top: 2.4rem; padding-bottom: 3rem;}
[data-testid="stMetric"] {border: 1px solid rgba(130,145,158,.35); border-radius: 12px; padding: 16px 18px;}
[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(130,145,158,.24);}
h1, h2, h3 {letter-spacing: -.025em;}
.stButton button[kind="primary"] {border-radius: 8px; font-weight: 650;}
</style>
""", unsafe_allow_html=True)



def grouped_comparison(data, x_col, category_order, y_title):
    """Two side-by-side bars per category; percentages never sum across models."""
    colors = ["#38bdf8", "#34d399"]
    order = ["YOLO11n", "Faster R-CNN"]
    chart = alt.Chart(data).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X(f"{x_col}:N", title=None, sort=category_order, axis=alt.Axis(labelAngle=0, labelLimit=130)),
        xOffset=alt.XOffset("Model:N", sort=order),
        y=alt.Y("Score:Q", title=y_title, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), stack=None),
        color=alt.Color("Model:N", title=None, scale=alt.Scale(domain=order, range=colors)),
        tooltip=[alt.Tooltip(f"{x_col}:N"), alt.Tooltip("Model:N"), alt.Tooltip("Score:Q", format=".2%")],
    ).properties(height=290)
    st.altair_chart(chart, use_container_width=True)


def model_for(name):
    # Cache individual model objects in this local session; do not load all at startup.
    cache = st.session_state.setdefault("pcb_models", {})
    if name not in cache:
        with st.spinner(f"Loading {name} checkpoint…"):
            cache[name] = load_model(name)
    return cache[name]


@st.cache_data
def benchmark_manifest():
    return test_manifest()


@st.cache_data
def patch_data():
    with np.load(ROOT / "data/processed/cnn/test.npz", allow_pickle=False) as data:
        return data["images"].copy(), data["labels"].copy()


def show_patch(image, key, actual=None):
    st.image(Image.fromarray(patch_pixels(image)).resize((256,256), Image.Resampling.NEAREST),
             caption="64×64 grayscale model input (enlarged)", width=256)
    if st.button("Classify patch", key=f"classify_{key}", type="primary"):
        try:
            probabilities, ms = classify_patch(model_for("Custom CNN"), image)
            st.session_state["pcb_patch_result"] = (key, image_identity(image), probabilities, ms)
        except Exception as e:
            st.error(f"Classification failed: {e}")
    result = st.session_state.get("pcb_patch_result")
    if result and result[:2] == (key, image_identity(image)):
        _, _, probabilities, ms = result
        label = max(probabilities, key=probabilities.get)
        a,b,c = st.columns(3)
        a.metric("Predicted class", label)
        b.metric("Model score", f"{probabilities[label]:.1%}")
        c.metric("Forward time", f"{ms:.1f} ms")
        st.bar_chart(pd.DataFrame({"Class": list(probabilities), "Score": list(probabilities.values())}).set_index("Class"))
        if actual is not None:
            st.caption(f"Benchmark ground truth: {actual}")
        st.download_button("Export patch result (JSON)", json.dumps({"predicted_class": label,
            "scores": probabilities,"forward_time_ms": ms,"ground_truth": actual}, indent=2),
            file_name="pcb_patch_result.json", mime="application/json", key=f"dl_patch_{key}")
        st.caption("Scores are not calibrated probabilities. Patch classification is not full-image localization.")


with st.sidebar:
    st.markdown("### PCB inspection")
    page = st.radio("Workspace", ["Full-image detection", "CNN patch classification", "Model results"], label_visibility="collapsed")
    st.divider()
    st.markdown("**Local trained models**")
    for name, file in MODEL_FILES.items():
        st.write(("✅ " if (ROOT / "models" / file).is_file() else "⚠️ ") + name)
    st.caption("CPU inference on this computer. No paid API or external image upload.")
    st.divider()
    st.caption("DeepPCB benchmark · Electrical engineering portfolio · Anass Ait Yakoub")

st.title("PCB Visual Inspection")
st.caption("Deep-learning defect detection and classification")

if page == "Full-image detection":
    st.subheader("Inspect a PCB image")
    left, right = st.columns([2, 1], gap="large")
    with left:
        source = st.radio("Image source", ["DeepPCB test sample", "Upload image"], horizontal=True)
        actual = []
        image = None
        name = None
        try:
            if source == "DeepPCB test sample":
                manifest = benchmark_manifest()
                images = sorted(manifest["images"], key=lambda x: x["file_name"])
                selected = st.selectbox("Official benchmark image", images, format_func=lambda im: Path(im["file_name"]).name)
                name = Path(selected["file_name"]).name
                image = decode_image((ROOT / "data/processed/detection" / selected["file_name"]).read_bytes())
                for ann in manifest["annotations"]:
                    if ann["image_id"] == selected["id"]:
                        x,y,w,h = ann["bbox"]
                        d = clipped_detection(DEFECT_NAMES[ann["category_id"]-1], 1, (x,y,x+w,y+h), image.size)
                        if d:
                            actual.append(d)
            else:
                uploaded = st.file_uploader("Select a PCB image", type=["jpg","jpeg","png","bmp","tif","tiff"])
                if uploaded is not None:
                    name = Path(uploaded.name).name
                    image = decode_image(uploaded.getvalue())
                st.caption("Use aligned, grayscale PCB imagery similar to DeepPCB. Ordinary phone photos or assembled boards are outside the validated training domain.")
        except Exception as e:
            st.error(f"Image could not be loaded: {e}")
        if image is not None:
            st.image(image, caption=f"Input · {image.width} × {image.height} px", use_container_width=True)
            if image.size != (640,640):
                st.warning("Training images were 640×640. Performance on other sizes or visual domains is unverified.")
    with right:
        choice = st.radio("Detection model", ["YOLO11n", "Faster R-CNN", "Compare both"])
        threshold = st.slider("Display confidence threshold", 0.05, 0.95, 0.25, 0.05)
        st.caption("The slider filters displayed predictions only. It does not change the saved benchmark metrics.")
        compare = ["YOLO11n", "Faster R-CNN"] if choice == "Compare both" else [choice]
        if image is not None:
            current_key = (image_identity(image), name, tuple(compare))
        else:
            current_key = None
        if st.button("Run inspection", type="primary", disabled=image is None, use_container_width=True):
            results = {}
            for model_name in compare:
                try:
                    obj = model_for(model_name)
                    with st.spinner(f"Running {model_name} on CPU…"):
                        results[model_name] = detect(model_name, obj, image)
                except Exception as e:
                    st.error(f"{model_name}: {e}")
            st.session_state["pcb_inspection"] = (current_key, results)
        st.info("Research demonstration. A clear result does not certify a PCB as defect-free.")
    cached = st.session_state.get("pcb_inspection")
    if image is not None and source == "DeepPCB test sample" and st.checkbox("Show benchmark ground truth", value=False):
        st.image(draw_detections(image, actual, ground_truth=True), caption="Ground-truth boxes · not model predictions", width=520)
    if image is not None and cached and cached[0] == current_key:
        _, results = cached
        st.divider()
        st.subheader("Inspection results")
        if not results:
            st.warning("No model finished successfully. Check the error above.")
        columns = st.columns(len(results)) if results else []
        visible_by_model = {}
        for col, (model_name, (predictions, elapsed)) in zip(columns, results.items()):
            visible = filter_detections(predictions, threshold)
            visible_by_model[model_name] = visible
            annotated = draw_detections(image, visible)
            with col:
                st.markdown(f"#### {model_name}")
                a,b = st.columns(2)
                a.metric("Displayed boxes", len(visible))
                b.metric("Inference call", f"{elapsed:.0f} ms")
                st.image(annotated, caption=f"Predictions · score ≥ {threshold:.2f}", use_container_width=True)
                if not visible:
                    st.warning("No boxes above this threshold. This does not establish that the board has no defects.")
                st.dataframe(pd.DataFrame({"Defect": DEFECT_NAMES,
                            "Count": list(counts_by_class(visible).values())}), hide_index=True, use_container_width=True)
                if visible:
                    st.dataframe(pd.DataFrame([{"Defect": d.class_name, "Score": round(d.score, 3),
                       "x1": round(d.xyxy[0],1), "y1": round(d.xyxy[1],1), "x2": round(d.xyxy[2],1), "y2": round(d.xyxy[3],1)}
                       for d in visible]), hide_index=True, use_container_width=True)
                stem = model_name.lower().replace(" ","_").replace("-","")
                st.download_button("Annotated PNG", png_bytes(annotated), f"{stem}_inspection.png",
                                   "image/png", key=f"png_{stem}")
                report = detection_report(model_name,name,image.size,threshold,elapsed,visible)
                st.download_button("Detection report (JSON)",json.dumps(report,indent=2),
                                   f"{stem}_inspection.json","application/json",key=f"json_{stem}")
        options = [(model_name, i, d) for model_name, detections in visible_by_model.items() for i,d in enumerate(detections)]
        if options:
            st.divider()
            st.subheader("Inspect a candidate with the CNN")
            st.caption("Classifies a contextual crop from a detector prediction. This is an additional view, not an independently validated cascaded detector.")
            selected = st.selectbox("Candidate region", range(len(options)),
                format_func=lambda i: f"{options[i][0]} · #{options[i][1]+1} · {options[i][2].class_name} · {options[i][2].score:.1%}")
            model_name, index, d = options[selected]
            crop = context_crop(image,d.xyxy)
            show_patch(crop, f"candidate_{model_name}_{index}")
    elif cached is not None and image is not None:
        st.caption("Image or model changed; run inspection to show current predictions.")

elif page == "CNN patch classification":
    st.subheader("Classify a local PCB patch")
    source = st.radio("Patch source", ["DeepPCB test patch", "Upload cropped patch"], horizontal=True)
    image = None
    actual = None
    try:
        if source == "DeepPCB test patch":
            images, labels = patch_data()
            label = st.selectbox("Ground-truth class", CNN_NAMES)
            indices = np.flatnonzero(labels == CNN_NAMES.index(label))
            sample_index = st.selectbox("Patch", indices.tolist(), format_func=lambda i: f"Test patch #{i}")
            image = Image.fromarray(images[sample_index]).convert("RGB")
            actual = CNN_NAMES[int(labels[sample_index])]
        else:
            uploaded = st.file_uploader("Select an already cropped defect/normal PCB region",
                                      type=["jpeg","jpg","png","bmp","tif","tiff"], key="patch_upload")
            if uploaded is not None:
                image = decode_image(uploaded.getvalue())
            st.caption("Select a small region, not a complete PCB. The CNN resizes it to 64×64.")
    except Exception as e:
        st.error(f"Patch could not be loaded: {e}")
    if image is not None:
        show_patch(image,"standalone",actual)

else:
    st.subheader("Frozen official-test results")
    st.caption("Metrics read from local evaluation artifacts. Detection and patch classification are different tasks.")
    detection_rows = []
    class_rows = []
    for model_name, directory in [("YOLO11n","results/yolo/yolo11n_baseline/test"),
                                  ("Faster R-CNN","results/fasterrcnn/fasterrcnn_baseline/test")]:
        path = ROOT / directory / "test_summary.json"
        try:
            data = read_json(path)
            for subset, values in data["metrics"].items():
                detection_rows.append({"Model":model_name, "Subset":subset, "Images":values["images"],
                    "mAP50":values["mAP50"], "mAP50–95":values["mAP50_95"], "AR100":values["AR100"],
                    "Checkpoint MB":(ROOT/"models"/MODEL_FILES[model_name]).stat().st_size/1e6})
            p = ROOT / directory / "per_class_metrics.csv"
            if p.is_file():
                df = pd.read_csv(p)
                df = df[df["subset"] == "all"].copy()
                df["Model"] = model_name
                class_rows.append(df)
        except (OSError, KeyError, ValueError) as e:
            st.warning(f"{model_name}: missing/incomplete results or checkpoint. {e}")
    if detection_rows:
        df = pd.DataFrame(detection_rows)
        overall = df[df["Subset"] == "all"].set_index("Model")
        st.markdown("#### Full-image detection · COCO bbox")
        overall_long = overall[["mAP50","mAP50–95","AR100"]].reset_index().melt(
            id_vars="Model", var_name="Metric", value_name="Score")
        grouped_comparison(overall_long, "Metric", ["mAP50","mAP50–95","AR100"], "COCO score")
        # Format percentages explicitly; display subset image counts separately.
        display = df.copy()
        for name in ["mAP50","mAP50–95","AR100"]:
            display[name] = display[name].map(lambda x:f"{x:.2%}")
        display["Checkpoint MB"] = display["Checkpoint MB"].map(lambda x:f"{x:.2f}")
        st.dataframe(display,hide_index=True,use_container_width=True)
        if class_rows:
            per_class = pd.concat(class_rows)
            st.markdown("#### Localization precision by defect")
            grouped_comparison(per_class.rename(columns={"category":"Defect","AP50_95":"Score"}),
                               "Defect", DEFECT_NAMES, "AP50–95")
    st.divider()
    st.markdown("#### Custom CNN · 64×64 patch classification")
    try:
        cnn = read_json(ROOT / "results/cnn/cnn_baseline/test/test_summary.json")
        overall = cnn["overall"]
        a,b,c = st.columns(3)
        a.metric("Test accuracy",f"{overall['accuracy']:.2%}")
        b.metric("Macro F1",f"{overall['macro_f1']:.2%}")
        c.metric("Test patches",f"{overall['samples']:,}")
        matrix = ROOT / "results/cnn/cnn_baseline/test/confusion_matrix.png"
        if matrix.is_file():
            st.image(str(matrix),caption="CNN official-test confusion matrix",use_container_width=True)
    except (OSError, KeyError, ValueError) as e:
        st.warning(f"Missing/incomplete CNN evaluation artifacts: {e}")
    st.divider()
    st.markdown("#### Standardized local CPU benchmark")
    benchmark_path = ROOT / "results/benchmark/cpu_single_image/benchmark_summary.json"
    if benchmark_path.is_file():
        try:
            benchmark = read_json(benchmark_path)
            rows = [{"Model": model, "Calls": values["calls"], "Mean (ms)": round(values["mean_ms"], 2),
                     "Median (ms)": round(values["median_ms"], 2), "P95 (ms)": round(values["p95_ms"], 2),
                     "Images/s": round(values["images_per_second"], 2)}
                    for model, values in benchmark["models"].items()]
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            st.caption(f"CPU · batch 1 · {benchmark['sample_count']} paired images · {benchmark['repeats']} repetition(s) · warm-up excluded")
        except (OSError, KeyError, ValueError) as e:
            st.warning(f"Benchmark results could not be read: {e}")
    else:
        st.caption("Run src/benchmark_detectors.py to measure local single-image CPU latency.")

    st.info("Benchmark limitations: some official test groups overlap train/validation groups, some defects were artificially augmented, and no industrial deployment has been validated.")
