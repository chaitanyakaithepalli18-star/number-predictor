"""Interactive MNIST Digit Predictor web app built with Streamlit."""

import base64
import io
import json
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model-training"
MODEL_PATH = MODEL_DIR / "mlp_mnist_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
COMPONENT_DIR = BASE_DIR / "canvas_component"

digit_canvas = components.declare_component("digit_canvas", path=str(COMPONENT_DIR))


@st.cache_resource
def load_model():
    """Load the trained MLPClassifier pipeline once."""
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics() -> dict:
    """Load saved training metrics if available."""
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {}


def preprocess_canvas_image(data_url: str) -> np.ndarray:
    """Decode a base64 canvas PNG and normalize it into a 28x28 MNIST-style array."""
    _, encoded = data_url.split(",", 1)
    img_bytes = base64.b64decode(encoded)
    img = Image.open(io.BytesIO(img_bytes)).convert("L")
    arr = np.asarray(img, dtype=np.float32)

    if arr.max() < 10:
        return np.zeros((28, 28), dtype=np.float32)

    coords = np.argwhere(arr > 15)
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0) + 1
    cropped = arr[y_min:y_max, x_min:x_max]

    h, w = cropped.shape
    scale = 20.0 / max(h, w)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    resized = Image.fromarray(cropped.astype(np.uint8)).resize(
        (new_w, new_h), Image.Resampling.LANCZOS
    )
    resized_arr = np.asarray(resized, dtype=np.float32)

    canvas_28 = np.zeros((28, 28), dtype=np.float32)
    y_off = (28 - new_h) // 2
    x_off = (28 - new_w) // 2
    canvas_28[y_off : y_off + new_h, x_off : x_off + new_w] = resized_arr

    total = canvas_28.sum()
    if total > 0:
        ys, xs = np.indices((28, 28))
        cy = float((ys * canvas_28).sum() / total)
        cx = float((xs * canvas_28).sum() / total)
        shift_y = int(round(13.5 - cy))
        shift_x = int(round(13.5 - cx))
        shifted = np.zeros_like(canvas_28)
        for y in range(28):
            ny = y + shift_y
            if 0 <= ny < 28:
                for x in range(28):
                    nx = x + shift_x
                    if 0 <= nx < 28:
                        shifted[ny, nx] = canvas_28[y, x]
        canvas_28 = shifted

    return np.clip(canvas_28, 0, 255)


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
          .block-container {
            max-width: 960px;
            padding-top: 2rem;
            padding-bottom: 2.5rem;
          }
          .hero-wrap {
            text-align: center;
            margin-bottom: 1.4rem;
          }
          .hero-badge {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            color: #38bdf8;
            background: rgba(56, 189, 248, 0.12);
            border: 1px solid rgba(56, 189, 248, 0.3);
            margin-bottom: 0.6rem;
          }
          .hero-title {
            font-size: 2.15rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            margin: 0;
          }
          .hero-sub {
            color: #94a3b8;
            font-size: 0.96rem;
            margin-top: 0.35rem;
          }
          .pred-card {
            display: flex;
            align-items: center;
            justify-content: space-between;
            background: linear-gradient(135deg, rgba(30, 41, 59, 0.95), rgba(15, 23, 42, 0.95));
            border: 1px solid #334155;
            border-radius: 16px;
            padding: 18px 20px;
            margin-bottom: 16px;
          }
          .pred-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94a3b8;
            font-weight: 600;
          }
          .pred-value {
            font-size: 3.6rem;
            font-weight: 800;
            line-height: 1.05;
            background: linear-gradient(135deg, #38bdf8, #818cf8);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
          }
          .conf-pill {
            display: inline-block;
            margin-top: 6px;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            background: rgba(34, 197, 94, 0.15);
            color: #4ade80;
            border: 1px solid rgba(34, 197, 94, 0.35);
          }
          .prob-list {
            display: flex;
            flex-direction: column;
            gap: 8px;
          }
          .prob-row {
            display: grid;
            grid-template-columns: 20px 1fr 56px;
            align-items: center;
            gap: 10px;
            font-size: 0.88rem;
          }
          .prob-digit {
            text-align: center;
            font-weight: 700;
            color: #94a3b8;
          }
          .prob-row.top .prob-digit { color: #38bdf8; }
          .prob-track {
            height: 11px;
            background: #0f172a;
            border: 1px solid #334155;
            border-radius: 999px;
            overflow: hidden;
          }
          .prob-fill {
            height: 100%;
            border-radius: 999px;
            background: #475569;
          }
          .prob-row.top .prob-fill {
            background: linear-gradient(90deg, #38bdf8, #22c55e);
          }
          .prob-pct {
            text-align: right;
            font-variant-numeric: tabular-nums;
            color: #94a3b8;
          }
          .prob-row.top .prob-pct {
            color: #f8fafc;
            font-weight: 700;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_probability_bars(probs: np.ndarray, top_digit: int) -> None:
    rows_html = []
    for d, p in enumerate(probs):
        pct = float(p) * 100.0
        top_cls = " top" if d == top_digit else ""
        rows_html.append(
            f'<div class="prob-row{top_cls}">'
            f'<span class="prob-digit">{d}</span>'
            f'<div class="prob-track"><div class="prob-fill" style="width:{pct:.1f}%"></div></div>'
            f'<span class="prob-pct">{pct:.1f}%</span>'
            f"</div>"
        )
    st.markdown(f'<div class="prob-list">{"".join(rows_html)}</div>', unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="Handwritten Digit Predictor",
        page_icon="✍️",
        layout="wide",
    )
    inject_custom_css()

    model = load_model()
    metrics = load_metrics()
    test_acc = metrics.get("test_accuracy", 0.9797)

    st.markdown(
        f"""
        <div class="hero-wrap">
          <div class="hero-badge">MLPClassifier (256, 128) • {test_acc:.2%} Test Accuracy</div>
          <h1 class="hero-title">Handwritten Digit Predictor</h1>
          <p class="hero-sub">Draw any digit (0–9) on the canvas for real-time MNIST normalization and neural-network inference.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "pred_history" not in st.session_state:
        st.session_state.pred_history = []
    if "last_canvas" not in st.session_state:
        st.session_state.last_canvas = None

    tab_predict, tab_insights = st.tabs(["✍️ Draw & Predict", "📊 Model Insights"])

    with tab_predict:
        col_left, col_right = st.columns([1, 1.15], gap="large")

        with col_left:
            st.markdown("#### Drawing Pad")
            brush_size = st.slider("Brush Thickness (px)", min_value=10, max_value=30, value=18)
            canvas_data_url = digit_canvas(brush_size=brush_size, key="mnist_canvas")

        with col_right:
            st.markdown("#### Prediction & Confidence")

            if not canvas_data_url or "," not in canvas_data_url:
                st.info("Draw a digit on the pad to see live predictions and class probabilities.")
            else:
                processed = preprocess_canvas_image(canvas_data_url)
                if processed.max() == 0:
                    st.info("Canvas is empty. Draw a digit (0–9) to predict.")
                else:
                    probs = model.predict_proba(processed.reshape(1, 784))[0]
                    pred = int(np.argmax(probs))
                    confidence = float(probs[pred])

                    if canvas_data_url != st.session_state.last_canvas:
                        st.session_state.last_canvas = canvas_data_url
                        st.session_state.pred_history.insert(
                            0,
                            {
                                "digit": pred,
                                "conf": confidence,
                                "img": processed.astype(np.uint8),
                            },
                        )
                        st.session_state.pred_history = st.session_state.pred_history[:6]

                    c_card, c_prev = st.columns([1.6, 1])
                    with c_card:
                        st.markdown(
                            f"""
                            <div class="pred-card">
                              <div>
                                <div class="pred-label">Predicted Digit</div>
                                <div class="pred-value">{pred}</div>
                                <div class="conf-pill">{confidence:.1%} confidence</div>
                              </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    with c_prev:
                        preview_img = Image.fromarray(processed.astype(np.uint8)).resize(
                            (124, 124), Image.Resampling.NEAREST
                        )
                        st.image(preview_img, caption="28×28 Normalized Input", width=124)

                    render_probability_bars(probs, pred)

        if st.session_state.pred_history:
            st.divider()
            st.markdown("#### Recent Predictions")
            hist_cols = st.columns(6)
            for idx, item in enumerate(st.session_state.pred_history):
                with hist_cols[idx]:
                    thumb = Image.fromarray(item["img"]).resize((72, 72), Image.Resampling.NEAREST)
                    st.image(thumb, width=72)
                    st.caption(f"**{item['digit']}** ({item['conf']:.0%})")

    with tab_insights:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test Accuracy", f"{metrics.get('test_accuracy', 0.9797):.2%}")
        m2.metric("Train Accuracy", f"{metrics.get('train_accuracy', 0.9955):.2%}")
        m3.metric("Epochs", str(metrics.get("epochs_completed", 17)))
        m4.metric("Train Time", f"{metrics.get('training_time_seconds', 41.52)}s")

        st.divider()
        cm_path = MODEL_DIR / "confusion_matrix.png"
        tc_path = MODEL_DIR / "training_curves.png"
        sp_path = MODEL_DIR / "sample_predictions.png"

        if tc_path.exists():
            st.image(str(tc_path), caption="Training Loss & Validation Accuracy", use_container_width=True)
        if cm_path.exists():
            st.image(str(cm_path), caption="Test Set Confusion Matrix", use_container_width=True)
        if sp_path.exists():
            st.image(str(sp_path), caption="Sample Test Predictions", use_container_width=True)


if __name__ == "__main__":
    main()
