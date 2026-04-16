from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from src.spam_detector.data import clean_text, vectorize_texts
from src.spam_detector.predict import load_artifacts


ROOT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
TRAINING_CURVES_PATH = ARTIFACTS_DIR / "training_curves.png"
CONFUSION_MATRIX_PATH = ARTIFACTS_DIR / "confusion_matrix.png"


@st.cache_resource
def get_prediction_objects():
    return load_artifacts()


def render_metrics() -> None:
    st.header("Model Performance")

    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        st.metric("Test Accuracy", f"{metrics['test_accuracy'] * 100:.2f}%")
        st.metric("Test Loss", f"{metrics['test_loss']:.4f}")
    else:
        st.info("No saved metrics found yet. Train the model first.")

    if TRAINING_CURVES_PATH.exists():
        st.subheader("Training Curves")
        st.image(str(TRAINING_CURVES_PATH))

    if CONFUSION_MATRIX_PATH.exists():
        st.subheader("Confusion Matrix")
        st.image(str(CONFUSION_MATRIX_PATH))


def main() -> None:
    st.set_page_config(page_title="SMS Spam Detection", layout="centered")

    st.title("SMS Spam Detection")
    st.write("Classify a text message as spam or ham using the trained Bidirectional LSTM model.")

    sample_text = "Congratulations! You have won a free iPhone. Click here to claim now!"
    message = st.text_area("Enter an SMS message", value=sample_text, height=140)

    try:
        model, tokenizer, config = get_prediction_objects()
    except FileNotFoundError as exc:
        st.warning(str(exc))
        st.code("python -m src.spam_detector.train")
        return

    if st.button("Predict Message", type="primary"):
        cleaned = message.strip()
        if not cleaned:
            st.error("Please enter a message before predicting.")
        else:
            padded = vectorize_texts(tokenizer, [clean_text(cleaned)], config)
            prob = float(model.predict(padded, verbose=0)[0][0])
            label = "SPAM" if prob >= 0.5 else "HAM"
            confidence = prob if label == "SPAM" else 1 - prob

            st.subheader(f"Prediction: {label}")
            st.progress(min(max(confidence, 0.0), 1.0))
            st.write(f"Confidence: {confidence:.4f}")
            st.write(f"Spam probability: {prob:.4f}")

    render_metrics()


if __name__ == "__main__":
    main()
