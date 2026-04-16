from __future__ import annotations

import argparse
from pathlib import Path

from tensorflow import keras

from .data import clean_text, load_preprocessing_config, load_tokenizer, vectorize_texts


ROOT_DIR = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "spam_lstm.keras"
TOKENIZER_PATH = ARTIFACTS_DIR / "tokenizer.json"
CONFIG_PATH = ARTIFACTS_DIR / "preprocessing.json"


def load_artifacts() -> tuple[keras.Model, object, object]:
    required_paths = [MODEL_PATH, TOKENIZER_PATH, CONFIG_PATH]
    missing = [str(path.name) for path in required_paths if not path.exists()]
    if missing:
        missing_list = ", ".join(missing)
        raise FileNotFoundError(
            f"Missing trained artifacts: {missing_list}. Run `python -m src.spam_detector.train` first."
        )

    model = keras.models.load_model(MODEL_PATH)
    tokenizer = load_tokenizer(TOKENIZER_PATH)
    config = load_preprocessing_config(CONFIG_PATH)
    return model, tokenizer, config


def predict_message(message: str) -> tuple[str, float]:
    model, tokenizer, config = load_artifacts()

    cleaned = clean_text(message)
    padded = vectorize_texts(tokenizer, [cleaned], config)
    prob = float(model.predict(padded, verbose=0)[0][0])
    label = "SPAM" if prob >= 0.5 else "HAM"
    confidence = prob if label == "SPAM" else 1 - prob
    return label, confidence


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict whether an SMS is spam or ham.")
    parser.add_argument("message", help="SMS message text")
    args = parser.parse_args()

    label, confidence = predict_message(args.message)
    print(f"Message    : {args.message}")
    print(f"Prediction : {label}")
    print(f"Confidence : {confidence:.4f}")


if __name__ == "__main__":
    main()
