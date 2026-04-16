from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from tensorflow import keras

from .data import (
    PreprocessingConfig,
    download_dataset,
    fit_tokenizer,
    prepare_dataframe,
    save_preprocessing_config,
    save_tokenizer,
    split_features,
    vectorize_texts,
)
from .model import build_model


ROOT_DIR = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "spam_lstm.keras"
TOKENIZER_PATH = ARTIFACTS_DIR / "tokenizer.json"
CONFIG_PATH = ARTIFACTS_DIR / "preprocessing.json"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
TRAINING_CURVES_PATH = ARTIFACTS_DIR / "training_curves.png"
CONFUSION_MATRIX_PATH = ARTIFACTS_DIR / "confusion_matrix.png"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def plot_training_curves(history: keras.callbacks.History, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric, title in zip(
        axes,
        [("accuracy", "val_accuracy"), ("loss", "val_loss")],
        ["Accuracy", "Loss"],
    ):
        ax.plot(history.history[metric[0]], label="Train", linewidth=2)
        ax.plot(history.history[metric[1]], label="Validation", linewidth=2, linestyle="--")
        ax.set_title(f"RNN LSTM - {title}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.grid(True, alpha=0.3)
        ax.legend()
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, output_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Ham", "Spam"])
    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(ax=ax, cmap="Reds", colorbar=False)
    ax.set_title("RNN - Confusion Matrix")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    set_seed()
    config = PreprocessingConfig()

    print("Downloading dataset...")
    df = prepare_dataframe(download_dataset())
    print(f"Dataset shape: {df.shape}")
    print(df["label"].value_counts())

    tokenizer = fit_tokenizer(df["clean_msg"], config)
    X = vectorize_texts(tokenizer, df["clean_msg"], config)
    y = df["label_enc"].to_numpy()

    X_train, X_test, y_train, y_test = split_features(X, y, config)
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    model = build_model(config.max_vocab, config.max_len)
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
    )

    history = model.fit(
        X_train,
        y_train,
        epochs=8,
        batch_size=64,
        validation_split=0.1,
        callbacks=[early_stop],
        verbose=1,
    )

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    y_prob = model.predict(X_test, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    report = classification_report(y_test, y_pred, target_names=["Ham", "Spam"], output_dict=True)
    summary = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "classification_report": report,
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    save_tokenizer(tokenizer, TOKENIZER_PATH)
    save_preprocessing_config(config, CONFIG_PATH)
    METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_training_curves(history, TRAINING_CURVES_PATH)
    plot_confusion(y_test, y_pred, CONFUSION_MATRIX_PATH)

    print(f"Test loss     : {test_loss:.4f}")
    print(f"Test accuracy : {test_acc * 100:.2f}%")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=["Ham", "Spam"]))
    print(f"\nSaved model artifacts to: {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
