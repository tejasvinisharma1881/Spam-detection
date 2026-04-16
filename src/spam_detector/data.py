from __future__ import annotations

import io
import json
import re
import zipfile
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer, tokenizer_from_json


DATASET_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"


@dataclass
class PreprocessingConfig:
    max_vocab: int = 10_000
    max_len: int = 100
    test_size: float = 0.2
    random_state: int = 42


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def download_dataset(url: str = DATASET_URL) -> pd.DataFrame:
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    with archive.open("SMSSpamCollection") as raw_file:
        df = pd.read_csv(raw_file, sep="\t", header=None, names=["label", "message"])
    return df


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    prepared = df.copy()
    prepared["label_enc"] = (prepared["label"] == "spam").astype(int)
    prepared["clean_msg"] = prepared["message"].astype(str).apply(clean_text)
    return prepared


def fit_tokenizer(texts: pd.Series, config: PreprocessingConfig) -> Tokenizer:
    tokenizer = Tokenizer(num_words=config.max_vocab, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)
    return tokenizer


def vectorize_texts(tokenizer: Tokenizer, texts: pd.Series, config: PreprocessingConfig) -> np.ndarray:
    sequences = tokenizer.texts_to_sequences(texts)
    return pad_sequences(sequences, maxlen=config.max_len, padding="post", truncating="post")


def split_features(
    features: np.ndarray,
    labels: np.ndarray,
    config: PreprocessingConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return train_test_split(
        features,
        labels,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=labels,
    )


def save_tokenizer(tokenizer: Tokenizer, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(tokenizer.to_json(), encoding="utf-8")


def load_tokenizer(input_path: Path) -> Tokenizer:
    return tokenizer_from_json(input_path.read_text(encoding="utf-8"))


def save_preprocessing_config(config: PreprocessingConfig, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")


def load_preprocessing_config(input_path: Path) -> PreprocessingConfig:
    raw = json.loads(input_path.read_text(encoding="utf-8"))
    return PreprocessingConfig(**raw)
