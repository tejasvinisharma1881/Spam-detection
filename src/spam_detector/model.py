from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers


def build_model(max_vocab: int, max_len: int, embed_dim: int = 64, lstm_units: int = 64) -> keras.Model:
    model = keras.Sequential(
        [
            layers.Input(shape=(max_len,), name="sms_input"),
            layers.Embedding(max_vocab, embed_dim, name="embedding"),
            layers.Bidirectional(
                layers.LSTM(lstm_units, dropout=0.2, recurrent_dropout=0.2),
                name="bilstm",
            ),
            layers.Dense(32, activation="relu", name="dense1"),
            layers.Dropout(0.4, name="dropout"),
            layers.Dense(1, activation="sigmoid", name="output"),
        ],
        name="RNN_SpamDetector",
    )
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model
