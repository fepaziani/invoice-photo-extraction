"""A small CNN that tells a nota fiscal from a card sales slip, from the photo.

    python -m model.classifier train      # trains on data/train, writes model/classifier.keras
    python -m model.classifier evaluate   # accuracy on data/test, by difficulty level
"""
from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import argparse
import csv
import json
from pathlib import Path

import keras
import numpy as np
from PIL import Image

from docgen.render import KINDS

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "model" / "classifier.keras"
SIZE = 128


def load_image(path: Path | str) -> np.ndarray:
    img = Image.open(path).convert("L").resize((SIZE, SIZE), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32)[..., None] / 255.0


def load_split(name: str) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    folder = ROOT / "data" / name
    rows = list(csv.DictReader(open(folder / "labels.csv", encoding="utf-8")))
    x = np.stack([load_image(folder / r["file"]) for r in rows])
    y = np.array([KINDS.index(r["kind"]) for r in rows])
    return x, y, rows


def build() -> keras.Model:
    model = keras.Sequential([
        keras.Input((SIZE, SIZE, 1)),
        keras.layers.RandomContrast(0.2),
        keras.layers.Conv2D(16, 3, activation="relu", padding="same"), keras.layers.MaxPooling2D(),
        keras.layers.Conv2D(32, 3, activation="relu", padding="same"), keras.layers.MaxPooling2D(),
        keras.layers.Conv2D(64, 3, activation="relu", padding="same"), keras.layers.MaxPooling2D(),
        keras.layers.Conv2D(64, 3, activation="relu", padding="same"),
        keras.layers.GlobalAveragePooling2D(),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(len(KINDS), activation="softmax"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def train(epochs: int = 10) -> None:
    keras.utils.set_random_seed(0)
    x, y, _ = load_split("train")
    model = build()
    model.fit(x, y, validation_split=0.1, epochs=epochs, batch_size=32, verbose=2)
    model.save(MODEL_PATH)
    print(f"saved {MODEL_PATH.relative_to(ROOT)} ({model.count_params():,} parameters)")


def predict(model: keras.Model, paths: list) -> list[tuple[str, float]]:
    probs = model.predict(np.stack([load_image(p) for p in paths]), verbose=0)
    return [(KINDS[int(p.argmax())], float(p.max())) for p in probs]


def evaluate() -> dict:
    model = keras.models.load_model(MODEL_PATH)
    x, y, rows = load_split("test")
    pred = model.predict(x, verbose=0).argmax(axis=1)
    report = {"overall": round(float((pred == y).mean()), 4)}
    for level in ("light", "medium", "heavy"):
        idx = [i for i, r in enumerate(rows) if r["level"] == level]
        report[level] = round(float((pred[idx] == y[idx]).mean()), 4)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "evaluate"])
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    train(args.epochs) if args.command == "train" else evaluate()
