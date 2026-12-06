"""Photos in, a spreadsheet of document type, total and description out.

    python -m extract.pipeline photos/ --output extracted.csv
"""
from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import argparse
import time
from pathlib import Path

import keras
import pandas as pd
import pytesseract
from PIL import Image

from extract import fields
from extract.scan import flatten
from model.classifier import MODEL_PATH, predict

OCR_CONFIG = "--psm 4"


def read_document(path: Path, kind: str) -> dict:
    page = flatten(Image.open(path))
    text = pytesseract.image_to_string(page, lang="por", config=OCR_CONFIG)
    return {"total": fields.total(text, kind), "description": fields.description(text, kind), "ocr_text": text}


def run(paths: list[Path], model=None) -> pd.DataFrame:
    model = model or keras.models.load_model(MODEL_PATH)
    kinds = predict(model, paths)
    rows = []
    for path, (kind, confidence) in zip(paths, kinds):
        start = time.perf_counter()
        found = read_document(path, kind)
        rows.append({"file": path.name, "kind": kind, "kind_confidence": round(confidence, 4),
                     "total": found["total"], "description": found["description"],
                     "seconds": round(time.perf_counter() - start, 2), "ocr_text": found["ocr_text"]})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", default="extracted.csv")
    args = parser.parse_args()
    paths = sorted(p for p in args.folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    out = run(paths)
    out.drop(columns="ocr_text").to_csv(args.output, index=False)
    print(f"{len(out)} documents -> {args.output}")


if __name__ == "__main__":
    main()
