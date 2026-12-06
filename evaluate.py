"""Score the whole pipeline on data/test: type, total and description.

    python evaluate.py

Writes results/metrics.json and results/errors.csv.
"""
from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import csv
import json
import time
import unicodedata
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz

from extract.pipeline import run

ROOT = Path(__file__).resolve().parent
TEST = ROOT / "data" / "test"


def plain(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return " ".join(text.upper().split())


def main() -> None:
    truth = pd.DataFrame(list(csv.DictReader(open(TEST / "labels.csv", encoding="utf-8"))))
    start = time.perf_counter()
    got = run([TEST / f for f in truth["file"]])
    elapsed = time.perf_counter() - start
    df = truth.merge(got, on="file", suffixes=("_true", "_pred"))
    df["kind_ok"] = df["kind_true"] == df["kind_pred"]
    df["total_ok"] = (df["total_pred"].fillna(-1) - df["total_true"].astype(float)).abs() < 0.005
    df["desc_exact"] = df["description_true"].map(plain) == df["description_pred"].map(plain)
    df["desc_close"] = [fuzz.ratio(plain(a), plain(b)) >= 85 for a, b in zip(df["description_true"], df["description_pred"])]

    def score(part: pd.DataFrame) -> dict:
        return {"documents": len(part), "type": round(part["kind_ok"].mean(), 3),
                "total": round(part["total_ok"].mean(), 3), "description_exact": round(part["desc_exact"].mean(), 3),
                "description_close": round(part["desc_close"].mean(), 3)}

    metrics = {"all": score(df)}
    for level in ("light", "medium", "heavy"):
        metrics[level] = score(df[df["level"] == level])
    for kind in ("nota_fiscal", "comprovante"):
        metrics[kind] = score(df[df["kind_true"] == kind])
    metrics["seconds_per_document"] = round(elapsed / len(df), 2)
    metrics["minutes_per_1000_documents"] = round(elapsed / len(df) * 1000 / 60, 1)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    errors = df[~(df["total_ok"] & df["desc_close"])]
    errors[["file", "level", "kind_true", "total_true", "total_pred", "description_true", "description_pred"]] \
        .to_csv(ROOT / "results" / "errors.csv", index=False)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
