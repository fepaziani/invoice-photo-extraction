"""Write train and test sets of synthetic document photos.

    python -m docgen.make_dataset --train 2400 --test 300

Each image has a row in labels.csv with its kind, total, description and
degradation level. Train and test use different seeds, so no page repeats.
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from docgen.degrade import LEVELS, photograph
from docgen.render import KINDS, render

DATA = Path(__file__).resolve().parents[1] / "data"


def write_split(name: str, n: int, seed: int) -> None:
    rng = random.Random(seed)
    folder = DATA / name
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n):
        kind = KINDS[i % 2]
        level = list(LEVELS)[(i // 2) % 3]
        page, truth = render(kind, rng)
        path = folder / f"{name}_{i:05d}.jpg"
        photograph(page, level, rng).save(path, quality=92)
        rows.append({"file": path.name, "kind": kind, "level": level,
                     "total": f"{truth.total:.2f}", "description": truth.description})
    with open(folder / "labels.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{n} images -> {folder}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=2400)
    parser.add_argument("--test", type=int, default=300)
    args = parser.parse_args()
    write_split("train", args.train, seed=1)
    write_split("test", args.test, seed=2)


if __name__ == "__main__":
    main()
