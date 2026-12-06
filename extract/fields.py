"""Read the total and the description out of OCR text.

OCR on bad photos swaps letters and digits (O for 0, S for 5, l for 1), drops
commas and splits lines. The parser works line by line around the labels a
fiscal document always prints: VALOR TOTAL DA NOTA and the item header on a
nota fiscal, VALOR and the merchant line on a sales slip.
"""
from __future__ import annotations

import re

MONEY = re.compile(r"(\d{1,3}(?:[.\s]\d{3})*[,.]\s?\d{2})(?!\d)")
DIGIT_FIXES = str.maketrans({"O": "0", "o": "0", "D": "0", "Q": "0", "S": "5", "s": "5",
                             "l": "1", "I": "1", "|": "1", "B": "8", "Z": "2", "G": "6"})


def to_float(text: str) -> float:
    digits = re.sub(r"[^\d]", "", text)
    return int(digits) / 100


def money_in(line: str) -> float | None:
    after_currency = line.split("$", 1)[-1]
    fixed = after_currency.translate(DIGIT_FIXES)
    found = MONEY.findall(fixed)
    return to_float(found[-1]) if found else None


def lines_of(text: str) -> list[str]:
    return [l.strip() for l in text.splitlines() if l.strip()]


def total(text: str, kind: str) -> float | None:
    lines = lines_of(text)
    label = re.compile(r"VALOR\s*TOTAL|TOTAL\s*DA\s*NOTA" if kind == "nota_fiscal" else r"VALOR", re.IGNORECASE)
    for i, line in enumerate(lines):
        if label.search(line):
            for candidate in lines[i:i + 3]:      # the amount is on the label line or just below it
                value = money_in(candidate)
                if value is not None:
                    return value
    candidates = [money_in(l) for l in lines if "R$" in l or "RS" in l]
    candidates = [c for c in candidates if c is not None]
    return max(candidates) if candidates else None


def description(text: str, kind: str) -> str:
    lines = lines_of(text)
    if kind == "nota_fiscal":
        for i, line in enumerate(lines):
            if re.search(r"DESCRI", line, re.IGNORECASE):
                for item in lines[i + 1:i + 4]:
                    words = item.replace("|", " ").split()
                    while words and re.fullmatch(r"[\d.,]+", words[-1]):   # qty and prices at the end
                        words.pop()
                    if len(" ".join(words)) >= 4:
                        return " ".join(words).upper()
        # Header unreadable: take the first line shaped like an item row,
        # some words followed by quantity, unit price and line total.
        for line in lines:
            amounts = MONEY.findall(line.translate(DIGIT_FIXES))
            words = line.replace("|", " ").split()
            while words and re.fullmatch(r"[\d.,]+", words[-1]):
                words.pop()
            if len(amounts) >= 2 and sum(c.isalpha() for c in " ".join(words)) >= 4 and "R$" not in line:
                return " ".join(words).upper()
        return ""
    for i, line in enumerate(lines):
        if re.search(r"VIA\s*CLIENTE", line, re.IGNORECASE) and i + 1 < len(lines):
            return lines[i + 1].upper()
    return ""
