"""Render a document, photograph it, flatten it and read it back with OCR."""
import random
import shutil

import pytest
import pytesseract
from PIL import Image

from docgen.degrade import photograph
from docgen.render import cnpj, render
from extract import fields
from extract.scan import flatten

needs_tesseract = pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")


def test_generated_cnpjs_have_valid_check_digits():
    rng = random.Random(0)
    for _ in range(50):
        digits = [int(c) for c in cnpj(rng) if c.isdigit()]
        for n, weights in ((12, [5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2]), (13, [6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2])):
            rest = sum(d * w for d, w in zip(digits[:n], weights)) % 11
            assert digits[n] == (0 if rest < 2 else 11 - rest)


def test_flatten_returns_an_upright_page():
    rng = random.Random(1)
    page, _ = render("nota_fiscal", rng)
    flat = flatten(photograph(page, "medium", rng))
    h, w = flat.shape
    assert 1.1 < h / w < 1.5          # a DANFE page, not the whole photo


@needs_tesseract
@pytest.mark.parametrize("kind", ["nota_fiscal", "comprovante"])
def test_reads_the_total_of_a_light_photo(kind):
    rng = random.Random(3)
    page, truth = render(kind, rng)
    text = pytesseract.image_to_string(flatten(photograph(page, "light", rng)), lang="por", config="--psm 4")
    assert fields.total(text, kind) == truth.total
