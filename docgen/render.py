"""Render synthetic Brazilian fiscal documents as clean images.

Two kinds of document, the two the original project had to tell apart:

* nota fiscal: a DANFE page (the printed copy of an electronic invoice) with
  issuer, access key, barcode, an item table and the invoice total
* comprovante: a card-machine sales slip, narrow, monospaced, with merchant,
  payment type and amount

Every company, number and item is made up. `render(kind, rng)` returns the
image and the ground truth the extractor is scored against.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass

import matplotlib
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
KINDS = ("nota_fiscal", "comprovante")

COMPANY_A = ["Comercial", "Distribuidora", "Papelaria", "Auto Peças", "Mercadinho", "Ferragens", "Elétrica", "Farmácia"]
COMPANY_B = ["Rio Verde", "Santa Luzia", "Boa Vista", "Serra Azul", "Vila Nova", "São Jorge", "Campo Belo", "Lagoa Seca"]
COMPANY_C = ["Ltda", "ME", "Eireli", "S.A."]
ITEMS = [
    "CABO HDMI 2 METROS", "PAPEL A4 500 FOLHAS", "OLEO MOTOR 5W30 1L", "LAMPADA LED 9W", "CANETA AZUL CX 50",
    "TONER IMPRESSORA LASER", "FILTRO DE AR MOTOR", "PASTILHA DE FREIO DIANT", "DETERGENTE 500ML CX 24",
    "LUVA NITRILICA CX 100", "DISJUNTOR BIPOLAR 32A", "FITA ISOLANTE 20M", "AGUA MINERAL 500ML FD 12",
    "TECLADO USB ABNT2", "MOUSE OPTICO USB", "CARTUCHO TINTA PRETO", "PILHA AA PACOTE 4", "EXTENSAO 5 TOMADAS",
]
ACQUIRERS = ["PAGFACIL", "CARTPAY", "VENDAMAIS", "PAGUEJA"]


def font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSansMono" if mono else "DejaVuSans"
    return ImageFont.truetype(os.path.join(FONT_DIR, f"{name}{'-Bold' if bold else ''}.ttf"), size)


def brl(value: float) -> str:
    return f"{value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def cnpj(rng: random.Random) -> str:
    base = [rng.randint(0, 9) for _ in range(8)] + [0, 0, 0, 1]
    for weights in ([5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2], [6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2]):
        rest = sum(d * w for d, w in zip(base, weights)) % 11
        base.append(0 if rest < 2 else 11 - rest)
    d = "".join(map(str, base))
    return f"{d[:2]}.{d[2:5]}.{d[5:8]}/{d[8:12]}-{d[12:]}"


def company(rng: random.Random) -> str:
    return f"{rng.choice(COMPANY_A)} {rng.choice(COMPANY_B)} {rng.choice(COMPANY_C)}"


@dataclass
class Truth:
    kind: str
    total: float
    description: str


def nota_fiscal(rng: random.Random) -> tuple[Image.Image, Truth]:
    w, h = 1000, 1300
    img = Image.new("L", (w, h), 255)
    d = ImageDraw.Draw(img)
    issuer = company(rng)
    d.rectangle([30, 30, w - 30, 230], outline=0, width=2)
    d.text((50, 45), issuer.upper(), font=font(26, bold=True), fill=0)
    d.text((50, 85), f"Rua {rng.choice(COMPANY_B)}, {rng.randint(10, 999)} - Centro", font=font(18), fill=0)
    d.text((50, 112), f"CNPJ {cnpj(rng)}", font=font(18), fill=0)
    d.text((620, 45), "DANFE", font=font(34, bold=True), fill=0)
    d.text((620, 90), "DOCUMENTO AUXILIAR DA", font=font(15), fill=0)
    d.text((620, 110), "NOTA FISCAL ELETRÔNICA", font=font(15), fill=0)
    d.text((620, 140), f"Nº {rng.randint(1, 999):03d}.{rng.randint(0, 999):03d}  SÉRIE {rng.randint(1, 9)}", font=font(17), fill=0)
    d.text((50, 160), "CHAVE DE ACESSO", font=font(14, bold=True), fill=0)
    key = "".join(str(rng.randint(0, 9)) for _ in range(44))
    d.text((50, 182), " ".join(key[i:i + 4] for i in range(0, 44, 4)), font=font(17, mono=True), fill=0)
    x = 50
    while x < w - 60:                                     # barcode-like strip
        bar = rng.choice([2, 3, 4, 6])
        if rng.random() < 0.55:
            d.rectangle([x, 245, x + bar, 305], fill=0)
        x += bar + rng.choice([2, 3])

    d.text((50, 330), "DADOS DOS PRODUTOS / SERVIÇOS", font=font(16, bold=True), fill=0)
    d.line([30, 360, w - 30, 360], fill=0, width=2)
    d.text((50, 368), "DESCRIÇÃO DO PRODUTO", font=font(15, bold=True), fill=0)
    d.text((610, 368), "QTD", font=font(15, bold=True), fill=0)
    d.text((690, 368), "VL. UNIT", font=font(15, bold=True), fill=0)
    d.text((840, 368), "VL. TOTAL", font=font(15, bold=True), fill=0)
    d.line([30, 395, w - 30, 395], fill=0, width=1)
    items = rng.sample(ITEMS, rng.randint(1, 5))
    total, y = 0.0, 410
    for item in items:
        qty = rng.randint(1, 12)
        unit = round(rng.uniform(3, 900), 2)
        line_total = round(qty * unit, 2)
        total += line_total
        d.text((50, y), item, font=font(18), fill=0)
        d.text((620, y), str(qty), font=font(18), fill=0)
        d.text((690, y), brl(unit), font=font(18), fill=0)
        d.text((840, y), brl(line_total), font=font(18), fill=0)
        y += 40
    total = round(total, 2)
    d.rectangle([560, 1060, w - 30, 1150], outline=0, width=2)
    d.text((580, 1072), "VALOR TOTAL DA NOTA", font=font(18, bold=True), fill=0)
    d.text((580, 1104), f"R$ {brl(total)}", font=font(26, bold=True), fill=0)
    d.text((50, 1180), "Consulte a autenticidade no portal nacional da NF-e", font=font(14), fill=0)
    return img, Truth("nota_fiscal", total, items[0])


def comprovante(rng: random.Random) -> tuple[Image.Image, Truth]:
    w, h = 460, 760
    img = Image.new("L", (w, h), 255)
    d = ImageDraw.Draw(img)
    merchant = company(rng).upper()
    total = round(rng.uniform(5, 3000), 2)
    mono = lambda s: font(s, mono=True)
    lines = [
        (rng.choice(ACQUIRERS), font(30, bold=True)),
        ("", mono(18)),
        ("COMPROVANTE DE VENDA", font(22, bold=True)),
        ("VIA CLIENTE", mono(18)),
        ("", mono(18)),
        (merchant[:30], font(20, bold=True)),
        (f"CNPJ {cnpj(rng)}", mono(17)),
        (f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/2024  {rng.randint(8, 21):02d}:{rng.randint(0, 59):02d}", mono(18)),
        ("", mono(18)),
        (rng.choice(["CREDITO A VISTA", "DEBITO", "CREDITO 3X SEM JUROS"]), mono(20)),
        (f"**** **** **** {rng.randint(1000, 9999)}", mono(18)),
        ("", mono(18)),
        (f"VALOR: R$ {brl(total)}", font(28, bold=True)),
        ("", mono(18)),
        (f"AUT: {rng.randint(100000, 999999)}  DOC: {rng.randint(1000, 9999)}", mono(17)),
        ("TRANSACAO AUTORIZADA MEDIANTE", mono(16)),
        ("USO DE SENHA PESSOAL", mono(16)),
    ]
    y = 40
    for text, f in lines:
        width = d.textlength(text, font=f)
        d.text(((w - width) / 2, y), text, font=f, fill=0)
        y += f.size + 18
    return img, Truth("comprovante", total, merchant[:30])


def render(kind: str, rng: random.Random) -> tuple[Image.Image, Truth]:
    return nota_fiscal(rng) if kind == "nota_fiscal" else comprovante(rng)
