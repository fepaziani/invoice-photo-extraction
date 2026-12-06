"""Turn a clean document into something that looks like a bad phone photo.

The page is tinted, put on a table, tilted in perspective, rotated, lit
unevenly, blurred, sprinkled with sensor noise, downscaled and saved as a low
quality JPEG. Three levels, so the results can be read by difficulty.
"""
from __future__ import annotations

import io
import random

import cv2
import numpy as np
from PIL import Image

LEVELS = {
    #          tilt  rotate  blur  noise  long side  jpeg
    "light":  (0.03, 2.0,    0.4,  3,     1400,      80),
    "medium": (0.06, 5.0,    1.0,  7,     1200,      55),
    "heavy":  (0.10, 9.0,    1.6,  12,    1000,      30),
}


def photograph(page: Image.Image, level: str, rng: random.Random) -> Image.Image:
    tilt, max_rot, blur, noise, long_side, quality = LEVELS[level]
    np_rng = np.random.default_rng(rng.randint(0, 2**31))
    paper = np.array(page.convert("RGB"), dtype=np.float32)
    paper *= np.array([rng.uniform(0.9, 1.0), rng.uniform(0.88, 0.98), rng.uniform(0.8, 0.95)])

    # Put the page on a table, leaving a margin so the edges stay visible.
    ph, pw = paper.shape[:2]
    scale = rng.uniform(1.25, 1.6)
    H, W = int(ph * scale), int(pw * scale)
    table = np.array([rng.uniform(40, 120), rng.uniform(35, 100), rng.uniform(30, 90)], dtype=np.float32)
    canvas = np.ones((H, W, 3), np.float32) * table
    canvas += np_rng.normal(0, 10, canvas.shape).astype(np.float32)
    x0, y0 = rng.randint(int(0.05 * W), W - pw - int(0.05 * W)), rng.randint(int(0.05 * H), H - ph - int(0.05 * H))

    # Perspective: move each corner of the page a little.
    src = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    jitter = lambda: rng.uniform(-tilt, tilt)
    dst = np.float32([[x0 + jitter() * pw, y0 + jitter() * ph], [x0 + pw + jitter() * pw, y0 + jitter() * ph],
                      [x0 + pw + jitter() * pw, y0 + ph + jitter() * ph], [x0 + jitter() * pw, y0 + ph + jitter() * ph]])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(paper, M, (W, H), borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.ones((ph, pw), np.float32), M, (W, H))
    canvas = canvas * (1 - mask[..., None]) + warped * mask[..., None]

    R = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-max_rot, max_rot), 1.0)
    canvas = cv2.warpAffine(canvas, R, (W, H), borderMode=cv2.BORDER_REFLECT)

    # Uneven light: a soft shadow across the frame.
    gx, gy = np.meshgrid(np.linspace(0, 1, W), np.linspace(0, 1, H))
    angle = rng.uniform(0, 2 * np.pi)
    shade = 1 - rng.uniform(0.1, 0.35) * (np.cos(angle) * gx + np.sin(angle) * gy)
    canvas *= shade[..., None]

    if blur > 0:
        canvas = cv2.GaussianBlur(canvas, (0, 0), rng.uniform(0.5, 1.0) * blur * scale)
    canvas += np_rng.normal(0, noise, canvas.shape)
    canvas = np.clip(canvas, 0, 255).astype(np.uint8)

    f = long_side / max(H, W)
    canvas = cv2.resize(canvas, (int(W * f), int(H * f)), interpolation=cv2.INTER_AREA)
    buffer = io.BytesIO()
    Image.fromarray(canvas).save(buffer, format="JPEG", quality=quality)
    return Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")
