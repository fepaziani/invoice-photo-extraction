"""Find the page in a photo and flatten it, like a document-scanner app.

The paper is the largest bright region. Its outline is simplified to four
corners and warped to a straight rectangle, then upscaled so the smallest
print is big enough for OCR. If no clean four-sided outline is found, the
minimum-area rectangle around the page is used instead.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def order_corners(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(4, 2).astype(np.float32)
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], np.float32)


def find_page(gray: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    page = max(contours, key=cv2.contourArea)
    approx = cv2.approxPolyDP(page, 0.02 * cv2.arcLength(page, True), True)
    if len(approx) == 4:
        return order_corners(approx)
    return order_corners(cv2.boxPoints(cv2.minAreaRect(page)))


def flatten(photo: Image.Image, target_width: int = 1800) -> np.ndarray:
    gray = cv2.cvtColor(np.array(photo.convert("RGB")), cv2.COLOR_RGB2GRAY)
    tl, tr, br, bl = corners = find_page(gray)
    width = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    height = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    scale = target_width / width if width / height > 0.7 else target_width * 0.55 / width
    w, h = int(width * scale), int(height * scale)
    M = cv2.getPerspectiveTransform(corners, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    page = cv2.warpPerspective(gray, M, (w, h), flags=cv2.INTER_CUBIC)
    # Even out the shadow, then sharpen a little.
    background = cv2.medianBlur(page, 51)
    page = cv2.divide(page, background, scale=255)
    return cv2.addWeighted(page, 1.5, cv2.GaussianBlur(page, (0, 0), 2), -0.5, 0)
