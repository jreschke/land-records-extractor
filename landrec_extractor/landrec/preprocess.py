"""Image clean-up steps. Each returns the new image plus the 2x3 affine that maps
ORIGINAL pixel coordinates to the new image, so OCR boxes can be mapped back."""
from __future__ import annotations
import cv2
import numpy as np
from .quality import estimate_skew, _small_gray

IDENTITY = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float64)


def _gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def remove_color(img):
    """Drop coloured overlays (watermarks, ink stamps). Tinted, reasonably bright pixels are
    painted white; black text is dark in every channel so it survives, including where a
    watermark crosses it."""
    if img.ndim == 2:
        return img, IDENTITY
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    out = img.max(axis=2)
    out[(hsv[..., 1] > 40) & (hsv[..., 2] > 100)] = 255
    return out, IDENTITY


def deskew(img):
    angle = estimate_skew(_small_gray(img))
    if abs(angle) < 0.2:
        return img, IDENTITY
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), -angle, 1.0)
    out = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out, m


def denoise(img):
    return cv2.medianBlur(_gray(img), 3), IDENTITY


def binarize(img):
    g = _gray(img)
    out = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 15)
    return out, IDENTITY


def upscale(img, factor: float = 2.0):
    out = cv2.resize(img, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
    return out, np.array([[factor, 0, 0], [0, factor, 0]], dtype=np.float64)


def contrast(img):
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(_gray(img)), IDENTITY


STEPS = {"remove_color": remove_color, "deskew": deskew, "denoise": denoise,
         "binarize": binarize, "upscale": upscale, "contrast": contrast}


def apply(img: np.ndarray, steps: list[str]):
    """Run steps in order. Returns (image, combined affine original->processed)."""
    total = np.vstack([IDENTITY, [0, 0, 1]])
    for name in steps or []:
        if name not in STEPS:
            raise ValueError(f"unknown preprocess step {name!r}; choose from {sorted(STEPS)}")
        img, m = STEPS[name](img)
        total = np.vstack([m, [0, 0, 1]]) @ total
    return img, total[:2]


def boxes_to_original(words, affine: np.ndarray, width: int, height: int):
    """Map word boxes from processed-image coordinates back to the original page image."""
    if np.allclose(affine, IDENTITY):
        return words
    inv = cv2.invertAffineTransform(affine)
    for w in words:
        pts = np.array([[w.x0, w.y0, 1], [w.x1, w.y0, 1], [w.x1, w.y1, 1], [w.x0, w.y1, 1]]) @ inv.T
        w.x0, w.y0 = float(max(0, pts[:, 0].min())), float(max(0, pts[:, 1].min()))
        w.x1, w.y1 = float(min(width, pts[:, 0].max())), float(min(height, pts[:, 1].max()))
    return words
