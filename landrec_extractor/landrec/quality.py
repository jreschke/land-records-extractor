"""Cheap page-image and OCR-output metrics. The router's rules are written against these names."""
from __future__ import annotations
import re
import cv2
import numpy as np
from .schema import Word


def _small_gray(img: np.ndarray, long_side: int = 1200) -> np.ndarray:
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    s = long_side / max(g.shape)
    return cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g


def estimate_skew(gray: np.ndarray, limit: float = 5.0, step: float = 0.25) -> float:
    """Projection-profile skew estimate in degrees (positive = text rises to the right)."""
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = bw.shape
    my, mx = h // 10, w // 10          # ignore borders: punch holes and edge shadows dominate otherwise
    bw = bw[my:h - my, mx:w - mx]
    h, w = bw.shape
    best, best_score = 0.0, -1.0
    for a in np.arange(-limit, limit + step, step):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), float(a), 1.0)
        rot = cv2.warpAffine(bw, m, (w, h), flags=cv2.INTER_NEAREST)
        prof = rot.sum(axis=1).astype(np.float64)
        score = float(((prof[1:] - prof[:-1]) ** 2).sum())
        if score > best_score:
            best, best_score = float(a), score
    return -best  # rotation that straightens the page is `best`; the page's own skew is the opposite


def drawing_ink(gray_small: np.ndarray) -> float:
    """Share of ink in large, sparse shapes that are not straight horizontal/vertical rules:
    map and survey linework, curves, diagonals. Table grids and form boxes are removed first,
    and characters are too small to count. ~0 on text pages and forms, ~0.15+ on plats/maps."""
    _, bw = cv2.threshold(gray_small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = bw.shape
    k = max(25, int(0.03 * max(h, w)))
    rules = (cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1))) |
             cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k))))
    rest = cv2.subtract(bw, rules)
    n, _, st, _ = cv2.connectedComponentsWithStats(rest, connectivity=8)
    if n <= 1:
        return 0.0
    st = st[1:]
    bw_w, bw_h, area = st[:, 2], st[:, 3], st[:, 4]
    big_sparse = (np.maximum(bw_w, bw_h) > 0.08 * min(h, w)) & (area / (bw_w * bw_h) < 0.15)
    return round(float(area[big_sparse].sum() / max(int((bw > 0).sum()), 1)), 3)


def image_metrics(img: np.ndarray, dpi: float) -> dict:
    g = _small_gray(img)
    p5, p95 = np.percentile(g, [5, 95])
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA] if n > 1 else np.array([])
    speckle = float((areas <= 3).sum() / max(len(areas), 1))   # share of ink blobs that are tiny dots
    color = 0.0
    if img.ndim == 3:
        s = 1200 / max(img.shape[:2])
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
        hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
        color = float(((hsv[..., 1] > 40) & (hsv[..., 2] > 60)).mean())  # tinted pixels: stamps, pale watermarks
    skew = estimate_skew(g)
    return {"dpi": round(float(dpi)), "skew_deg": round(skew, 2), "abs_skew_deg": round(abs(skew), 2),
            "blur": round(float(cv2.Laplacian(g, cv2.CV_64F).var()), 1),   # low = soft / out of focus
            "contrast": round(float(p95 - p5), 1),
            "speckle": round(speckle, 3),
            "color_fraction": round(color, 4),
            "dark_fraction": round(float((bw > 0).mean()), 3),
            "drawing_ink": drawing_ink(g)}


_GARBAGE = re.compile(r"^[^A-Za-z0-9]+$|[^\x20-\x7e]|(.)\1{4,}")


def ocr_metrics(words: list[Word]) -> dict:
    if not words:
        return {"n_words": 0, "mean_conf": 0.0, "low_conf_share": 1.0, "garbage_ratio": 1.0}
    conf = np.array([w.conf for w in words])
    multi = [w.text for w in words if len(w.text) > 1]
    garbage = sum(bool(_GARBAGE.search(t)) for t in multi) / max(len(multi), 1)
    return {"n_words": len(words), "mean_conf": round(float(conf.mean()), 3),
            "low_conf_share": round(float((conf < 0.6).mean()), 3),
            "garbage_ratio": round(garbage, 3)}


def score(metrics: dict, max_words: int) -> float:
    """Single number used to pick the best of several OCR runs for a page."""
    if not metrics.get("n_words"):
        return 0.0
    coverage = min(1.0, metrics["n_words"] / max(max_words, 1))
    return round(metrics["mean_conf"] * (1 - metrics["garbage_ratio"]) * coverage, 4)
