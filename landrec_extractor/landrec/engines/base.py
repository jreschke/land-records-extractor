"""OCR engine interface. To add an engine: subclass OcrEngine, implement `ocr`,
and register it in engines/__init__.py. Nothing else in the project needs to change."""
from __future__ import annotations
import numpy as np
from ..schema import Word


class OcrEngine:
    name = "base"
    granularity = "word"     # what the engine natively returns: word | line | block
    local = True             # False for cloud APIs
    thread_safe = False      # True -> one instance shared by all threads
    process_only = False     # True -> always run in worker processes (own OpenMP / model memory)

    def __init__(self, options: dict | None = None):
        self.options = options or {}

    @classmethod
    def available(cls) -> tuple[bool, str]:
        """(usable?, reason if not). Must not import heavy libraries eagerly."""
        return True, ""

    def ocr(self, image: np.ndarray) -> list[Word]:
        """image: HxW (gray) or HxWx3 (RGB) uint8. Return words in image pixel coordinates,
        in reading order, with `line` set."""
        raise NotImplementedError


def split_line(text: str, x0: float, y0: float, x1: float, y1: float, conf: float, line: int,
               block: int = 0, image: np.ndarray | None = None) -> list[Word]:
    """Approximate word boxes for engines that only return line boxes: divide the line's
    width in proportion to character counts, then (given the page image) move each cut into
    the nearest blank gap in the ink. Flagged `approx` so the viewer can show it."""
    parts = text.split()
    if not parts:
        return []
    total = sum(len(p) for p in parts) + (len(parts) - 1)
    spans = _snap(image, x0, y0, x1, y1, parts) if image is not None else None
    out, pos = [], 0
    for k, p in enumerate(parts):
        a, b = spans[k] if spans else (x0 + (x1 - x0) * pos / total, x0 + (x1 - x0) * (pos + len(p)) / total)
        out.append(Word(p, a, y0, b, y1, conf, line, block, approx=True))
        pos += len(p) + 1
    return out


def _snap(image, x0, y0, x1, y1, parts) -> list[tuple[float, float]] | None:
    """Word spans from blank column gaps inside the line box; None if the crop has no usable ink."""
    import cv2
    h, w = image.shape[:2]
    c0, c1, r0, r1 = max(0, int(x0)), min(w, int(np.ceil(x1))), max(0, int(y0)), min(h, int(np.ceil(y1)))
    if c1 - c0 < 4 or r1 - r0 < 4:
        return None
    crop = image[r0:r1, c0:c1]
    crop = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    _, ink = cv2.threshold(crop, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if ink.mean() < 0.005 or crop.max() - crop.min() < 40:      # blank or flat crop: Otsu would pick noise
        return None
    on = np.flatnonzero(ink.sum(axis=0) >= 2)                   # >= 2 dark pixels: ignore single specks
    if not len(on):
        return None
    # ink segments: inked column runs split at blanks wide enough to be a word space (letter gaps are thinner)
    jumps = np.flatnonzero(np.diff(on) > max(2, 0.15 * (r1 - r0)))
    segs = []
    for a, b in zip(np.r_[on[0], on[jumps + 1]], np.r_[on[jumps], on[-1]] + 1):
        rows = np.flatnonzero(ink[:, a:b].any(axis=1))
        segs.append((int(a), int(b), int(rows[-1] - rows[0] + 1)))
    spans = _align(parts, segs) if len(segs) >= len(parts) else None
    if spans is None:                                           # words touch: proportional on the trimmed extent
        left, right = segs[0][0], segs[-1][1]
        total = sum(len(p) for p in parts) + (len(parts) - 1)
        spans, pos = [], 0
        for p in parts:
            spans.append((left + (right - left) * pos / total, left + (right - left) * (pos + len(p)) / total))
            pos += len(p) + 1
    return [(c0 + a, c0 + b) for a, b in spans]


def _align(parts, segs, span_max: int = 12):
    """Assign each word one or more consecutive ink segments (a, b, ink height), in order; leftover
    segments are skipped as specks. A word's expected width is its length x its own ink height x one
    per-line aspect, so large and small print in one line (e.g. a recording stamp) both fit.
    Dynamic programme, run twice: the second pass uses the aspect the first pass found."""
    n, m = len(parts), len(segs)
    hmed = float(np.median([s[2] for s in segs]))

    def solve(aspect):
        inf = float("inf")
        best = [[inf] * (m + 1) for _ in range(n + 1)]
        back = [[None] * (m + 1) for _ in range(n + 1)]
        best[0][0] = 0.0
        for j in range(1, m + 1):
            skip = (segs[j - 1][1] - segs[j - 1][0]) * segs[j - 1][2] / hmed ** 2   # by ink area: specks are cheap
            for i in range(n + 1):
                if best[i][j - 1] + skip < best[i][j]:
                    best[i][j], back[i][j] = best[i][j - 1] + skip, (i, j - 1, None)
            for i in range(1, n + 1):
                hmax, gap2 = 0, 0
                for k in range(j - 1, max(-1, j - 1 - span_max), -1):   # word i covers segments k..j-1
                    hmax = max(hmax, segs[k][2])
                    if k < j - 1:
                        gap2 += (segs[k + 1][0] - segs[k][1]) ** 2       # blanks inside a word: fine if letter-sized
                    if best[i - 1][k] == inf:
                        continue
                    r = (segs[j - 1][1] - segs[k][0]) / (len(parts[i - 1]) * hmax)
                    c = best[i - 1][k] + np.log(r / aspect) ** 2 + gap2 / hmax ** 2
                    if c < best[i][j]:
                        best[i][j], back[i][j] = c, (i - 1, k, (segs[k][0], segs[j - 1][1], r))
        if best[n][m] == float("inf"):
            return None
        out, i, j = [], n, m
        while i or j:
            pi, pj, span = back[i][j]
            if span:
                out.append(span)
            i, j = pi, pj
        return out[::-1]

    total_h = sum(len(p) for p in parts) * hmed
    first = solve((segs[-1][1] - segs[0][0]) / total_h)
    if first is None:
        return None
    second = solve(float(np.median([r for _, _, r in first]))) or first
    return [(a, b) for a, b, _ in second]


def split_block(text: str, x0: float, y0: float, x1: float, y1: float, conf: float, line: int,
                block: int, image: np.ndarray, rows: list[str] | None = None) -> list[Word] | None:
    """Word boxes for engines that only return block boxes: find the text rows from blank bands
    in the ink, give each row a share of the words by its inked width, then split_line each row.
    `rows`: the engine's own line breaks, used as-is when their count matches the rows found.
    Words get consecutive `line` numbers from `line`. None if no rows show in the ink."""
    import cv2
    h, w = image.shape[:2]
    c0, c1, r0, r1 = max(0, int(x0)), min(w, int(np.ceil(x1))), max(0, int(y0)), min(h, int(np.ceil(y1)))
    if c1 - c0 < 4 or r1 - r0 < 4:
        return None
    crop = image[r0:r1, c0:c1]
    crop = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    if crop.max() - crop.min() < 40:
        return None
    _, ink = cv2.threshold(crop, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    on = np.flatnonzero(ink.sum(axis=1) >= max(2, 0.01 * (c1 - c0)))
    if not len(on):
        return None
    cuts = np.flatnonzero(np.diff(on) > 1)
    bands = [(int(a), int(b) + 1) for a, b in zip(np.r_[on[0], on[cuts + 1]], np.r_[on[cuts], on[-1]])]
    med = float(np.median([b - a for a, b in bands]))
    bands = [bd for bd in bands if bd[1] - bd[0] >= 0.35 * med]            # specks, rules, stray dots
    # shortcut: touching lines show as one tall band and are cut evenly; a valley search in the profile would be closer
    split = []
    for a, b in bands:
        n = max(1, round((b - a) / med))
        split += [(a + (b - a) * k // n, a + (b - a) * (k + 1) // n) for k in range(n)]
    parts = text.split()
    if not split or not parts:
        return None
    if rows and len(rows) == len(split):
        texts = rows
    else:
        split = split[:len(parts)]
        widths = []
        for a, b in split:
            cols = np.flatnonzero(ink[a:b].sum(axis=0) >= 1)
            widths.append(max(1, cols[-1] - cols[0] + 1) if len(cols) else 1)
        # fill rows in order: row k takes words until its share of the characters (by inked width) is used
        total, room = sum(len(p) + 1 for p in parts), sum(widths)
        texts, cur, used, k = [], [], 0, 0
        for i, p in enumerate(parts):
            if cur and used + len(p) / 2 > total * sum(widths[:k + 1]) / room and len(split) - k - 1 > 0 \
                    and len(parts) - i >= len(split) - k - 1:
                texts.append(" ".join(cur))
                cur, k = [], k + 1
            cur.append(p)
            used += len(p) + 1
        texts.append(" ".join(cur))
        split = split[:len(texts)]
    out = []
    for k, ((a, b), t) in enumerate(zip(split, texts)):
        out += split_line(t, x0, r0 + a, x1, r0 + b, conf, line + k, block, image=image)
    return out


def assign_lines(words: list[Word]) -> list[Word]:
    """Group loose words into lines by vertical overlap and sort into reading order."""
    words = sorted(words, key=lambda w: ((w.y0 + w.y1) / 2, w.x0))
    lines: list[list[Word]] = []
    for w in words:
        cy, h = (w.y0 + w.y1) / 2, w.y1 - w.y0
        for ln in reversed(lines[-6:]):
            ly0 = min(x.y0 for x in ln)
            ly1 = max(x.y1 for x in ln)
            if ly0 - 0.1 * h <= cy <= ly1 + 0.1 * h:
                ln.append(w)
                break
        else:
            lines.append([w])
    out = []
    for i, ln in enumerate(lines):
        for w in sorted(ln, key=lambda w: w.x0):
            w.line = i
            out.append(w)
    return out
