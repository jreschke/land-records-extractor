from __future__ import annotations
import os
import shutil
import numpy as np
from PIL import Image
from ..schema import Word
from .base import OcrEngine

# Tesseract uses up to 4 OpenMP threads per page; one per worker is best for bulk runs. This must be
# set before libtesseract loads. Worker processes of the other engines remove it (engines/pool.py).
os.environ.setdefault("OMP_THREAD_LIMIT", "1")


class TesseractEngine(OcrEngine):
    """Tesseract with word boxes and per-word confidence.
    Uses tesserocr when installed (in-process, releases the GIL); otherwise pytesseract,
    which starts one tesseract process per page - also safe to call from threads."""
    name = "tesseract"

    @classmethod
    def available(cls):
        try:
            import tesserocr  # noqa: F401
            return True, ""
        except Exception:
            pass
        try:
            import pytesseract  # noqa: F401
        except Exception:
            return False, "pip install pytesseract (or tesserocr)"
        if not shutil.which("tesseract"):
            return False, "Tesseract binary not found: brew install tesseract"
        return True, ""

    def __init__(self, options=None):
        super().__init__(options)
        self.lang = self.options.get("lang", "eng")
        self.psm = int(self.options.get("psm", 3))
        self.oem = int(self.options.get("oem", 1))
        self._api = None
        try:
            import tesserocr
            self._api = tesserocr.PyTessBaseAPI(lang=self.lang, psm=self.psm, oem=self.oem)
            self._api.SetVariable("classify_enable_learning", "0")  # same result regardless of page order
        except Exception:
            self._api = None

    def ocr(self, image: np.ndarray) -> list[Word]:
        pil = Image.fromarray(image)
        return self._ocr_tesserocr(pil) if self._api else self._ocr_pytesseract(pil)

    def _ocr_tesserocr(self, pil) -> list[Word]:
        from tesserocr import RIL, iterate_level
        self._api.SetImage(pil)
        self._api.Recognize()
        words, lines, it = [], {}, self._api.GetIterator()
        for w in iterate_level(it, RIL.WORD):
            text = w.GetUTF8Text(RIL.WORD)
            box = w.BoundingBox(RIL.WORD)
            if not text or not text.strip() or not box:
                continue
            lb = w.BoundingBox(RIL.TEXTLINE)
            li = lines.setdefault(lb, len(lines))
            words.append(Word(text.strip(), *map(float, box), w.Confidence(RIL.WORD) / 100, li))
        self._api.Clear()
        return words

    def _ocr_pytesseract(self, pil) -> list[Word]:
        import pytesseract
        d = pytesseract.image_to_data(pil, lang=self.lang, config=f"--oem {self.oem} --psm {self.psm}",
                                      output_type=pytesseract.Output.DICT)
        words, lines = [], {}
        for i, text in enumerate(d["text"]):
            conf = float(d["conf"][i])
            if conf < 0 or not text.strip():
                continue
            key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
            li = lines.setdefault(key, len(lines))
            x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
            words.append(Word(text.strip(), x, y, x + w, y + h, conf / 100, li, d["block_num"][i]))
        return words
