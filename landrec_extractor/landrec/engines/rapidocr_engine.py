from __future__ import annotations
import numpy as np
from ..schema import Word
from .base import OcrEngine, split_line


class RapidOcrEngine(OcrEngine):
    """PP-OCR models on ONNX Runtime. Pip-only, CPU. Detects lines; word boxes come from
    the recogniser's character positions (return_word_box)."""
    name = "rapidocr"

    @classmethod
    def available(cls):
        try:
            import rapidocr  # noqa: F401
            import onnxruntime  # noqa: F401
            return True, ""
        except Exception:
            return False, "pip install rapidocr onnxruntime"

    def __init__(self, options=None):
        super().__init__(options)
        from rapidocr import RapidOCR
        n = int(self.options.get("intra_op_threads", 1))
        params = {"Global.log_level": "error",
                  "EngineConfig.onnxruntime.intra_op_num_threads": n,
                  "EngineConfig.onnxruntime.inter_op_num_threads": 1}
        params.update(self.options.get("params", {}))   # e.g. {"Global.lang_rec": "en"} - see RapidOCR docs
        self._engine = RapidOCR(params=params)

    def ocr(self, image: np.ndarray) -> list[Word]:
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        res = self._engine(image[..., ::-1], return_word_box=True)   # RapidOCR expects BGR arrays
        if res is None or res.txts is None:
            return []
        order = sorted(range(len(res.txts)), key=lambda i: (np.asarray(res.boxes[i])[:, 1].min(),
                                                           np.asarray(res.boxes[i])[:, 0].min()))
        words: list[Word] = []
        word_results = getattr(res, "word_results", None)
        for li, i in enumerate(order):
            pts = np.asarray(res.boxes[i], dtype=float)
            x0, y0, x1, y1 = pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()
            got = []
            try:
                for txt, sc, box in (word_results[i] if word_results else []):
                    b = np.asarray(box, dtype=float)
                    if str(txt).strip():
                        got.append(Word(str(txt).strip(), b[:, 0].min(), b[:, 1].min(), b[:, 0].max(),
                                        b[:, 1].max(), float(sc), li))
            except Exception:
                got = []
            words += got or split_line(res.txts[i], x0, y0, x1, y1, float(res.scores[i]), li)
        return words
