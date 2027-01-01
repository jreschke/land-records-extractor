from __future__ import annotations
import numpy as np
from ..schema import Word
from .base import OcrEngine, split_line


class PaddleOcrEngine(OcrEngine):
    """PaddleOCR 3.x (PP-OCRv6 medium by default). Word boxes come from the recogniser's character
    columns (return_word_box); a line falls back to split_line if they don't line up with the text.
    The detector input is capped: uncapped 300-dpi pages have been reported using tens of GB on CPU."""
    name = "paddleocr"
    granularity = "line"
    process_only = True      # Paddle's CPU threads (OpenMP / MKL) must not inherit Tesseract's cap
    models: dict = {}        # PaddleOCR's defaults

    @classmethod
    def available(cls):
        import importlib.util
        if importlib.util.find_spec("paddleocr") and importlib.util.find_spec("paddle"):
            return True, ""
        return False, "pip install paddleocr paddlepaddle"

    def __init__(self, options=None):
        super().__init__(options)
        from paddleocr import PaddleOCR
        kw = dict(use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False,
                  text_det_limit_type="max", text_det_limit_side_len=int(self.options.get("det_limit_side_len", 1920)))
        if "enable_mkldnn" in self.options:                  # some CPU builds need False (see PaddleOCR issue 17955)
            kw["enable_mkldnn"] = bool(self.options["enable_mkldnn"])
        kw.update(self.models)
        kw["return_word_box"] = True
        kw.update(self.options.get("params", {}))            # any other PaddleOCR(...) argument
        try:
            self._engine = PaddleOCR(cpu_threads=int(self.options.get("threads", 4)), **kw)
        except TypeError:                                    # this version has no cpu_threads argument
            self._engine = PaddleOCR(**kw)

    def ocr(self, image: np.ndarray) -> list[Word]:
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        res = self._engine.predict(image[..., ::-1])
        words: list[Word] = []
        for page in res or []:
            polys, texts, scores = page["rec_polys"], page["rec_texts"], page["rec_scores"]
            wtexts, wboxes = page.get("text_word") or [], page.get("text_word_boxes") or []
            order = sorted(range(len(texts)), key=lambda i: (np.asarray(polys[i])[:, 1].min(),
                                                            np.asarray(polys[i])[:, 0].min()))
            for li, i in enumerate(order):
                p = np.asarray(polys[i], dtype=float)
                got = []
                if i < len(wtexts) and i < len(wboxes) and len(wtexts[i]) == len(wboxes[i]):
                    got = _regroup(texts[i], wtexts[i], wboxes[i], float(scores[i]), li)
                words += got or split_line(texts[i], p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max(),
                                           float(scores[i]), li)
        return words


def _regroup(text: str, pieces: list, boxes: list, conf: float, line: int) -> list[Word]:
    """Paddle's word pieces split at script changes ("429," -> "429", ","), not at spaces.
    Merge them back into the line's space-separated words; [] if they don't add up to the text."""
    pieces = [(str(t).replace(" ", ""), b) for t, b in zip(pieces, boxes)]
    pieces = [(t, b) for t, b in pieces if t]
    out, k = [], 0
    for tok in text.split():
        got, bs = "", []
        while k < len(pieces) and len(got) < len(tok):
            got += pieces[k][0]
            bs.append(pieces[k][1])
            k += 1
        if got != tok:
            return []
        out.append(Word(tok, min(float(b[0]) for b in bs), min(float(b[1]) for b in bs),
                        max(float(b[2]) for b in bs), max(float(b[3]) for b in bs), conf, line))
    return out if k == len(pieces) else []


class PaddleMobileEngine(PaddleOcrEngine):
    """Same adapter with the small PP-OCRv5 mobile models: faster, less memory, lower accuracy."""
    name = "paddle_mobile"
    models = {"text_detection_model_name": "PP-OCRv5_mobile_det", "text_recognition_model_name": "PP-OCRv5_mobile_rec"}
