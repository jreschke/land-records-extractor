from __future__ import annotations
import os
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from ..schema import Word
from .base import OcrEngine, split_block, split_line


class DoclingEngine(OcrEngine):
    """Docling document conversion. NOT exercised in the build environment.
    Docling returns text items (paragraphs, headings, table cells) with a bounding box each,
    so rows are found in the ink, word boxes are interpolated, and there is no per-word confidence.
    Air-gapped: run `docling-tools models download` once and set DOCLING_ARTIFACTS_PATH."""
    name = "docling"
    granularity = "block"
    process_only = True      # torch threads must not inherit Tesseract's OpenMP cap; threads come from
                             # DOCLING_NUM_THREADS, which the worker sets from `threads`

    @classmethod
    def available(cls):
        import importlib.util
        return (True, "") if importlib.util.find_spec("docling") else (False, "pip install docling")

    def __init__(self, options=None):
        super().__init__(options)
        if self.options.get("artifacts_path"):      # local models: no Hugging Face download at start-up
            os.environ.setdefault("DOCLING_ARTIFACTS_PATH", os.path.expanduser(self.options["artifacts_path"]))
        from docling.document_converter import DocumentConverter
        self._conv = DocumentConverter()

    def ocr(self, image: np.ndarray) -> list[Word]:
        h, w = image.shape[:2]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "page.png"
            Image.fromarray(image).save(p)
            doc = self._conv.convert(str(p)).document
        words: list[Word] = []
        line = 0
        for item in doc.texts:
            if not item.prov or not item.text.strip():
                continue
            prov = item.prov[0]
            size = doc.pages[prov.page_no].size
            bb = prov.bbox.to_top_left_origin(page_height=size.height)
            sx, sy = w / size.width, h / size.height
            rows = [r for r in item.text.split("\n") if r.strip()] or [item.text]
            # no line geometry inside a block: find its rows in the ink
            got = split_block(" ".join(rows), bb.l * sx, bb.t * sy, bb.r * sx, bb.b * sy, 1.0, line, line, image, rows=rows)
            if got:
                words += got
                line = got[-1].line + 1
                continue
            rh = (bb.b - bb.t) / len(rows)
            for k, row in enumerate(rows):   # no ink rows found: split its height evenly
                words += split_line(row, bb.l * sx, (bb.t + k * rh) * sy, bb.r * sx, (bb.t + (k + 1) * rh) * sy,
                                    1.0, line, block=line, image=image)
                line += 1
        return words
