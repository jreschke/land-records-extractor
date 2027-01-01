"""Join the active OCR run of every page into one document text with character offsets,
so a span found by a regex, a model or an LLM can be turned back into boxes on the page."""
from __future__ import annotations
from dataclasses import dataclass
import bisect
from . import store


@dataclass
class DocWord:
    page: int
    text: str
    box: tuple[float, float, float, float]
    conf: float
    line_id: str          # e.g. "P2-L014"
    start: int            # character offsets into Document.text
    end: int


@dataclass
class Line:
    line_id: str
    page: int
    start: int
    end: int


class Document:
    def __init__(self, doc_id: str):
        meta = store.load_meta(doc_id)
        active = store.get_active(doc_id)
        self.doc_id, self.meta = doc_id, meta
        self.words: list[DocWord] = []
        self.lines: list[Line] = []
        self.page_starts: dict[int, int] = {}
        parts: list[str] = []
        pos = 0

        def emit(s: str):
            nonlocal pos
            parts.append(s)
            pos += len(s)

        for pm in meta["pages"]:
            p = pm["page"]
            emit(f"<<PAGE {p}>>\n")
            self.page_starts[p] = pos
            run = active.get(str(p))
            ocr = store.load_ocr(doc_id, p, run) if run else None
            groups: dict[int, list] = {}
            for w in (ocr.words if ocr else []):
                groups.setdefault(w.line, []).append(w)       # dicts keep first-seen (reading) order
            for n, ws in enumerate(groups.values(), 1):
                lid, lstart = f"P{p}-L{n:03d}", pos
                for i, w in enumerate(ws):
                    if i:
                        emit(" ")
                    self.words.append(DocWord(p, w.text, (w.x0, w.y0, w.x1, w.y1), w.conf, lid, pos, pos + len(w.text)))
                    emit(w.text)
                self.lines.append(Line(lid, p, lstart, pos))
                emit("\n")
        self.text = "".join(parts)
        self._starts = [w.start for w in self.words]
        self._line_by_id = {ln.line_id: ln for ln in self.lines}

    # ---- span <-> boxes -------------------------------------------------------
    def words_in(self, start: int, end: int) -> list[DocWord]:
        i = max(bisect.bisect_right(self._starts, start) - 1, 0)
        out = []
        while i < len(self.words) and self.words[i].start < end:
            if self.words[i].end > start:
                out.append(self.words[i])
            i += 1
        return out

    def span_boxes(self, start: int, end: int) -> list[dict]:
        """Boxes covering a character span: one per line, so a value that wraps onto the
        next line or the next page comes back as several boxes."""
        return merge_boxes(self.words_in(start, end))

    def line_span(self, line_ids: list[str]) -> tuple[int, int] | None:
        ls = [self._line_by_id[i] for i in line_ids if i in self._line_by_id]
        return (min(l.start for l in ls), max(l.end for l in ls)) if ls else None

    # ---- views for extractors -----------------------------------------------
    def numbered_text(self, pages: list[int] | None = None) -> str:
        """Text with a line id in front of every line - the form the LLM is shown."""
        return "\n".join(f"{ln.line_id}: {self.text[ln.start:ln.end]}" for ln in self.lines
                         if pages is None or ln.page in pages)

    def page_text(self, page: int) -> str:
        return "\n".join(self.text[ln.start:ln.end] for ln in self.lines if ln.page == page)

    @property
    def pages(self) -> list[int]:
        return [pm["page"] for pm in self.meta["pages"]]


def merge_boxes(words: list[DocWord]) -> list[dict]:
    by_line: dict[tuple, list[DocWord]] = {}
    for w in words:
        by_line.setdefault((w.page, w.line_id), []).append(w)
    return [{"page": p, "box": [round(min(w.box[0] for w in ws), 1), round(min(w.box[1] for w in ws), 1),
                                round(max(w.box[2] for w in ws), 1), round(max(w.box[3] for w in ws), 1)]}
            for (p, _), ws in by_line.items()]
