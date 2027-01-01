"""The shared data contract. Every engine and every extractor speaks these types."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict


@dataclass
class Word:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    conf: float = 1.0      # 0..1
    line: int = 0          # line index within the page (reading order)
    block: int = 0
    approx: bool = False   # True when the box was interpolated from a line/block box

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("x0", "y0", "x1", "y1"):
            d[k] = round(d[k], 1)
        d["conf"] = round(d["conf"], 3)
        return d


@dataclass
class PageOcr:
    page: int              # 1-based
    engine: str
    preprocess: list[str]
    width: int             # pixel size of the cached page image the boxes refer to
    height: int
    words: list[Word]
    metrics: dict = field(default_factory=dict)
    elapsed_s: float = 0.0
    granularity: str = "word"   # word | line | block: what the engine natively returns
    timing: dict = field(default_factory=dict)   # seconds: init_s, load_s, preprocess_s, engine_s

    @property
    def run_key(self) -> str:
        return run_key(self.engine, self.preprocess)

    def to_dict(self) -> dict:
        return {"page": self.page, "engine": self.engine, "preprocess": self.preprocess,
                "run": self.run_key, "width": self.width, "height": self.height,
                "metrics": self.metrics, "elapsed_s": round(self.elapsed_s, 2),
                "granularity": self.granularity, "timing": self.timing, "words": [w.to_dict() for w in self.words]}

    @classmethod
    def from_dict(cls, d: dict) -> "PageOcr":
        return cls(page=d["page"], engine=d["engine"], preprocess=d["preprocess"],
                   width=d["width"], height=d["height"],
                   words=[Word(**w) for w in d["words"]], metrics=d.get("metrics", {}),
                   elapsed_s=d.get("elapsed_s", 0.0), granularity=d.get("granularity", "word"), timing=d.get("timing", {}))


def run_key(engine: str, preprocess: list[str] | None) -> str:
    return "+".join([engine, *(preprocess or [])])


@dataclass
class FieldCandidate:
    """One extracted value. `start`/`end` index into Document.text; that is all an
    extractor has to supply for the value to be drawn on the page."""
    name: str
    value: str
    start: int | None = None
    end: int | None = None
    source: str = "regex"      # regex | ml | llm
    confidence: float = 1.0
    note: str = ""
