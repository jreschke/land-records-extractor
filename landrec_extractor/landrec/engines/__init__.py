"""Engine registry. `native` is a pseudo-engine: the text layer of a born-digital PDF."""
from __future__ import annotations
import threading
from .. import config
from .base import OcrEngine
from .tesseract import TesseractEngine
from .rapidocr_engine import RapidOcrEngine
from .paddle import PaddleOcrEngine, PaddleMobileEngine
from .docling_engine import DoclingEngine
from .mineru_engine import MinerUEngine
from .cloud import CloudOcrEngine

REGISTRY: dict[str, type[OcrEngine]] = {c.name: c for c in (
    TesseractEngine, RapidOcrEngine, PaddleOcrEngine, PaddleMobileEngine, DoclingEngine, MinerUEngine, CloudOcrEngine)}

# How each engine runs unless engines.<name>.mode says otherwise:
#   thread  - one instance per OCR thread (cheap models: Tesseract, RapidOCR)
#   shared  - one instance, calls take turns (engine is not thread-safe but uses several cores itself)
#   process - N worker processes, each holding the model (heavy models: PaddleOCR, Docling)
DEFAULT_MODE = {"tesseract": "thread", "rapidocr": "thread", "cloud": "shared",
                "paddleocr": "process", "paddle_mobile": "process", "docling": "process", "mineru": "shared"}

_local = threading.local()
_shared: dict[str, OcrEngine] = {}
_shared_lock = threading.Lock()


def describe() -> list[dict]:
    out = []
    for name, cls in REGISTRY.items():
        ok, why = cls.available()
        out.append({"name": name, "available": ok, "reason": why, "granularity": cls.granularity,
                    "local": cls.local})
    return out


def get(name: str) -> OcrEngine:
    """An engine instance for the calling thread (models are loaded once per thread and reused)."""
    if name not in REGISTRY:
        raise KeyError(f"unknown engine {name!r}; known: {sorted(REGISTRY)}")
    cls = REGISTRY[name]
    ok, why = cls.available()
    if not ok:
        raise RuntimeError(f"engine {name!r} is not available: {why}")
    opts = config.load().get("engines", {}).get(name, {}) or {}
    mode = opts.get("mode", DEFAULT_MODE.get(name, "thread"))
    if cls.process_only and mode != "process":
        print(f"[landrec] {name}: mode '{mode}' ignored - it must run in worker processes", flush=True)
        mode = "process"
    if cls.thread_safe or mode in ("shared", "process"):
        with _shared_lock:
            if name not in _shared:
                if mode == "process":
                    from .pool import PooledEngine
                    _shared[name] = PooledEngine(cls, opts)
                elif cls.thread_safe:
                    _shared[name] = cls(opts)
                else:
                    from .pool import LockedEngine
                    _shared[name] = LockedEngine(cls(opts))
            return _shared[name]
    cache = _local.__dict__.setdefault("engines", {})
    if name not in cache:
        cache[name] = cls(opts)
    return cache[name]
