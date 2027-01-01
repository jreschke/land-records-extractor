"""Stage 3: run the enabled extractors (timed separately), ground their candidates to boxes,
merge them, and compare with the expected values (index + verified ground truth)."""
from __future__ import annotations
from pathlib import Path
import threading
import time
from .. import config, expected, store, truth
from ..assemble import Document
from ..schema import FieldCandidate
from .base import MULTI_VALUED

_extractors_cache: list | None = None
_lock = threading.Lock()
_init_reported: set[str] = set()


def _extractors() -> list[tuple[str, object, float]]:
    """[(name, extractor, seconds it took to construct)] - built once, so a model loads once."""
    global _extractors_cache
    with _lock:
        if _extractors_cache is not None:
            return _extractors_cache
        cfg = config.load().get("extract", {})
        out = []
        for name in cfg.get("order", ["regex", "ml", "llm"]):
            o = cfg.get(name, {}) or {}
            if not o.get("enabled"):
                continue
            t = time.perf_counter()
            if name == "regex":
                from .regex_rules import RegexExtractor
                ex = RegexExtractor()
            elif name == "ml":
                from .ml_template import MlExtractor
                ex = MlExtractor(o)
            elif name == "llm" and o.get("backend") == "langextract":
                from .langextract_template import LangExtractExtractor
                ex = LangExtractExtractor(o)
            elif name == "llm":
                from .llm_template import LlmExtractor
                ex = LlmExtractor(o)
            elif name == "lift":
                from .lift_template import LiftExtractor
                ex = LiftExtractor(o)
            else:
                continue
            out.append((name, ex, time.perf_counter() - t))
        _extractors_cache = out
        return out


def _ground(doc: Document, c: FieldCandidate) -> dict:
    grounded = c.start is not None and c.end is not None
    return {"name": c.name, "value": c.value, "source": c.source, "confidence": c.confidence,
            "note": c.note, "grounded": grounded, "start": c.start, "end": c.end,
            "boxes": doc.span_boxes(c.start, c.end) if grounded else [],
            "ocr_text": doc.text[c.start:c.end] if grounded else ""}


def merge(cands: list[dict]) -> list[dict]:
    """Candidates arrive in config order. Single-valued field: the first source to answer wins.
    Multi-valued field: keep every distinct value. Replace with voting if you prefer."""
    out, seen = [], set()
    for c in cands:
        key = (c["name"], expected.norm(c["value"])) if c["name"] in MULTI_VALUED else c["name"]
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def run(doc_id: str) -> dict:
    """Extract from the active OCR. Timing is kept per step so methods can be costed separately."""
    t = time.perf_counter()
    doc = Document(doc_id)
    timing = {"assemble_s": round(time.perf_counter() - t, 3)}
    candidates, errors, usage = {}, [], {}
    for name, ex, init_s in _extractors():
        t = time.perf_counter()
        try:
            candidates[name] = [_ground(doc, c) for c in ex.extract(doc)]
        except Exception as e:                       # e.g. the LLM server is not running
            candidates[name] = []
            errors.append(f"{name}: {type(e).__name__}: {e}")
        timing[f"{name}_s"] = round(time.perf_counter() - t, 3)
        with _lock:                                   # model/rule loading is a one-off: report it once
            if name not in _init_reported:
                _init_reported.add(name)
                timing[f"{name}_init_s"] = round(init_s, 3)
        stats = getattr(ex, "pop_stats", lambda: None)()
        if stats:
            usage[name] = stats
    res = {"found": merge([c for cs in candidates.values() for c in cs]), "candidates": candidates,
           "errors": errors, "timing": timing, "usage": usage}
    return _finish(doc, res)


def recompare(doc_id: str) -> dict:
    """Redo only the comparison (after the ground truth changed). No extractor is re-run."""
    res = store.load_fields(doc_id)
    return _finish(Document(doc_id), res) if res else run(doc_id)


def _finish(doc: Document, res: dict) -> dict:
    t = time.perf_counter()
    exp = truth.expected_for(doc, Path(doc.meta["source"]).with_suffix(".md"))
    rows = expected.compare(exp, res["found"])
    n_exp = sum(expected.counted(exp))
    for r in rows:                                    # is a matching value also in the right place?
        e = exp[r["e"]] if r["e"] is not None else None
        f = res["found"][r["f"]] if r["f"] is not None else None
        r["loc"] = None
        if e and f and e["verified"] and e["boxes"] and f["boxes"]:
            r["loc"] = "ok" if expected.boxes_overlap(e["boxes"], f["boxes"]) else "off"
    by_source = {}
    for name, cands in res.get("candidates", {}).items():
        rs = [r for r in expected.compare(exp, cands) if r["status"] != "unscored"]
        n_match = sum(r["status"] == "match" for r in rs)
        n_found = sum(r["f"] is not None for r in rs)
        by_source[name] = {"found": n_found, "match": n_match,
                           "precision": round(n_match / n_found, 3) if n_found else None,
                           "recall": round(n_match / n_exp, 3) if n_exp else None,
                           "seconds": res["timing"].get(f"{name}_s")}
    res["timing"]["compare_s"] = round(time.perf_counter() - t, 3)
    res |= {"expected": exp, "comparison": rows, "by_source": by_source,
            "summary": {"match": sum(r["status"] == "match" for r in rows), "expected": n_exp,
                        "located": sum(e["located"] for e in exp), "verified": sum(e["verified"] for e in exp)}}
    store.save_fields(doc.doc_id, res)
    return res
