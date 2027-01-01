"""Stage 2: choose an engine + clean-up recipe per page from its scan metrics, run it,
and retry with other engines when the result looks poor."""
from __future__ import annotations
import time
from . import config, engines, preprocess, quality, store
from .ingest import load_image
from .schema import PageOcr, Word


def plan(metrics: dict) -> tuple[str, list[str], list[str]]:
    """Apply the routing rules to a page's metrics -> (engine, preprocess steps, rule names)."""
    r = config.load().get("routing", {})
    engine, steps, applied = r.get("default_engine", "tesseract"), [], []
    for rule in r.get("rules", []):
        if all(config.compare(float(metrics.get(k, 0)), expr) for k, expr in (rule.get("when") or {}).items()):
            applied.append(rule.get("name", "?"))
            steps += [s for s in rule.get("preprocess", []) if s not in steps]
            engine = rule.get("engine", engine)
    return engine, steps, applied


def _first_available(preferred: str) -> str:
    if preferred == "native" or engines.REGISTRY[preferred].available()[0]:
        return preferred
    for name, cls in engines.REGISTRY.items():
        if cls.local and cls.available()[0]:
            return name
    raise RuntimeError("no local OCR engine is available; install Tesseract or RapidOCR")


def run(doc_id: str, page_meta: dict, engine: str, steps: list[str] | None = None) -> PageOcr:
    """Run one engine with one recipe on one page, save the run, and return it."""
    steps = list(steps or [])
    page, w, h = page_meta["page"], page_meta["width"], page_meta["height"]
    t0 = time.perf_counter()
    timing = {}
    if engine == "native":
        raw = store._read(store.doc_dir(doc_id) / "native" / f"p{page:04d}.json", [])
        words, steps, gran = [Word(**d) for d in raw], [], "word"
    else:
        eng = engines.get(engine)                  # loads the model the first time a thread uses it
        t1 = time.perf_counter()
        img = load_image(store.doc_dir(doc_id) / page_meta["image"])
        t2 = time.perf_counter()
        img, affine = preprocess.apply(img, steps)
        t3 = time.perf_counter()
        words = preprocess.boxes_to_original(eng.ocr(img), affine, w, h)
        t4 = time.perf_counter()
        gran = eng.granularity
        timing = {"init_s": round(t1 - t0, 3), "load_s": round(t2 - t1, 3),
                  "preprocess_s": round(t3 - t2, 3), "engine_s": round(t4 - t3, 3)}
    res = PageOcr(page=page, engine=engine, preprocess=steps, width=w, height=h, words=words,
                  metrics=quality.ocr_metrics(words), elapsed_s=time.perf_counter() - t0, granularity=gran,
                  timing=timing)
    store.save_ocr(doc_id, res)
    return res


def needs_reocr(metrics: dict) -> list[str]:
    r = config.load().get("reocr", {})
    if not r.get("enabled", True):
        return []
    return [f"{k} {expr}" for k, expr in (r.get("trigger_any") or {}).items()
            if config.compare(float(metrics.get(k, 0)), expr)]


def route_page(doc_id: str, page_meta: dict, engine: str | None = None) -> dict:
    """First pass, then the re-OCR pass if a trigger fires. Marks the best run active.
    `engine` forces the first-pass engine (the routing rules still choose the clean-up)."""
    planned, steps, rules = plan(page_meta["quality"])
    first = run(doc_id, page_meta, _first_available(engine or planned),
                [] if (engine or planned) == "native" else steps)
    runs, log = [first], {"rules": rules, "first": first.run_key, "triggers": [], "tried": []}
    triggers = needs_reocr(first.metrics) if first.engine != "native" else []
    if triggers:
        log["triggers"] = triggers
        for att in config.load()["reocr"].get("attempts", []):
            name, st = att["engine"], att.get("preprocess", [])
            if (name, st) == (first.engine, first.preprocess) or not engines.REGISTRY[name].available()[0]:
                continue
            try:
                runs.append(run(doc_id, page_meta, name, st))
                log["tried"].append(runs[-1].run_key)
            except Exception as e:                      # one engine failing must not lose the page
                log["tried"].append(f"{name}: failed ({e})")
    best = pick_best(runs)
    store.set_active(doc_id, page_meta["page"], best.run_key)
    log["active"] = best.run_key
    return log


def pick_best(runs: list[PageOcr]) -> PageOcr:
    top = max(r.metrics.get("n_words", 0) for r in runs)
    return max(runs, key=lambda r: quality.score(r.metrics, top))
