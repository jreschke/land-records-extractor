"""Three stages. Memory stays flat because page images live on disk between stages:
  1. render   - process pool, one page per task, writes the page image to the workspace
  2. OCR      - thread pool, each thread loads one page image at a time
  3. extract  - per document, on text + word boxes only (a few KB per page)
Every stage and step is timed; see timing.py and `python -m landrec report`."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import shutil
from . import config, engines, extract, ingest, quality, router, store, timing


def find_sources(path: str | Path | None = None) -> list[Path]:
    p = Path(path or config.load()["source_dir"])
    if p.is_file():
        return [p]
    return sorted(f for f in p.iterdir() if f.suffix.lower() in ingest.SUPPORTED)


def _ingest(task):
    return task[0], ingest.ingest_page(*task)


def _record_runs(rec: timing.Recorder, doc_id: str, page: int, first: str | None = None, only: set | None = None):
    for r in store.list_runs(doc_id, page):
        if only is not None and r["run"] not in only:
            continue
        role = "" if first is None else ("first pass" if r["run"] == first else "re-OCR attempt")
        rec.step(doc_id, page, "ocr", r["run"], r["elapsed_s"], role, **r.get("timing", {}))


def _extract_stage(rec: timing.Recorder, ids: list[str], progress):
    n_pages = sum(store.load_meta(d)["n_pages"] for d in ids)
    with rec.stage("extract", n_pages):
        with ThreadPoolExecutor(max_workers=int(config.load()["concurrency"].get("llm_concurrency", 2))) as pool:
            for doc_id, res in zip(ids, pool.map(extract.run, ids)):
                for k, v in res["timing"].items():
                    rec.step(doc_id, None, "extract", k[:-2], v)
                s = res["summary"]
                progress(f"  {doc_id}: {s['match']}/{s['expected']} expected values matched"
                         + (f"  errors: {res['errors']}" if res["errors"] else ""))


def run(path: str | Path | None = None, engine: str | None = None, force: bool = False,
        progress=print) -> list[str]:
    """Process one file or every supported file in a folder. Returns the doc ids."""
    c = config.load()["concurrency"]
    sources = find_sources(path)
    todo = [s for s in sources if force or not store.load_meta(store.doc_id_for(s))]
    progress(f"{len(sources)} document(s), {len(todo)} to process")
    for s in todo:                                   # start clean so stale OCR runs do not linger
        shutil.rmtree(store.doc_dir(store.doc_id_for(s)), ignore_errors=True)
    rec = timing.Recorder("run" + (f" --engine {engine}" if engine else ""))

    # ---- stage 1: render ---------------------------------------------------
    tasks = [(str(s), n) for s in todo for n in range(1, ingest.page_count(str(s)) + 1)]
    pages: dict[str, list[dict]] = {str(s): [] for s in todo}
    if tasks:
        with rec.stage("render", len(tasks)):
            with ProcessPoolExecutor(max_workers=int(c.get("render_processes", 4))) as pool:
                for src, meta in pool.map(_ingest, tasks, chunksize=1):
                    pages[src].append(meta)
                    for k, v in meta["timing"].items():
                        rec.step(store.doc_id_for(src), meta["page"], "render", k[:-2], v)
        for src, pm in pages.items():
            doc_id = store.doc_id_for(src)
            store.save_meta(doc_id, {"doc_id": doc_id, "source": src, "name": Path(src).name,
                                     "n_pages": len(pm), "pages": sorted(pm, key=lambda m: m["page"])})

        # ---- stage 2: OCR --------------------------------------------------
        jobs = [(store.doc_id_for(src), m) for src, pm in pages.items() for m in pm]

        def ocr(job):
            doc_id, meta = job
            try:
                return doc_id, meta["page"], router.route_page(doc_id, meta, engine)
            except Exception as e:
                return doc_id, meta["page"], {"error": f"{type(e).__name__}: {e}"}

        logs: dict[str, dict] = {}
        with rec.stage("ocr", len(jobs)):
            with ThreadPoolExecutor(max_workers=int(c.get("ocr_threads", 4))) as pool:
                for doc_id, page, log in pool.map(ocr, jobs):
                    logs.setdefault(doc_id, {})[str(page)] = log
                    _record_runs(rec, doc_id, page, first=log.get("first"))
                    progress(f"  {doc_id} p{page}: {log.get('active') or log.get('error')}"
                             + (f"  (re-OCR: {', '.join(log['triggers'])})" if log.get("triggers") else ""))
        for doc_id, lg in logs.items():
            meta = store.load_meta(doc_id)
            meta["routing"] = lg
            store.save_meta(doc_id, meta)

    # ---- stage 3: extract (document-level: needs all pages) ----------------
    ids = [store.doc_id_for(s) for s in sources if store.load_meta(store.doc_id_for(s))]
    _extract_stage(rec, ids, progress)
    progress("\n" + timing.format_report(rec.finish()))
    return ids


def _page_metric(doc_id: str, m: dict, key: str) -> float:
    q = m.get("quality") or {}
    if key not in q and key == "drawing_ink":         # documents ingested before this metric existed
        from .ingest import load_image
        q[key] = quality.drawing_ink(quality._small_gray(load_image(store.doc_dir(doc_id) / m["image"])))
    return float(q.get(key, 0))


def skipped_by(doc_id: str, m: dict, engine: str) -> str | None:
    """engines.<name>.skip_when: pages matching ALL conditions are not sent to that engine
    (e.g. map / plat pages for an engine that stalls on them). Returns the reason or None."""
    cond = (config.load().get("engines", {}).get(engine, {}) or {}).get("skip_when") or {}
    if cond and all(config.compare(_page_metric(doc_id, m, k), expr) for k, expr in cond.items()):
        return ", ".join(f"{k}{expr}" for k, expr in cond.items())
    return None


def reocr(doc_id: str, pages: list[int] | None, engine: str, steps: list[str], activate: bool = True) -> list[dict]:
    """Manual re-OCR from the viewer or CLI: run `engine` with `steps` on the given pages.
    Pages excluded by engines.<name>.skip_when are skipped unless they were asked for by number.
    A page that fails comes back as {"page", "error"} and the other pages still run; an unknown or
    unavailable engine fails at once, before any page."""
    if engine not in engines.REGISTRY:
        raise KeyError(f"unknown engine {engine!r}; known: {sorted(engines.REGISTRY)}")
    ok, why = engines.REGISTRY[engine].available()
    if not ok:
        raise RuntimeError(f"engine {engine!r} is not available: {why}")
    meta = store.load_meta(doc_id)
    targets = [m for m in meta["pages"] if pages is None or m["page"] in pages]
    if pages is None:
        keep = []
        for m in targets:
            why = skipped_by(doc_id, m, engine)
            if why:
                print(f"  {engine} {doc_id} p{m['page']} skipped ({why})", flush=True)
            else:
                keep.append(m)
        targets = keep

    def one(m):
        print(f"  {engine} {doc_id} p{m['page']} ...", flush=True)
        try:
            res = router.run(doc_id, m, engine, steps)
        except Exception as e:
            return {"page": m["page"], "error": f"{type(e).__name__}: {e}"}
        if activate:
            store.set_active(doc_id, m["page"], res.run_key)
        return {"page": m["page"], "run": res.run_key, "metrics": res.metrics, "elapsed_s": round(res.elapsed_s, 2)}

    with ThreadPoolExecutor(max_workers=int(config.load()["concurrency"].get("ocr_threads", 4))) as pool:
        out = list(pool.map(one, targets))
    if activate and any("error" not in r for r in out):
        extract.run(doc_id)
    return out


def bench(engine_names: list[str], steps: list[str], doc_ids: list[str] | None = None, progress=print) -> dict:
    """Run each engine on every page of the processed documents WITHOUT changing the active
    run, so engines can be compared on time, memory and accuracy against the ground truth.
    One stage per engine, so each gets its own wall / CPU / peak-memory line."""
    ids = doc_ids or store.list_docs()
    n_pages = sum(store.load_meta(d)["n_pages"] for d in ids)
    rec = timing.Recorder(f"bench {','.join(engine_names)}" + (f" +{'+'.join(steps)}" if steps else ""))
    for name in engine_names:
        n_run = sum(1 for d in ids for m in store.load_meta(d)["pages"] if not skipped_by(d, m, name))
        if n_run < n_pages:
            progress(f"[{name}] {n_pages - n_run} of {n_pages} pages excluded by engines.{name}.skip_when")
        failed = []
        with rec.stage(f"ocr:{name}", n_run):
            for d in ids:
                for r in reocr(d, None, name, steps, activate=False):
                    if "error" in r:
                        failed.append(f"{d} p{r['page']}")
                        progress(f"  {name} {d} p{r['page']}: FAILED {r['error']}")
                    else:
                        progress(f"  {name} {d} p{r['page']}: {r['elapsed_s']} s, conf {r['metrics']['mean_conf']}")
        if failed:
            progress(f"[{name}] {len(failed)} page(s) failed: {', '.join(failed)}")
        for d in ids:
            for m in store.load_meta(d)["pages"]:
                for r in store.list_runs(d, m["page"]):
                    if r["engine"] == name and r["preprocess"] == steps:
                        rec.step(d, m["page"], f"ocr:{name}", r["run"], r["elapsed_s"], **r.get("timing", {}))
    out = rec.finish()
    progress("\n" + timing.format_report(out))
    return out
