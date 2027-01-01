"""Local viewer API. Everything is read from the workspace; re-OCR and re-extract write to it."""
from __future__ import annotations
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
from . import config, engines, evaluate, extract, pipeline, preprocess, store, timing, truth
from .extract.base import FIELDS

app = FastAPI(title="Land records extraction viewer")
WEB = Path(__file__).parent / "web"


def _meta(doc_id: str) -> dict:
    try:
        meta = store.load_meta(doc_id)
    except ValueError:
        meta = None
    if not meta:
        raise HTTPException(404, "unknown document")
    return meta


@app.get("/", response_class=HTMLResponse)
def index():
    return (WEB / "index.html").read_text()


@app.get("/api/engines")
def api_engines():
    return {"engines": engines.describe(), "preprocess": sorted(preprocess.STEPS), "fields": FIELDS,
            "truth_dir": config.load()["truth_dir"],
            "llm": config.load().get("extract", {}).get("llm", {})}


@app.get("/api/docs")
def api_docs():
    out = []
    for d in store.list_docs():
        meta, f = store.load_meta(d), store.load_fields(d) or {}
        out.append({"doc_id": d, "name": meta["name"], "n_pages": meta["n_pages"], "summary": f.get("summary")})
    return out


@app.get("/api/docs/{doc_id}")
def api_doc(doc_id: str):
    meta = _meta(doc_id)
    active = store.get_active(doc_id)
    for pm in meta["pages"]:
        pm["runs"] = store.list_runs(doc_id, pm["page"])
        pm["active"] = active.get(str(pm["page"]))
    return meta


@app.get("/api/docs/{doc_id}/pages/{page}/image")
def api_image(doc_id: str, page: int):
    meta = _meta(doc_id)
    pm = next((p for p in meta["pages"] if p["page"] == page), None)
    if not pm:
        raise HTTPException(404, "no such page")
    return FileResponse(store.doc_dir(doc_id) / pm["image"])


@app.get("/api/docs/{doc_id}/pages/{page}/ocr")
def api_ocr(doc_id: str, page: int, run: str | None = None):
    _meta(doc_id)
    run = run or store.get_active(doc_id).get(str(page))
    try:
        res = store.load_ocr(doc_id, page, run) if run else None
    except ValueError:
        res = None
    if not res:
        raise HTTPException(404, "no OCR run for this page")
    return res.to_dict()


@app.get("/api/docs/{doc_id}/fields")
def api_fields(doc_id: str):
    _meta(doc_id)
    return store.load_fields(doc_id) or extract.run(doc_id)


class ReocrRequest(BaseModel):
    engine: str
    preprocess: list[str] = []
    pages: list[int] | None = None       # None = every page
    activate: bool = True


@app.post("/api/docs/{doc_id}/reocr")
def api_reocr(doc_id: str, req: ReocrRequest):
    _meta(doc_id)
    try:
        runs = pipeline.reocr(doc_id, req.pages, req.engine, req.preprocess, req.activate)
    except (KeyError, RuntimeError, ValueError) as e:
        raise HTTPException(400, str(e))
    if runs and all("error" in r for r in runs):
        raise HTTPException(400, runs[0]["error"])
    return {"runs": runs}


class ActivateRequest(BaseModel):
    page: int
    run: str


@app.post("/api/docs/{doc_id}/activate")
def api_activate(doc_id: str, req: ActivateRequest):
    _meta(doc_id)
    if not store.load_ocr(doc_id, req.page, req.run):
        raise HTTPException(404, "no such run")
    store.set_active(doc_id, req.page, req.run)
    return extract.run(doc_id)["summary"]


@app.post("/api/docs/{doc_id}/extract")
def api_extract(doc_id: str):
    _meta(doc_id)
    return extract.run(doc_id)


# ---- ground truth ------------------------------------------------------------
class TruthRequest(BaseModel):
    id: str | None = None             # existing verified entry to replace
    name: str
    label: str | None = None
    value: str                        # normalised value extractors are scored against
    text: str = ""                    # verbatim text on the page; OCR engines are scored against it
    boxes: list[dict] = []            # [{page, box: [x0, y0, x1, y1]}] in page-image pixels
    index_value: str | None = None    # set when this entry verifies / corrects an index value
    on_page: bool = True
    ocr_at_capture: dict | None = None


@app.post("/api/docs/{doc_id}/truth")
def api_truth_save(doc_id: str, req: TruthRequest):
    _meta(doc_id)
    try:
        truth.upsert(doc_id, req.model_dump())
    except (ValueError, KeyError, TypeError) as e:
        raise HTTPException(400, str(e))
    return extract.recompare(doc_id)          # comparison only; extractors are not re-run


@app.delete("/api/docs/{doc_id}/truth/{entry_id}")
def api_truth_delete(doc_id: str, entry_id: str):
    _meta(doc_id)
    if not truth.delete(doc_id, entry_id):
        raise HTTPException(404, "no such entry")
    return extract.recompare(doc_id)


# ---- report ------------------------------------------------------------------
@app.get("/api/docs/{doc_id}/report")
def api_report(doc_id: str):
    meta = _meta(doc_id)
    f = store.load_fields(doc_id) or {}
    active = store.get_active(doc_id)
    runs: dict[str, dict] = {}
    for pm in meta["pages"]:
        for r in store.list_runs(doc_id, pm["page"]):
            a = runs.setdefault(r["run"], {"run": r["run"], "pages": 0, "seconds": 0.0, "engine_s": 0.0,
                                           "preprocess_s": 0.0, "active_pages": 0})
            a["pages"] += 1
            a["seconds"] += r["elapsed_s"]
            a["engine_s"] += r.get("timing", {}).get("engine_s", 0)
            a["preprocess_s"] += r.get("timing", {}).get("preprocess_s", 0)
            a["active_pages"] += active.get(str(pm["page"])) == r["run"]
    last = timing.latest()
    return {"ocr_accuracy": [{k: v for k, v in r.items() if k != "details"} | {"details": r["details"]}
                             for r in evaluate.ocr_accuracy(doc_id)],
            "by_source": f.get("by_source", {}), "extract_timing": f.get("timing", {}), "usage": f.get("usage", {}),
            "render": {"render_s": round(sum(p.get("timing", {}).get("render_s", 0) for p in meta["pages"]), 3),
                       "metrics_s": round(sum(p.get("timing", {}).get("metrics_s", 0) for p in meta["pages"]), 3)},
            "ocr_runs": sorted(runs.values(), key=lambda r: -r["active_pages"]),
            "truth_file": str(truth.path(doc_id)),
            "last_run": last and {"started": last["started"], "command": last["command"], "machine": last["machine"],
                                  "concurrency": last["concurrency"],
                                  "stages": {k: {x: v[x] for x in ("pages", "wall_s", "cpu_s", "peak_rss_mb", "s_per_page")}
                                             for k, v in last["stages"].items()}}}
