from __future__ import annotations
import argparse
import json
import sys


def _accuracy_tables() -> str:
    from . import evaluate, store
    docs = store.list_docs()
    L = []
    acc = evaluate.combine([evaluate.ocr_accuracy(d) for d in docs])
    L.append("OCR accuracy on verified text (all documents; CER = character error rate, lower is better)")
    L.append("    CER = words inside the verified boxes; text CER = best match anywhere on the page (location ignored)")
    if acc:
        L.append(f"    {'run':<44}{'docs':>5}{'fields':>8}{'exact':>7}{'CER':>8}{'text CER':>10}")
        L += [f"    {a['run']:<44}{a['docs']:>5}{a['fields']:>8}{a['exact']:>7}{a['cer'] * 100:>7.1f}%{a['text_cer'] * 100:>9.1f}%" for a in acc]
    else:
        L.append("    no verified text yet - mark expected values in the viewer first")
    agg: dict[str, dict] = {}
    n_exp = 0
    for d in docs:
        f = store.load_fields(d) or {}
        n_exp += f.get("summary", {}).get("expected", 0)
        for name, s in f.get("by_source", {}).items():
            a = agg.setdefault(name, {"found": 0, "match": 0, "seconds": 0.0})
            a["found"] += s["found"]
            a["match"] += s["match"]
            a["seconds"] += s.get("seconds") or 0
    L += ["", f"Extraction by method (all documents, {n_exp} expected values)"]
    if agg:
        L.append(f"    {'method':<10}{'found':>7}{'correct':>9}{'precision':>11}{'recall':>8}{'seconds':>10}")
        for name, a in agg.items():
            prec = f"{a['match'] / a['found'] * 100:.0f}%" if a["found"] else "-"
            rec = f"{a['match'] / n_exp * 100:.0f}%" if n_exp else "-"
            L.append(f"    {name:<10}{a['found']:>7}{a['match']:>9}{prec:>11}{rec:>8}{a['seconds']:>10.2f}")
    else:
        L.append("    nothing extracted yet")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="landrec", description="Land-records OCR + extraction POC")
    ap.add_argument("--config", help="path to config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="render, OCR and extract a file or folder")
    r.add_argument("path", nargs="?", help="file or folder (default: source_dir from config)")
    r.add_argument("--engine", help="force the first-pass engine instead of the routing rules")
    r.add_argument("--force", action="store_true", help="reprocess documents already in the workspace")
    o = sub.add_parser("reocr", help="re-OCR a processed document with a chosen engine and clean-up")
    o.add_argument("doc_id")
    o.add_argument("--engine", required=True)
    o.add_argument("--pages", help="e.g. 1,3 (default: all)")
    o.add_argument("--preprocess", default="", help="comma list: remove_color,deskew,denoise,binarize,upscale,contrast")
    b = sub.add_parser("bench", help="run engines on every processed page without changing the active run")
    b.add_argument("--engines", required=True, help="comma list, e.g. tesseract,rapidocr")
    b.add_argument("--preprocess", default="", help="clean-up steps applied for every engine")
    b.add_argument("doc_id", nargs="?")
    x = sub.add_parser("extract", help="re-run only the regex / ML / LLM stage (after editing the templates)")
    x.add_argument("doc_id", nargs="?")
    p = sub.add_parser("report", help="timing of the latest run, plus accuracy against the ground truth")
    p.add_argument("--pages", type=int, help="project the latest run's timing to this many pages")
    sub.add_parser("engines", help="list OCR engines and whether each is installed")
    s = sub.add_parser("serve", help="start the document viewer")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args(argv)

    from . import config
    config.load(a.config)
    if a.cmd == "run":
        from . import pipeline
        pipeline.run(a.path, a.engine, a.force)
    elif a.cmd == "reocr":
        from . import pipeline
        pages = [int(p) for p in a.pages.split(",")] if a.pages else None
        steps = [s for s in a.preprocess.split(",") if s]
        print(json.dumps(pipeline.reocr(a.doc_id, pages, a.engine, steps), indent=1))
    elif a.cmd == "bench":
        from . import pipeline
        pipeline.bench([e for e in a.engines.split(",") if e], [s for s in a.preprocess.split(",") if s],
                       [a.doc_id] if a.doc_id else None)
        print("\n" + _accuracy_tables())
    elif a.cmd == "extract":
        from . import pipeline, store, timing
        ids = [a.doc_id] if a.doc_id else store.list_docs()
        rec = timing.Recorder("extract")
        pipeline._extract_stage(rec, ids, print)
        print("\n" + timing.format_report(rec.finish()))
    elif a.cmd == "report":
        from . import timing
        rec = timing.latest()
        print(timing.format_report(rec, a.pages) if rec else "No run recorded yet: python -m landrec run")
        print("\n" + _accuracy_tables())
    elif a.cmd == "engines":
        from . import engines
        for e in engines.describe():
            print(f"{e['name']:<10} {'ready' if e['available'] else 'missing':<8} {e['granularity']:<6} {e['reason']}")
    elif a.cmd == "serve":
        import uvicorn
        print(f"Viewer: http://{a.host}:{a.port}")
        uvicorn.run("landrec.server:app", host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    sys.exit(main())
