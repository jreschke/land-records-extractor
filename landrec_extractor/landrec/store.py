"""On-disk workspace: workspace/<doc_id>/{meta.json, pages/, ocr/<run>/pNNNN.json, active.json, fields.json}.
Plain JSON so every intermediate result can be opened and inspected."""
from __future__ import annotations
from pathlib import Path
import json
import re
import threading
from . import config
from .schema import PageOcr

_lock = threading.Lock()


def doc_id_for(path: str | Path) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", Path(path).stem)


def doc_dir(doc_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9._-]+", doc_id) or doc_id.startswith("."):
        raise ValueError("bad doc id")
    return Path(config.load()["workspace"]) / doc_id


def _read(p: Path, default=None):
    return json.loads(p.read_text()) if p.exists() else default


def _write(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(p)


def list_docs() -> list[str]:
    ws = Path(config.load()["workspace"])
    return sorted(d.name for d in ws.iterdir() if (d / "meta.json").exists()) if ws.exists() else []


def load_meta(doc_id: str) -> dict | None:
    return _read(doc_dir(doc_id) / "meta.json")


def save_meta(doc_id: str, meta: dict) -> None:
    _write(doc_dir(doc_id) / "meta.json", meta)


def save_ocr(doc_id: str, res: PageOcr) -> None:
    _write(doc_dir(doc_id) / "ocr" / res.run_key / f"p{res.page:04d}.json", res.to_dict())


def load_ocr(doc_id: str, page: int, run: str) -> PageOcr | None:
    if not re.fullmatch(r"[A-Za-z0-9_+.-]+", run):
        raise ValueError("bad run key")
    d = _read(doc_dir(doc_id) / "ocr" / run / f"p{page:04d}.json")
    return PageOcr.from_dict(d) if d else None


def list_runs(doc_id: str, page: int) -> list[dict]:
    """Every OCR run stored for a page, without the words."""
    out = []
    base = doc_dir(doc_id) / "ocr"
    for d in sorted(base.iterdir()) if base.exists() else []:
        r = _read(d / f"p{page:04d}.json")
        if r:
            out.append({k: r[k] for k in ("run", "engine", "preprocess", "metrics", "elapsed_s", "granularity")}
                       | {"n_words": len(r["words"]), "timing": r.get("timing", {})})
    return out


def all_runs(doc_id: str) -> dict[str, dict[int, PageOcr]]:
    """{run key: {page: PageOcr}} for every run stored for a document."""
    out: dict[str, dict[int, PageOcr]] = {}
    base = doc_dir(doc_id) / "ocr"
    for d in sorted(base.iterdir()) if base.exists() else []:
        for f in sorted(d.glob("p*.json")):
            res = PageOcr.from_dict(_read(f))
            out.setdefault(res.run_key, {})[res.page] = res
    return out


def get_active(doc_id: str) -> dict[str, str]:
    return _read(doc_dir(doc_id) / "active.json", {})


def set_active(doc_id: str, page: int, run: str) -> None:
    with _lock:
        a = get_active(doc_id)
        a[str(page)] = run
        _write(doc_dir(doc_id) / "active.json", a)


def save_fields(doc_id: str, fields: dict) -> None:
    _write(doc_dir(doc_id) / "fields.json", fields)


def load_fields(doc_id: str) -> dict | None:
    return _read(doc_dir(doc_id) / "fields.json")
