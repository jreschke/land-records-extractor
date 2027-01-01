"""Ground truth: expected values a person has verified, kept in <truth_dir>/<doc_id>.json.

The file lives outside the workspace on purpose - the workspace is a cache that
`run --force` rebuilds, the truth file is annotation work.

Each entry separates two things that are easy to conflate:
  value - the normalised answer an extractor should return   ("SEDLOCK ROBERT P SR")
  text  - what is printed on the page, character for character ("ROBERT P. SEDLOCK, SR.")
OCR engines are scored against `text`, extraction methods against `value`.
`boxes` are pixels of the original page image, so they hold for every OCR engine and run."""
from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import re
import uuid
from . import config, expected, store


def path(doc_id: str) -> Path:
    store.doc_dir(doc_id)                                   # validates the id
    return Path(config.load()["truth_dir"]) / f"{doc_id}.json"


def load(doc_id: str) -> dict:
    return store._read(path(doc_id), None) or {"doc_id": doc_id, "fields": []}


def _clean_boxes(boxes) -> list[dict]:
    out = []
    for b in boxes or []:
        x0, y0, x1, y1 = (round(float(v), 1) for v in b["box"])
        if x1 > x0 and y1 > y0:
            out.append({"page": int(b["page"]), "box": [x0, y0, x1, y1]})
    return out


def upsert(doc_id: str, entry: dict) -> dict:
    """Create or replace one verified entry. An entry that overrides an index value keeps
    `index_value` (the index's original string) so the two stay linked."""
    if not re.fullmatch(r"[a-z][a-z0-9_]*", entry.get("name", "")):
        raise ValueError("field name must be lower_snake_case")
    data = load(doc_id)
    new = {"id": entry.get("id") or uuid.uuid4().hex[:8],
           "name": entry["name"],
           "label": entry.get("label") or entry["name"].replace("_", " ").title(),
           "value": str(entry.get("value", "")).strip(),
           "text": str(entry.get("text", "")).strip(),
           "on_page": bool(entry.get("on_page", True)),
           "boxes": _clean_boxes(entry.get("boxes")) if entry.get("on_page", True) else [],
           "index_value": entry.get("index_value"),
           "origin": "index" if entry.get("index_value") is not None else "manual",
           "ocr_at_capture": entry.get("ocr_at_capture"),   # {run, text}: what OCR read when you saved it
           "updated": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if not new["value"]:
        raise ValueError("value is empty")
    keep = [f for f in data["fields"] if f["id"] != new["id"] and not (
        new["index_value"] is not None and f["name"] == new["name"] and f.get("index_value") == new["index_value"])]
    data["fields"] = keep + [new]
    meta = store.load_meta(doc_id) or {}
    data["source"] = meta.get("name")
    store._write(path(doc_id), data)
    return new


def delete(doc_id: str, entry_id: str) -> bool:
    data = load(doc_id)
    keep = [f for f in data["fields"] if f["id"] != entry_id]
    if len(keep) == len(data["fields"]):
        return False
    data["fields"] = keep
    store._write(path(doc_id), data)
    return True


def _view(t: dict) -> dict:
    return {"id": t["id"], "name": t["name"], "label": t["label"], "value": t["value"], "text": t.get("text", ""),
            "boxes": t.get("boxes", []), "located": bool(t.get("boxes")), "score": 1.0, "verified": True,
            "on_page": t.get("on_page", True), "origin": t.get("origin", "manual"), "index_value": t.get("index_value")}


def expected_for(doc, md_path: Path | None) -> list[dict]:
    """Expected values for a document: the index record as the starting point, each entry
    replaced by its verified version when one exists, plus entries you added by hand.
    Unverified index entries get a best-guess location from a fuzzy search of the OCR text."""
    fields = list(load(doc.doc_id)["fields"])
    out = []
    for e in (expected.load_index(md_path) if md_path and md_path.exists() else []):
        hit = next((t for t in fields if t["name"] == e["name"] and t.get("index_value") == e["value"]), None)
        if hit:
            fields.remove(hit)
            out.append(_view(hit))
            continue
        loc = expected.locate(doc, e["name"], e["value"]) if e["name"] != "doc_type" else \
            {"located": False, "score": 0, "boxes": [], "text": ""}
        out.append(e | loc | {"id": None, "verified": False, "on_page": True, "origin": "index",
                              "index_value": e["value"]})
    return out + [_view(t) for t in fields]
