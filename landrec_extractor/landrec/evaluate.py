"""Score OCR runs against verified text. For every verified entry, read what each stored
run has inside the entry's boxes and compare it with the entry's `text`.
CER = edit distance / length of the true text (0 is perfect).
`text_cer` ignores location: the best-matching stretch of the page text instead of the boxed words.
Engines with only block / line boxes (Docling, MinerU, Paddle) interpolate word positions, so
`cer` mixes reading errors with placement errors for them; `text_cer` is reading alone."""
from __future__ import annotations
import re
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein
from . import store, truth
from .schema import PageOcr


def read_region(ocr: PageOcr, box: list[float], pad: float = 6) -> str:
    """Words of a run whose centre lies inside a box, in reading order."""
    x0, y0, x1, y1 = box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad
    return " ".join(w.text for w in ocr.words
                    if x0 <= (w.x0 + w.x1) / 2 <= x1 and y0 <= (w.y0 + w.y1) / 2 <= y1)


def best_match(want: str, text: str) -> str:
    """The stretch of `text` most like `want`.
    shortcut: partial_ratio alignment, close to but not always the minimum-edit substring."""
    if not want or not text:
        return ""
    a = fuzz.partial_ratio_alignment(want, text)
    return text[a.dest_start:a.dest_end]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def ocr_accuracy(doc_id: str) -> list[dict]:
    """One row per OCR run (plus '(active)', the mix currently in use), best first."""
    entries = [t for t in truth.load(doc_id)["fields"] if t.get("on_page", True) and t.get("text") and t.get("boxes")]
    runs = dict(store.all_runs(doc_id))
    active = store.get_active(doc_id)
    mix = {int(p): runs[r][int(p)] for p, r in active.items() if r in runs and int(p) in runs[r]}
    if mix:
        runs["(active)"] = mix
    rows = []
    for key, pages in runs.items():
        dist = chars = exact = tdist = 0
        details = []
        for t in entries:
            if not all(b["page"] in pages for b in t["boxes"]):
                continue                       # this run does not cover every page the entry sits on
            read = _norm(" ".join(read_region(pages[b["page"]], b["box"]) for b in t["boxes"]))
            want = _norm(t["text"])
            d = Levenshtein.distance(read, want)
            page_text = _norm(" ".join(w.text for b in {b["page"] for b in t["boxes"]} for w in pages[b].words))
            td = Levenshtein.distance(best_match(want, page_text), want)
            dist, chars, exact, tdist = dist + d, chars + len(want), exact + (d == 0), tdist + td
            details.append({"name": t["name"], "truth": want, "read": read, "cer": round(d / max(len(want), 1), 3),
                            "text_cer": round(td / max(len(want), 1), 3)})
        if details:
            rows.append({"run": key, "fields": len(details), "exact": exact, "chars": chars, "errors": dist,
                         "text_errors": tdist, "cer": round(dist / max(chars, 1), 4),
                         "text_cer": round(tdist / max(chars, 1), 4), "details": details})
    return sorted(rows, key=lambda r: (r["run"] != "(active)", r["cer"]))


def combine(per_doc: list[list[dict]]) -> list[dict]:
    """Pool accuracy rows from several documents by run key."""
    agg: dict[str, dict] = {}
    for rows in per_doc:
        for r in rows:
            a = agg.setdefault(r["run"], {"run": r["run"], "docs": 0, "fields": 0, "exact": 0, "chars": 0, "errors": 0, "text_errors": 0})
            a["docs"] += 1
            for k in ("fields", "exact", "chars", "errors", "text_errors"):
                a[k] += r[k]
    for a in agg.values():
        a["cer"] = round(a["errors"] / max(a["chars"], 1), 4)
        a["text_cer"] = round(a["text_errors"] / max(a["chars"], 1), 4)
    return sorted(agg.values(), key=lambda r: (r["run"] != "(active)", r["cer"]))
