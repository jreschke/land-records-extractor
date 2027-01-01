"""Expected values = the county's own index record (the .md file beside each PDF).
They are loaded, then *located* in the OCR text so the viewer can show where each one sits.
Locating is a heuristic (fuzzy token search), not ground-truth annotation: an expected
value that is 'not located' may be abbreviated in the index, handwritten, or badly OCR'd."""
from __future__ import annotations
from datetime import date
from pathlib import Path
import json
import re
import yaml
from rapidfuzz import fuzz, process
from .assemble import Document, merge_boxes

SINGLE = ("doc_type", "instrument_number", "recorded_date", "book_page", "consideration",
          "town", "block", "lot", "return_to")
MULTI = ("direct_party", "indirect_party", "property_address")


def load_index(md_path: str | Path) -> list[dict]:
    """Parse an index .md into [{name, label, value}]. Adapt this if your index format changes."""
    text = Path(md_path).read_text()
    fm = yaml.safe_load(text.split("---")[1]) if text.startswith("---") else {}
    m = re.search(r"## Raw index record\s+```json\s+(.*?)```", text, re.S)
    raw = json.loads(m.group(1)) if m else {}
    out = []

    def add(name, value, label=None):
        if value not in (None, "", 0, "0"):
            out.append({"name": name, "label": label or name.replace("_", " ").title(), "value": str(value).strip()})

    add("doc_type", fm.get("doc_type"))
    add("instrument_number", fm.get("instrument_number"))
    add("recorded_date", fm.get("recorded_date"))
    if fm.get("book") and fm.get("page"):
        add("book_page", f"{fm['book']}/{fm['page']}", "Book / Page")
    add("consideration", fm.get("consideration"))
    add("town", fm.get("town"))
    add("block", fm.get("block"))
    add("lot", fm.get("lot"))
    add("return_to", raw.get("ret_name"))
    for p in raw.get("direct_parties", []):
        add("direct_party", p, fm.get("direct_party_label", "Direct party"))
    for p in raw.get("reverse_parties", []):
        add("indirect_party", p, fm.get("indirect_party_label", "Indirect party"))
    add("property_address", raw.get("legal_1"), "Property address")
    return out


def norm(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())


def variants(name: str, value: str) -> tuple[list[str], float]:
    """Ways an index value may be written on the page, and the share of tokens that must be found."""
    if name == "consideration":
        n = int(float(value))
        if n < 100:                      # nominal "$1.00" considerations are too short to locate reliably
            return [], 1.0
        return [f"{n:,}.00", f"{n:,}", str(n)], 1.0
    if name == "recorded_date":
        d = date.fromisoformat(value)
        mon = d.strftime("%b").upper()
        return [f"{mon}/{d.day:02d}/{d.year}", f"{d.month:02d}/{d.day:02d}/{d.year}", f"{d.month}/{d.day}/{d.year}",
                f"{d.month:02d}-{d.day:02d}-{d.year}", f"{d.strftime('%B')} {d.day} {d.year}",
                f"{d.month}/{d.day}/{d.year % 100:02d}", f"{d.month}-{d.day}-{d.year % 100:02d}"], 1.0
    if name == "book_page":
        b, p = value.split("/")
        return [f"{b} {p}", f"{b} {int(p):04d}", f"BOOK {b} PAGE {p}", f"BK {b} PG {p}"], 1.0
    if name in ("block", "lot"):
        return [f"{name} {value}", f"{name} NO {value}"], 1.0
    if name == "instrument_number":
        return [value], 1.0
    return [value], 0.65


CONTEXT = {"BLOCK", "LOT", "NO", "BOOK", "PAGE", "BK", "PG"}      # label words used to find a value, not part of it
CONTEXT_FIELDS = {"block", "lot", "book_page"}


def _matches(tok: str, words: list[str]) -> list[int]:
    if len(tok) <= 3:                                   # initials, short numbers: exact only
        hits = [i for i, w in enumerate(words) if w == tok]
        if tok.isdigit() and len(tok) == 3:
            hits += [i for i, w in enumerate(words) if w != tok and w.isdigit() and w.lstrip("0") == tok]
        return hits
    hits = {i for _, _, i in process.extract(tok, words, scorer=fuzz.ratio, score_cutoff=85, limit=None)}
    if tok.isdigit():                                   # "5247" inside "DB5247"
        hits |= {i for i, w in enumerate(words) if tok in w and len(w) <= len(tok) + 3}
    return sorted(hits)


def locate(doc: Document, name: str, value: str) -> dict:
    """Find where an expected value appears in the OCR text. Tokens may be in any order
    (the index says 'SEDLOCK ROBERT P SR', the deed says 'ROBERT P. SEDLOCK, SR.')."""
    words = getattr(doc, "_norm_words", None)
    if words is None:
        words = doc._norm_words = [norm(w.text) for w in doc.words]
    forms, need = variants(name, value)
    best = {"located": False, "score": 0.0, "boxes": [], "text": ""}
    for form in forms:
        toks = [t for t in (norm(t) for t in form.split()) if t]
        if not toks:
            continue
        hits = [_matches(t, words) for t in toks]
        anchors = min((h for h in hits if h), key=len, default=[])
        reach = len(toks) + 4
        for a in anchors:
            chosen = []
            for h in hits:
                near = [i for i in h if abs(i - a) <= reach and i not in chosen]
                if near:
                    chosen.append(min(near, key=lambda i: abs(i - a)))
            sc = len(chosen) / len(toks)
            if sc > best["score"]:
                keep = sorted(i for i in chosen if words[i] not in CONTEXT or name not in CONTEXT_FIELDS) or sorted(chosen)
                if keep[-1] - keep[0] + 1 <= len(keep) + 3:     # close together: take the run of words between them
                    keep = list(range(keep[0], keep[-1] + 1))    # so "A & L CUSTOM HOMES, INC." keeps its "&"
                ws = [doc.words[i] for i in keep]
                best = {"located": sc >= need, "score": round(sc, 2), "boxes": merge_boxes(ws),
                        "text": " ".join(w.text for w in ws)}
        if best["located"] and best["score"] == 1.0:
            break
    if not best["located"]:
        best["boxes"] = []
    return best


def same(name: str, a: str, b: str) -> bool:
    """Do an expected and a found value agree, allowing formatting and small OCR differences?"""
    if name == "consideration":
        try:
            return round(float(re.sub(r"[^\d.]", "", a))) == round(float(re.sub(r"[^\d.]", "", b)))
        except ValueError:
            return False
    if name == "book_page":
        return [x.lstrip("0") for x in re.findall(r"\d+", a)] == [x.lstrip("0") for x in re.findall(r"\d+", b)]
    if name in ("instrument_number", "recorded_date", "block", "lot", "doc_type"):
        return norm(a) == norm(b)
    return fuzz.token_set_ratio(a.upper(), b.upper()) >= 88


def boxes_overlap(a: list[dict], b: list[dict]) -> bool:
    """Do two sets of page boxes cover the same place? True when any pair on the same page
    overlaps by at least half of the smaller box."""
    for x in a:
        for y in b:
            if x["page"] != y["page"]:
                continue
            (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = x["box"], y["box"]
            iw, ih = min(ax1, bx1) - max(ax0, bx0), min(ay1, by1) - max(ay0, by0)
            if iw > 0 and ih > 0:
                small = min((ax1 - ax0) * (ay1 - ay0), (bx1 - bx0) * (by1 - by0))
                if small > 0 and iw * ih / small >= 0.5:
                    return True
    return False


ADDRESS = re.compile(r"^\d+[A-Z]?(-\d+)?\s+\S.*[A-Z]{2}|\b(ST|STREET|AVE|AVENUE|RD|ROAD|DR|DRIVE|LN|LANE|CT|COURT|PL|PLACE|"
                     r"BLVD|BOULEVARD|HWY|HIGHWAY|RTE|RT|ROUTE|WAY|TER|TERRACE|CIR|CIRCLE)\b", re.I)


def scored(name: str, value: str) -> bool:
    """The index also files references (OR 10472-0279, TS 64-10, LN BK 73/378) and notes (NO ADDRESS,
    NO COPY SENT) as the property address; only a real address is scored."""
    return name != "property_address" or bool(
        ADDRESS.search(value) and not re.match(r"NO\b|(OR|TS)\b.*\d|LN BK", value, re.I))


# Fields that, when nobody verified them on a document where other values were verified, are taken
# as not printed in the text, so they do not count in the accuracy stats (see "Scoring" in README).
NOT_IN_TEXT_IF_UNVERIFIED = ("direct_party", "indirect_party", "property_address", "return_to")


def counted(expected: list[dict]) -> list[bool]:
    """Which expected values count in the accuracy stats. Not counted: a property address that is
    not an address, and, on a document with at least one verified value, an unverified party,
    property address or return-to (it was checked and not found on the page)."""
    any_verified = any(e.get("verified") for e in expected)
    return [scored(e["name"], e["value"]) and not (
        any_verified and e.get("verified") is False and e["name"] in NOT_IN_TEXT_IF_UNVERIFIED)
        for e in expected]


def compare(expected: list[dict], found: list[dict]) -> list[dict]:
    """One row per expected value (match / mismatch / missing) plus 'extra' rows for found
    values the index has no counterpart for. Rows that must not count are 'unscored': values that
    `counted` leaves out, and the addresses found on a document where no real address is expected.
    A found value equal to an unverified value that is not counted is shown on that unscored row,
    so it is neither a match nor an extra."""
    out: dict[int, dict] = {}
    used: set[int] = set()
    count = counted(expected)
    addr = [scored(e["name"], e["value"]) for e in expected if e["name"] == "property_address"]
    no_address = bool(addr) and not any(addr)
    for ei, e in enumerate(expected):
        if not count[ei]:
            continue
        cands = [(fi, f) for fi, f in enumerate(found) if f["name"] == e["name"] and fi not in used]
        hit = next(((fi, f) for fi, f in cands if same(e["name"], e["value"], f["value"])), None)
        if hit:
            used.add(hit[0])
            out[ei] = {"name": e["name"], "label": e["label"], "expected": e["value"], "found": hit[1]["value"],
                       "status": "match", "e": ei, "f": hit[0]}
        elif cands and e["name"] in SINGLE:
            fi, f = cands[0]
            used.add(fi)
            out[ei] = {"name": e["name"], "label": e["label"], "expected": e["value"], "found": f["value"],
                       "status": "mismatch", "e": ei, "f": fi}
        else:
            out[ei] = {"name": e["name"], "label": e["label"], "expected": e["value"], "found": None,
                       "status": "missing", "e": ei, "f": None}
    for ei, e in enumerate(expected):                 # after the counted values, so they choose first
        if count[ei]:
            continue
        hit = None
        if scored(e["name"], e["value"]):             # an unverified value: take a found value equal to it
            hit = next(((fi, f) for fi, f in enumerate(found) if fi not in used and f["name"] == e["name"]
                        and same(e["name"], e["value"], f["value"])), None)
        if hit:
            used.add(hit[0])
        out[ei] = {"name": e["name"], "label": e["label"], "expected": e["value"], "found": hit[1]["value"] if hit else None,
                   "status": "unscored", "e": ei, "f": hit[0] if hit else None}
    rows = [out[ei] for ei in range(len(expected))]
    for fi, f in enumerate(found):
        if fi not in used:
            rows.append({"name": f["name"], "label": f["name"].replace("_", " ").title(), "expected": None,
                         "found": f["value"], "status": "unscored" if no_address and f["name"] == "property_address" else "extra", "e": None, "f": fi})
    return rows
