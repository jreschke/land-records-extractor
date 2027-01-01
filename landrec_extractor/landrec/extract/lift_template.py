"""datalab-to/lift (9B vision model) served by vLLM; client is `pip install lift-pdf`.
Start the server first: scripts/serve_lift.sh (vllm-metal on Apple Silicon).
lift reads the source PDF/image itself (not our OCR) and returns schema JSON with no spans.
Each value comes with `as_printed`; we find that in doc.text (fuzzy) to get offsets -> boxes.
Unfound values are kept and flagged UNGROUNDED. The doc type is picked by the same lift server
from the OCR text. Weights licence: modified OpenRAIL-M (research/personal use)."""
from __future__ import annotations
import os
import re
import threading
from rapidfuzz import fuzz
from ..assemble import Document
from ..schema import FieldCandidate
from .base import Extractor, FIELDS, MULTI_VALUED, roles
from .llm_template import classify

# Made-up numbers: a real document's values here would leak the answer into the prompt.
STAMP = (". Read it only from the county clerk's recording stamp printed at the top or margin of page 1, e.g. "
         "'INSTR # 2010012345 OR BK 15001 PG 234 RECORDED 04/12/2010' (instrument 2010012345, book/page 15001/234, "
         "recorded 2010-04-12) or the 1990s line 'DB5001 0234 REC APR/12/1994 10:15AM 054321' (instrument 054321, "
         "book/page 5001/234, recorded 1994-04-12). Not the signing date and not the book, page or number of an earlier "
         "recorded document the text refers to; null when the stamp is not readable")
# The stamp is explained once: repeating it on all three fields made lift cut a 23-party list to 4.
HINTS = {"instrument_number": STAMP,
         "book_page": " from the same recording stamp as instrument_number, not of an earlier document",
         "recorded_date": " from the same recording stamp, not the signing date",
         "consideration": "; sale price, loan amount, or total lien / tax balance. Not fees",
         "town": ", without Township/Borough",
         "block": ", including decimals, e.g. 512.07", "lot": ", including decimals, e.g. 7.01",
         "return_to": ": the name after 'Record and return to', 'Return to' or 'Send acknowledgment to'; a person or "
                      "firm only, no address. 'Prepared by' is not return_to",
         "property_address": " that the document concerns: house number and street only, no town or state. Not the mailing "
                             "address of a party, lender or attorney"}
NAME = ". value: LAST FIRST MIDDLE in capitals without punctuation; company names in capitals"
# The county index abbreviates; lift copies what is printed, so this is done in code.
ABBREV = {"CORPORATION": "CORP", "COMPANY": "CO", "INCORPORATED": "INC", "NATIONAL ASSOCIATION": "NA",
          "LIMITED LIABILITY CO": "LLC"}


def normalise(name: str, value: str) -> str:
    """Printed form -> the form the county index uses, for parties and return_to."""
    if not (name.endswith("_party") or name == "return_to"):
        return value
    v = re.sub(r"[.,]", "", value.upper()).strip()
    for long, short in ABBREV.items():
        v = re.sub(rf"\b{long}\b", short, v)
    return v


def _item(desc: str) -> dict:
    return {"type": "object", "description": desc, "properties": {
        "value": {"type": "string", "description": "normalised as described"},
        "as_printed": {"type": "string", "description": "the exact text on the page"}}}


def schema(doc_type: str) -> dict:
    direct, indirect = roles(doc_type)
    # parties first: after the other fields lift stopped a long defendant list at 3-4 names
    spec = {"direct_party": direct, "indirect_party": indirect}
    spec |= {k: v for k, v in FIELDS.items() if k not in spec}
    spec.pop("doc_type")
    spec = {k: v + HINTS.get(k, "") + (NAME if k.endswith("_party") else "") for k, v in spec.items()}
    return {"type": "object", "properties": {
        k: {"type": "array", "items": _item(v)} if k in MULTI_VALUED else _item(v) for k, v in spec.items()}}


def ground(doc: Document, text: str) -> tuple[int, int] | None:
    if len(text.strip()) < 3:
        return None
    a = fuzz.partial_ratio_alignment(text.lower(), doc.text.lower())
    return (a.dest_start, a.dest_end) if a and a.score >= 85 else None


class LiftExtractor(Extractor):
    source = "lift"

    def __init__(self, options: dict | None = None):
        self.o = options or {}
        os.environ.setdefault("IMAGE_DPI", str(self.o.get("dpi", 96)))   # lift reads it once, on import
        self._tl = threading.local()

    def pop_stats(self) -> dict | None:
        s, self._tl.stats = getattr(self._tl, "stats", None), None
        return s

    def extract(self, doc: Document) -> list[FieldCandidate]:
        from lift import extract as lift_extract
        stats = self._tl.stats = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        doc_type = classify(doc, self.o, stats)
        res = lift_extract(str(doc.meta["source"]), schema(doc_type), vllm_api_base=self.o["base_url"],
                           max_retries=1, max_output_tokens=int(self.o.get("max_output_tokens", 4096)))
        stats["calls"] += 1                        # lift's client does not report prompt tokens
        stats["completion_tokens"] += res.token_count
        if res.error or not isinstance(res.extraction, dict):    # lift prints server errors instead of raising
            raise RuntimeError(f"lift returned no usable JSON (is the vLLM server up?): {res.raw[-200:]!r}")
        out = [FieldCandidate("doc_type", doc_type, None, None, "lift", 0.7, note="classified by lift")]
        for name, v in res.extraction.items():
            for it in (v if isinstance(v, list) else [v]):
                if not isinstance(it, dict) or not it.get("value"):
                    continue
                hit = ground(doc, it.get("as_printed") or it["value"])
                out.append(FieldCandidate(name, normalise(name, it["value"]), *(hit or (None, None)), "lift", 0.7 if hit else 0.3,
                                          note=None if hit else f"UNGROUNDED: {it.get('as_printed')!r}"))
        return out
