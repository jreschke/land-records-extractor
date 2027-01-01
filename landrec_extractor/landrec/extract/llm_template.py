"""LLM layer - TEMPLATE. Works against any OpenAI-compatible chat endpoint (Ollama, vLLM,
llama.cpp server, LM Studio, or a hosted API - set base_url / model / api_key_env in config.yaml).

Grounding contract: the model is shown line-numbered text and must return, per field,
the value, the verbatim source text it read it from, and the line ids. It never produces
coordinates. Code then finds `source_text` inside the cited lines (exact, then fuzzy) and
that character span becomes the boxes. A value whose source text cannot be found in the
cited lines is kept but marked ungrounded - treat those as review items, they are where
hallucinations show up."""
from __future__ import annotations
import json
import os
import threading
import httpx
from rapidfuzz import fuzz
from .. import config
from ..assemble import Document
from ..schema import FieldCandidate
from .base import Extractor, FIELDS

SYSTEM = """You extract index fields from OCR text of a county land record.
Every line starts with an id such as P1-L012. OCR errors are present; do not correct names.
Return only fields you can point to in the text. For each one give:
  value        - the field value, normalised as the field description says
  source_text  - the exact characters from the document that the value came from
  line_ids     - the id(s) of the line(s) containing source_text
Repeat a field name for multi-valued fields (one entry per party)."""

SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["fields"],
    "properties": {"fields": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["name", "value", "source_text", "line_ids"],
        "properties": {"name": {"type": "string", "enum": list(FIELDS)},
                       "value": {"type": "string"},
                       "source_text": {"type": "string"},
                       "line_ids": {"type": "array", "items": {"type": "string"}}}}}},
}

_slots: threading.Semaphore | None = None


def classify(doc: Document, o: dict, stats: dict | None = None) -> str:
    """Document type, picked by the LLM from the county's codes (schema-constrained to the list)."""
    from .base import DOC_TYPES
    schema = {"type": "object", "required": ["doc_type"], "additionalProperties": False,
              "properties": {"doc_type": {"type": "string", "enum": DOC_TYPES}}}
    prompt = ("Which county land-record index type is this document? Codes:\n"
              + "\n".join(f"- {t}" for t in DOC_TYPES)
              + "\nASSN MTG = assignment of mortgage, DISCHMTG = discharge of mortgage, NOTLIS = lis pendens, "
                "DISCHLIS = discharge of lis pendens/lien, MTSC = municipal tax sale certificate, DISTSC = discharge "
                "of tax sale certificate, FEDLIEN = federal tax lien, RLFESLEN = release of federal lien, "
                "CONLIEN = construction lien, CONTSALE = contract of sale, TRUSTAGR = trust agreement, "
                "LEASE = lease or memorandum of lease, also an assignment of leases and rents given to a lender; "
                "DISLEASE = discharge / release / cancellation of an assignment of leases, "
                "MTG MOD = mortgage modification, EASEMENT = grant of an easement or right of way (a DEED conveys "
                "ownership), UCC1 = initial fixture financing statement, UCCASSN = UCC assignment (secured party "
                "changes), UCCCONT = UCC continuation, UCCTERM = UCC termination, UCCPPREL = UCC partial release. "
                "Decide from the document's own title and purpose.\nReply as JSON. /no_think\n\nDocument start:\n"
              + doc.text[:int(o.get("classify_chars", 6000))])
    body = {"model": o["model"], "temperature": 0, "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "doc_type", "strict": True, "schema": schema}}}
    key = os.environ.get(o.get("api_key_env", "LLM_API_KEY"), "")
    with httpx.Client(timeout=float(o.get("timeout_s", 180))) as c:
        r = c.post(o["base_url"].rstrip("/") + "/chat/completions", json=body,
                   headers={"Authorization": f"Bearer {key}"} if key else {})
        r.raise_for_status()
    data = r.json()
    if stats is not None:
        u = data.get("usage") or {}
        stats["calls"] += 1
        stats["prompt_tokens"] += u.get("prompt_tokens", 0)
        stats["completion_tokens"] += u.get("completion_tokens", 0)
    return json.loads(data["choices"][0]["message"]["content"])["doc_type"]


def build_prompt(numbered_text: str) -> str:
    # TODO(you): add few-shot examples, per-doc-type instructions, or the regex layer's hits as hints.
    spec = "\n".join(f"- {k}: {v}" for k, v in FIELDS.items())
    return f"Fields:\n{spec}\n\nDocument:\n{numbered_text}"


def align(doc: Document, source_text: str, line_ids: list[str]) -> tuple[int, int, float] | None:
    """Find source_text inside the cited lines -> (start, end, score) in doc.text offsets."""
    span = doc.line_span(line_ids)
    if not span or not source_text.strip():
        return None
    s0, e0 = span
    hay = doc.text[s0:e0]
    i = hay.find(source_text)
    if i < 0:
        i = hay.lower().find(source_text.lower())
    if i >= 0:
        return s0 + i, s0 + i + len(source_text), 1.0
    a = fuzz.partial_ratio_alignment(source_text.lower(), hay.lower())
    if a and a.score >= 80:
        return s0 + a.dest_start, s0 + a.dest_end, a.score / 100
    return None


class LlmExtractor(Extractor):
    source = "llm"

    def __init__(self, options: dict | None = None):
        global _slots
        self.o = options or {}
        if _slots is None:
            _slots = threading.Semaphore(int(config.load()["concurrency"].get("llm_concurrency", 2)))
        self._tl = threading.local()

    def pop_stats(self) -> dict | None:
        """Calls and token counts for the document just extracted (for the cost report)."""
        s, self._tl.stats = getattr(self._tl, "stats", None), None
        return s

    def _call(self, prompt: str) -> dict:
        key = os.environ.get(self.o.get("api_key_env", "LLM_API_KEY"), "")
        body = {"model": self.o["model"], "temperature": 0,
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "land_record_fields", "strict": True, "schema": SCHEMA}}}
        url = self.o["base_url"].rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        with _slots, httpx.Client(timeout=float(self.o.get("timeout_s", 180))) as c:
            r = c.post(url, json=body, headers=headers)
            if r.status_code == 400:       # server without json_schema support: fall back to plain JSON mode
                body["response_format"] = {"type": "json_object"}
                body["messages"][0]["content"] += "\nReply with JSON matching: " + json.dumps(SCHEMA)
                r = c.post(url, json=body, headers=headers)
            r.raise_for_status()
        data = r.json()
        u, s = data.get("usage") or {}, self._tl.stats
        s["calls"] += 1
        s["prompt_tokens"] += u.get("prompt_tokens", 0)
        s["completion_tokens"] += u.get("completion_tokens", 0)
        return json.loads(data["choices"][0]["message"]["content"])

    def _windows(self, doc: Document) -> list[list[int]]:
        """Whole document when it fits; otherwise page windows that overlap by one page so
        a value running across a page break is seen whole at least once."""
        limit = int(self.o.get("max_chars", 24000))
        if len(doc.numbered_text()) <= limit:
            return [doc.pages]
        out, cur = [], []
        for p in doc.pages:
            if cur and len(doc.numbered_text(cur + [p])) > limit:
                out.append(cur)
                cur = cur[-1:]
            cur.append(p)
        return out + [cur]

    def extract(self, doc: Document) -> list[FieldCandidate]:
        out, seen = [], set()
        self._tl.stats = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        for pages in self._windows(doc):
            data = self._call(build_prompt(doc.numbered_text(pages)))
            for f in data.get("fields", []):
                hit = align(doc, f.get("source_text", ""), f.get("line_ids", []))
                key = (f["name"], f["value"].strip().upper(), hit[:2] if hit else None)
                if key in seen:
                    continue
                seen.add(key)
                if hit:
                    out.append(FieldCandidate(f["name"], f["value"], hit[0], hit[1], "llm", round(0.7 * hit[2], 2),
                                              note=f"cited {','.join(f['line_ids'])}"))
                else:
                    out.append(FieldCandidate(f["name"], f["value"], None, None, "llm", 0.3,
                                              note=f"UNGROUNDED: source_text {f.get('source_text', '')!r} not found in "
                                                   f"{f.get('line_ids')}"))
        return out
