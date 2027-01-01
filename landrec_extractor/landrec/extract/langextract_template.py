"""LLM layer using Google's LangExtract (pip install langextract), run against a local Ollama model.
Select it with `extract.llm.backend: langextract` in config.yaml.

1. classify(): the LLM picks the county doc-type code (schema-constrained to the list).
2. The doc type picks what "direct" / "indirect" party mean (base.ROLES), which goes into the prompt.
3. LangExtract does its own source alignment and returns character intervals into the text we give
   it; we give it `doc.text`, so its intervals are already this project's offsets. The normalised
   value (index format) comes back as the `value` attribute; the span is the verbatim text."""
from __future__ import annotations
import threading
from ..assemble import Document
from ..schema import FieldCandidate
from .base import Extractor, FIELDS, roles
from .llm_template import classify

# A made-up deed (no real parties), so no verified document leaks into the prompt.
EXAMPLE_TEXT = """INSTR # 2010012345 OR BK 15001 PG 234 RECORDED 04/12/2010 10:15:00 AM
Record and return to: Shore Title Agency, Inc.
DEED
This Deed is made on April 2, 2010 BETWEEN JOHN Q. PUBLIC and JANE R. PUBLIC, husband and wife,
whose address is 12 Oak Lane, Toms River, New Jersey, referred to as the Grantor,
AND SEASIDE HOLDINGS, L.L.C., referred to as the Grantee.
Consideration. In return for the payment of $250,000.00 the Grantor grants and conveys
Tax Map Reference. Municipality of Township of Dover Block 512 Lot 7.01
Property. The property consists of the land and improvements located at 12 Oak Lane, Toms River, New Jersey."""

EXAMPLE = [  # (field, verbatim text, normalised value)
    ("instrument_number", "2010012345", "2010012345"),
    ("book_page", "BK 15001 PG 234", "15001/234"),
    ("recorded_date", "04/12/2010", "2010-04-12"),
    ("return_to", "Shore Title Agency, Inc.", "SHORE TITLE AGENCY INC"),
    ("direct_party", "JOHN Q. PUBLIC", "PUBLIC JOHN Q"),
    ("direct_party", "JANE R. PUBLIC", "PUBLIC JANE R"),
    ("indirect_party", "SEASIDE HOLDINGS, L.L.C.", "SEASIDE HOLDINGS LLC"),
    ("consideration", "$250,000.00", "250000"),
    ("town", "Township of Dover", "DOVER"),
    ("block", "512", "512"),
    ("lot", "7.01", "7.01"),
    ("property_address", "12 Oak Lane", "12 OAK LANE"),
]


class LangExtractExtractor(Extractor):
    source = "llm"

    def __init__(self, options: dict | None = None):
        import langextract as lx
        from langextract.providers.ollama import OllamaLanguageModel
        self.o = options or {}
        self.lx = lx
        self._tl = threading.local()

        class Counted(OllamaLanguageModel):
            """Records Ollama's token counts per call (langextract does not report usage)."""
            def _post_ollama_json(self, *a, **k):
                r = super()._post_ollama_json(*a, **k)
                with self.lock:
                    self.stats["calls"] += 1
                    self.stats["prompt_tokens"] += r.get("prompt_eval_count", 0)
                    self.stats["completion_tokens"] += r.get("eval_count", 0)
                return r
        self.Model = Counted
        self.examples = [lx.data.ExampleData(text=EXAMPLE_TEXT, extractions=[
            lx.data.Extraction(extraction_class=k, extraction_text=t, attributes={"value": v}) for k, t, v in EXAMPLE])]

    def _model(self, stats: dict):
        # a fresh model object per document so concurrent documents keep separate token counts
        m = self.Model(model_id=self.o.get("model", "qwen3:8b"),
                       model_url=self.o.get("base_url", "http://localhost:11434").removesuffix("/v1"),
                       timeout=int(self.o.get("timeout_s", 180)),
                       # langextract's default num_ctx is 2048: prompt + examples + chunk overflow it
                       num_ctx=int(self.o.get("num_ctx", 8192)),
                       max_output_tokens=int(self.o.get("max_output_tokens", 2048)))
        m.stats, m.lock = stats, threading.Lock()
        return m

    def pop_stats(self) -> dict | None:
        s, self._tl.stats = getattr(self._tl, "stats", None), None
        return s

    def extract(self, doc: Document) -> list[FieldCandidate]:
        stats = self._tl.stats = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        doc_type = classify(doc, self.o, stats)
        direct, indirect = roles(doc_type)
        spec = dict(FIELDS, direct_party=f"{direct} (one extraction per party)",
                    indirect_party=f"{indirect} (one extraction per party)")
        spec.pop("doc_type")
        prompt = (f"This is a county land record of type {doc_type}. OCR text, errors included. "
                  "Extract these fields using the exact text from the document, in order of appearance. "
                  "Give each extraction a `value` attribute normalised like the examples: names as "
                  "LAST FIRST MIDDLE in capitals without punctuation, companies in capitals without punctuation, "
                  "dates YYYY-MM-DD, money as digits, town without Township/Borough. "
                  "instrument_number, book_page and recorded_date come only from the county clerk's recording "
                  "stamp on the first page, e.g. 'INSTR # 2010012345 OR BK 15001 PG 234 RECORDED 04/12/2010' or the "
                  "1990s line 'DB5999 0123 REC APR/09/1997 09:15AM 023456' (book 5999, page 123, recorded "
                  "1997-04-09, instrument 023456). Ignore loan, case, parcel and serial numbers and the stamps "
                  "of later pages (page numbers counting up). "
                  "Write company words the way the county index abbreviates them: CORPORATION->CORP, "
                  "COMPANY->CO, INCORPORATED->INC, NATIONAL ASSOCIATION->NA, TOWNSHIP->TWP. "
                  "Parties are found next to role labels (Grantor/Grantee, Mortgagor/Borrower, Lender/Mortgagee, "
                  "Assignor/Assignee, Plaintiff/Defendant, Debtor/Secured Party on UCC forms, Principal/Attorney-in-fact, "
                  "Taxpayer). return_to is the name after 'Record and return to', 'Return to', 'After recording "
                  "return to' or 'Send acknowledgment to' (UCC); 'Prepared by' is not return_to. The county clerk, "
                  "notaries and witnesses are never parties or return_to. Fields: "
                  + "; ".join(f"{k} = {v}" for k, v in spec.items()))
        result = self.lx.extract(text_or_documents=doc.text, prompt_description=prompt, examples=self.examples,
                                 model=self._model(stats), temperature=0.0, fence_output=False, use_schema_constraints=False,
                                 max_char_buffer=int(self.o.get("max_char_buffer", 3000)),
                                 max_workers=int(self.o.get("max_workers", 2)), show_progress=False)
        out = [FieldCandidate("doc_type", doc_type, None, None, "llm", 0.7, note="classified")]
        for e in result.extractions:
            if e.extraction_class not in FIELDS:
                continue
            value = str((e.attributes or {}).get("value") or e.extraction_text)
            iv = e.char_interval
            grounded = iv and iv.start_pos is not None
            if not grounded and e.extraction_text in EXAMPLE_TEXT:   # small models echo the worked example
                continue
            if grounded:
                out.append(FieldCandidate(e.extraction_class, value, iv.start_pos, iv.end_pos, "llm", 0.7,
                                          note=f"{e.alignment_status}: {e.extraction_text!r}"))
            else:
                out.append(FieldCandidate(e.extraction_class, value, None, None, "llm", 0.3,
                                          note=f"UNGROUNDED: {e.extraction_text!r} not aligned"))
        return out
