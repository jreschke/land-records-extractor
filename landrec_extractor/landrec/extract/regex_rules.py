"""Regex layer - TEMPLATE. The rules below are working examples tuned on a handful of
Ocean County samples, not a finished rule set. Add a Rule per pattern.

Patterns run on `doc.text` (lines joined with \\n, pages separated by '<<PAGE n>>').
The `regex` module is used instead of `re` so a rule can tolerate OCR errors:
    r"(?:RECORD AND RETURN TO){e<=2}"     up to 2 edits anywhere in the phrase
    r"(?:Block){s<=1}"                    up to 1 substituted character
Keep fuzzy budgets on the literal anchor words, not on the captured value, and keep
BESTMATCH on (set below) or fuzzy matches behave unintuitively."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
from typing import Callable
import regex
from ..assemble import Document
from ..schema import FieldCandidate
from .base import Extractor

FLAGS = regex.IGNORECASE | regex.BESTMATCH


def money(s: str) -> str:
    return str(int(float(regex.sub(r"[^\d.]", "", s))))


def iso_date(s: str) -> str:
    s = regex.sub(r"[.\-]", "/", s.strip().upper())
    for fmt in ("%b/%d/%Y", "%m/%d/%Y", "%m/%d/%y", "%B %d, %Y", "%B %d %Y"):
        try:
            return datetime.strptime(s.title() if fmt.startswith("%b") or fmt.startswith("%B") else s, fmt).date().isoformat()
        except ValueError:
            pass
    return s


def book_page(m) -> str:
    return f"{int(m.group('book'))}/{int(m.group('page'))}"


@dataclass
class Rule:
    name: str                               # field name (see extract/base.py FIELDS)
    pattern: str
    group: str | int = 1                    # which group is the value (its span is what gets highlighted)
    normalize: Callable | None = None       # str -> str, or match -> str when `whole_match` is True
    whole_match: bool = False               # value built from several groups; highlight the whole match
    first_only: bool = True                 # keep only the first hit in the document
    confidence: float = 0.9
    pages: tuple[int, ...] | None = None    # restrict to these pages, e.g. (1,)


RULES: list[Rule] = [
    # --- recording stamp (1990s footer: "DB5247 0596  REC MAR/01/1995 11:07AM 011281") ---
    Rule("recorded_date", r"\bREC\.?\s+(?P<v>[A-Z]{3}/\d{2}/\d{4})", "v", iso_date),
    Rule("instrument_number", r"\d{1,2}:\d{2}\s?[AP]M\s+(?P<v>\d{6})\b", "v", confidence=0.8),
    Rule("book_page", r"\b[DMO][BR]\s?(?P<book>\d{4,5})\D{0,3}(?P<page>\d{4})\b", normalize=book_page,
         whole_match=True, confidence=0.8),
    # --- recording stamp (2000s+: "INSTR # 2008061293  OR BK 14027 PG 1522  RECORDED 06/03/2008") ---
    Rule("instrument_number", r"(?:INSTR(?:UMENT)?){e<=1}\.?\s*(?:#|NO\.?|NUMBER)?\s*:?\s*(?P<v>\d{9,10})\b", "v"),
    Rule("book_page", r"\b(?:OR\s+)?B(?:OO)?K\.?\s*:?\s*(?P<book>\d{4,6})\s*,?\s*P(?:AGE|G)\.?\s*:?\s*(?P<page>\d{1,5})\b",
         normalize=book_page, whole_match=True),
    Rule("recorded_date", r"(?:RECORDED){e<=1}\s*:?\s*(?P<v>\d{1,2}/\d{1,2}/\d{4})", "v", iso_date),
    # --- body ---
    Rule("consideration", r"\(?\$\s?(?P<v>\d{1,3}(?:,\d{3})+(?:\.\d{2})?)\)?", "v", money, confidence=0.6),
    Rule("block", r"\b(?:Block){s<=1}\s*(?:No\.?)?\s*:?\s*(?P<v>\d+(?:\.\d+)?)\b", "v", confidence=0.8),
    Rule("lot", r"\b(?:Lot){s<=1}\s*(?:No\.?)?\s*:?\s*(?P<v>\d+(?:\.\d+)?)\b", "v", confidence=0.8),
    # TODO(you): parties, return_to, town, property_address, doc_type ...
]


class RegexExtractor(Extractor):
    source = "regex"

    def __init__(self, rules: list[Rule] | None = None):
        self.rules = rules if rules is not None else RULES
        self._compiled = [(r, regex.compile(r.pattern, FLAGS)) for r in self.rules]

    def extract(self, doc: Document) -> list[FieldCandidate]:
        out: list[FieldCandidate] = []
        done: set[str] = set()
        for rule, pat in self._compiled:
            if rule.first_only and rule.name in done:      # an earlier rule already answered this field
                continue
            for m in pat.finditer(doc.text):
                if rule.pages and not any(doc.page_starts[p] <= m.start() for p in rule.pages):
                    continue
                try:
                    if rule.whole_match:
                        value, (s, e) = rule.normalize(m), m.span()
                    else:
                        raw, (s, e) = m.group(rule.group), m.span(rule.group)
                        value = rule.normalize(raw) if rule.normalize else raw.strip()
                except Exception:
                    continue
                out.append(FieldCandidate(rule.name, value, s, e, "regex", rule.confidence, note=rule.pattern[:60]))
                done.add(rule.name)
                if rule.first_only:
                    break
        return out
