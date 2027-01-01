"""Offline checks for the LLM extractor plumbing (no model needed)."""
from types import SimpleNamespace
from landrec.extract.base import DOC_TYPES, roles
from landrec.extract.langextract_template import EXAMPLE, EXAMPLE_TEXT
from landrec.extract.lift_template import ground, schema


def test_example_spans_are_verbatim():
    for name, text, _ in EXAMPLE:
        assert text in EXAMPLE_TEXT, (name, text)


def test_roles_follow_doc_type():
    assert roles("MORT")[0].startswith("mortgagor")
    assert "borrower" in roles("DISCHMTG")[1]
    assert roles("UNKNOWN")[0].startswith("grantor")
    assert "ASSN MTG" in DOC_TYPES and len(DOC_TYPES) == 24


def test_lift_schema_and_ground():
    s = schema("FEDLIEN")["properties"]
    assert "doc_type" not in s and s["direct_party"]["type"] == "array"
    assert s["direct_party"]["items"]["description"].startswith("taxpayer")
    doc = SimpleNamespace(text="BETWEEN ROBERT P. SEDLOCK, SR. and")
    a, b = ground(doc, "Robert P. Sedlock, Sr.")
    assert doc.text[a:b] == "ROBERT P. SEDLOCK, SR."
    assert ground(doc, "NOWHERE NEAR") is None


def test_lift_server_error_is_raised(monkeypatch):
    import lift
    from landrec.extract import lift_template as t
    monkeypatch.setattr(t, "classify", lambda *a: "DEED")
    monkeypatch.setattr(lift, "extract", lambda *a, **k: SimpleNamespace(error=True, raw="", extraction=None, token_count=0))
    doc = SimpleNamespace(text="", meta={"source": "x.pdf"})
    try:
        t.LiftExtractor({"base_url": "http://localhost:1/v1"}).extract(doc)
    except RuntimeError as e:
        assert "vLLM" in str(e)
    else:
        raise AssertionError("a failed lift call must not look like an empty document")


def test_lift_normalise():
    from landrec.extract.lift_template import normalise
    assert normalise("direct_party", "Example Realty Corporation, Inc.") == "EXAMPLE REALTY CORP INC"
    assert normalise("return_to", "First Bank, National Association") == "FIRST BANK NA"
    assert normalise("direct_party", "Companyville Homes, LLC") == "COMPANYVILLE HOMES LLC"
    assert normalise("town", "Brick, NJ") == "Brick, NJ"


def test_only_real_addresses_are_scored():
    from landrec.expected import compare, scored
    for v in ("221 VANZILE RD", "1451 RTE 37 W", "100 EAST 23RD STREET", "405 RT 72 W MANAHAWKIN NJ", "HOOPER AVE"):
        assert scored("property_address", v), v
    for v in ("OR 10472-0279", "OR-13398-1934-2006175607", "19857-380-2024087590", "15320-1499", "LN BK 73/378",
              "TS 64-10", "NO COPY SENT", "NO ADDRESS"):
        assert not scored("property_address", v), v
    e = [{"name": "property_address", "label": "", "value": "NO COPY SENT"}]
    f = [{"name": "property_address", "value": "254 BRICK BLVD"}, {"name": "town", "value": "BRICK"}]
    assert [r["status"] for r in compare(e, f)] == ["unscored", "unscored", "extra"]


def test_prompts_do_not_quote_index_values():
    """A real instrument, stamp, party or lot in a prompt would hand the model its own answer."""
    import re
    from pathlib import Path
    from landrec import store
    from landrec.extract import base
    src = "\n".join(p.read_text() for p in Path(base.__file__).parent.glob("*_template.py")) + Path(base.__file__).read_text()
    convention = {"UNITED STATES GOVERNMENT", "NO ADDRESS"}   # county wording, not a document's answer
    for d in store.list_docs():
        for e in (store.load_fields(d) or {}).get("expected", []):
            v = e["value"]
            if e["name"] in ("doc_type", "town") or len(v) < 4 or v in convention:
                continue
            for x in {v, f"{v[5:7]}/{v[8:]}/{v[:4]}" if e["name"] == "recorded_date" else v}:
                assert not re.search(rf"(?<!\w){re.escape(x)}(?!\w)", src, re.I), f"{d}: {e['name']} {x}"
