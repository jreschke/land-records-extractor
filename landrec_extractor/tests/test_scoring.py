"""Which expected values count in the accuracy stats (no OCR or model needed)."""
from landrec.expected import compare, counted


def e(name, value, verified):
    return {"name": name, "label": name, "value": value, "verified": verified}


def f(name, value):
    return {"name": name, "value": value}


def test_unverified_party_is_not_counted_when_others_are_verified():
    exp = [e("recorded_date", "1995-03-01", True), e("direct_party", "SMITH JOHN", False),
           e("return_to", "ACME TITLE", False), e("book_page", "429-30", False)]
    assert counted(exp) == [True, False, False, True]   # book_page is not in the not-in-text list


def test_nothing_verified_keeps_every_index_value():
    exp = [e("direct_party", "SMITH JOHN", False), e("return_to", "ACME TITLE", False)]
    assert counted(exp) == [True, True]


def test_non_address_is_still_not_counted():
    exp = [e("recorded_date", "1995-03-01", True), e("property_address", "NO COPY SENT", True)]
    assert counted(exp) == [True, False]


def test_found_value_for_unverified_entry_is_not_an_extra():
    exp = [e("recorded_date", "1995-03-01", True), e("indirect_party", "DOE JANE", False)]
    rows = compare(exp, [f("recorded_date", "1995-03-01"), f("indirect_party", "DOE JANE")])
    assert [r["status"] for r in rows] == ["match", "unscored"]
    assert rows[1]["found"] == "DOE JANE" and rows[1]["f"] == 1


def test_counted_values_choose_found_values_first():
    exp = [e("direct_party", "DOE JANE", False), e("recorded_date", "1995-03-01", True),
           e("direct_party", "DOE JANE", True)]
    rows = compare(exp, [f("direct_party", "DOE JANE"), f("recorded_date", "1995-03-01")])
    assert [r["status"] for r in rows] == ["unscored", "match", "match"]
    assert rows[0]["f"] is None and rows[2]["f"] == 0
