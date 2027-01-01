"""Extractor contract.

    extract(doc: Document) -> list[FieldCandidate]

A candidate carries a value and, ideally, `start`/`end` character offsets into `doc.text`.
The pipeline turns those offsets into page boxes, so an extractor never deals with
coordinates. A candidate without offsets is kept but flagged "ungrounded" in the viewer."""
from __future__ import annotations
from ..assemble import Document
from ..schema import FieldCandidate

# Field names the viewer compares against the index. Add your own freely; a name the
# index does not have simply shows up as an "extra" found value.
FIELDS = {
    "doc_type": "Document type code used by the county index (DEED, MORT, DISCHMTG, ...)",
    "instrument_number": "Recording / instrument number",
    "recorded_date": "Recording date, ISO format YYYY-MM-DD",
    "book_page": "Record book and page as 'book/page'",
    "consideration": "Consideration or loan amount in whole dollars, digits only",
    "town": "Municipality of the property",
    "block": "Tax map block",
    "lot": "Tax map lot",
    "direct_party": "Grantor / mortgagor / assignor (one candidate per party)",
    "indirect_party": "Grantee / mortgagee / assignee (one candidate per party)",
    "return_to": "'Record and return to' name",
    "property_address": "Street address of the property",
}
MULTI_VALUED = {"direct_party", "indirect_party", "property_address"}

# County index doc-type code -> what the index files as direct / indirect party for that type.
# Written from the verified ground truth (46 docs, 2026-11); the index often lists both sides
# of a discharge/modification on the direct side as well.
ROLES = {
    "DEED":     ("grantor / seller", "grantee / buyer"),
    "CONTSALE": ("seller", "buyer"),
    "MORT":     ("mortgagor / borrower", "mortgagee / lender (incl. MERS as nominee)"),
    "MTG MOD":  ("borrower and lender / servicer", "lender / servicer and borrower"),
    "ASSN MTG": ("assignor (and original mortgagors)", "assignee"),
    "DISCHMTG": ("lender / holder giving the discharge (and borrower)", "borrower / mortgagor"),
    "NOTLIS":   ("defendants / property owners", "plaintiff"),
    "DISCHLIS": ("defendants / property owners", "plaintiff / lienholder discharging"),
    "MTSC":     ("property owner", "municipality / certificate holder"),
    "DISTSC":   ("municipality and property owners", "property owner redeeming"),
    "FEDLIEN":  ("taxpayer", "United States Government (IRS), often not printed"),
    "RLFESLEN": ("taxpayer", "United States Government (IRS), often not printed"),
    "CONLIEN":  ("property owner", "lien claimant / contractor"),
    "POA":      ("principal granting the power", "attorney-in-fact / agent"),
    "EASEMENT": ("grantor / property owner", "grantee / utility or authority"),
    "LEASE":    ("lessor / assignor of leases", "lessee or bank taking the assignment"),
    "DISLEASE": ("owner and bank discharging", "owner"),
    "TRUSTAGR": ("settlor / grantor", "trustees / beneficiaries"),
    "DISCLAIM": ("person disclaiming", "beneficiary"),
    "UCC1":     ("debtor", "secured party"),
    "UCCCONT":  ("debtor", "secured party"),
    "UCCTERM":  ("debtor", "secured party"),
    "UCCASSN":  ("debtor / assignor", "assignee secured party"),
    "UCCPPREL": ("debtor", "secured party"),
}
DOC_TYPES = list(ROLES)


def roles(doc_type: str | None) -> tuple[str, str]:
    return ROLES.get(doc_type or "", ("grantor / first party", "grantee / second party"))


class Extractor:
    source = "base"

    def extract(self, doc: Document) -> list[FieldCandidate]:
        raise NotImplementedError
