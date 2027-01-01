"""ML layer - TEMPLATE. Returns nothing until you plug a model in.

Typical uses in this pipeline:
  * document-type classifier (DEED / MORT / DISCHMTG ...) from page-1 text or layout
  * token classifier (LiLT, LayoutLM-style) tagging words as GRANTOR, GRANTEE, ADDRESS ...
  * layout detector that finds the recording stamp / signature block so rules and the
    LLM only look at the right region

Whatever the model, turn its output into FieldCandidate(name, value, start, end): take the
`start` of the first tagged word and the `end` of the last. The pipeline does the boxes.
Licence note: LayoutLMv3 weights are CC BY-NC-SA (non-commercial)."""
from __future__ import annotations
from ..assemble import Document
from ..schema import FieldCandidate
from .base import Extractor


def token_features(doc: Document, page: int) -> dict:
    """Words and boxes for one page in the shape layout-aware token classifiers expect:
    boxes scaled to 0-1000, plus each word's character offsets for mapping predictions back."""
    pm = next(p for p in doc.meta["pages"] if p["page"] == page)
    w, h = pm["width"], pm["height"]
    words = [x for x in doc.words if x.page == page]
    return {"words": [x.text for x in words],
            "boxes": [[int(1000 * x.box[0] / w), int(1000 * x.box[1] / h),
                       int(1000 * x.box[2] / w), int(1000 * x.box[3] / h)] for x in words],
            "offsets": [(x.start, x.end) for x in words],
            "conf": [x.conf for x in words]}


class MlExtractor(Extractor):
    source = "ml"

    def __init__(self, options: dict | None = None):
        self.options = options or {}
        self.model = None
        # TODO(you): load your model once here, e.g.
        #   self.model = joblib.load(self.options["model_path"])

    def classify(self, doc: Document) -> FieldCandidate | None:
        """Document type. Not grounded to a span, so start/end stay None."""
        # TODO(you): label, prob = self.model.predict(doc.page_text(1))
        #            return FieldCandidate("doc_type", label, source="ml", confidence=prob)
        return None

    def tag_tokens(self, doc: Document) -> list[FieldCandidate]:
        out: list[FieldCandidate] = []
        # TODO(you): for page in doc.pages:
        #     feats = token_features(doc, page)
        #     labels = self.model(feats["words"], feats["boxes"])           # one label per word
        #     for name, i, j, prob in group_consecutive(labels):             # words i..j share a label
        #         s, e = feats["offsets"][i][0], feats["offsets"][j][1]
        #         out.append(FieldCandidate(name, doc.text[s:e], s, e, "ml", prob))
        return out

    def extract(self, doc: Document) -> list[FieldCandidate]:
        c = self.classify(doc)
        return ([c] if c else []) + self.tag_tokens(doc)
