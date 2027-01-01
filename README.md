# Land records extractor

An evaluation harness for pulling index data out of scanned county land records, such as deeds, mortgages, easements and federal liens. It compares OCR engines against hand-verified text, re-runs OCR on poor pages, and scores regular expression rules against a local LLM on the same expected values.

Title and county records teams index these documents by hand today. The same problems (poor scans, many document types, fields that are only implied) show up in medical records, where the stakes are higher.

## Results

First full run, December 20, 2026: 522 recorded documents from Ocean County, New Jersey (2,021 pages, 5,625 expected index values). MacBook Pro (Apple Silicon, 18 cores, 48 GB RAM), Python 3.12. LLM: qwen3:8b on Ollama through LangExtract.

| Method | Found | Correct | Precision | Recall | Time per document |
|---|---:|---:|---:|---:|---:|
| Regex rules | 1,522 | 963 | 63% | 17% | 0.002 s |
| Local LLM (qwen3:8b) | 8,949 | 3,384 | 38% | 60% | 60.2 s |

Every extracted value is scored against the county's index for the document. Regex only has rules for dates, instrument numbers, book and page, lot, block and consideration, which is why its recall is low. The LLM returned 8,949 values where 5,625 were expected, so extra values cause most of its low precision.

OCR, as character error rate on verified text (lower is better):

| Engine + clean-up | Documents | Fields | CER in verified boxes | CER anywhere on page |
|---|---:|---:|---:|---:|
| Active run (best per document) | 514 | 4,682 | 15.8% | 10.8% |
| RapidOCR + color removal | 88 | 476 | 15.1% | 8.7% |
| PaddleOCR + color removal | 46 | 422 | 15.7% | 5.5% |
| Tesseract + color removal | 421 | 3,668 | 16.3% | 11.9% |
| Docling + color removal | 46 | 422 | 48.9% | 7.2% |
| MinerU + color removal | 46 | 422 | 70.1% | 7.9% |

## Where it breaks

- Rules take many hours to write and are rigid when a new document type or layout shows up.
- Some fields aren't printed on the document at all, so the LLM has to rely on a rule to set them.
- The local LLM over-extracts, and it takes about a minute per document.

Next: clean the labels, keep one value per single-value field, and build a hybrid that uses regex where it's reliable and the LLM for the rest.

## What's in this repo

- `landrec_extractor/`: the pipeline (render, OCR router, extraction, scoring) and a local viewer that shows expected and found values on the page. Setup and commands are in [its README](landrec_extractor/README.md).
- `ocean_county_samples/`: 4 sample documents with their county index files, so the pipeline runs end to end. They are public records from the Ocean County Clerk and show real names. The 522-document run used a larger local set that isn't included.
- `landrec_extractor/ground_truth/`: hand-verified values for the 4 samples.

## Quick start

```bash
brew install tesseract
cd landrec_extractor
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m landrec run       # render, OCR and extract the samples
python -m landrec report    # accuracy tables
python -m landrec serve     # viewer at http://127.0.0.1:8765
```
