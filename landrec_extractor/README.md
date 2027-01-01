# Land records extractor

OCR with word boxes, an OCR router with re-OCR, a grounded extraction layer (regex / ML / LLM
templates), and a local web viewer that shows expected vs. found values on the page.

## Quick start (macOS)

```bash
brew install tesseract                      # the only non-pip dependency
cd landrec_extractor
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m landrec engines                   # which OCR engines are ready
python -m landrec run                       # render + OCR + extract everything in ../ocean_county_samples
python -m landrec serve                     # viewer at http://127.0.0.1:8765
```

Other commands:

```bash
python -m landrec run path/to/file.tif --engine rapidocr   # one file, force the first-pass engine
python -m landrec run --force                              # reprocess documents already in the workspace
python -m landrec extract                                  # re-run only regex/ML/LLM after editing a template
python -m landrec reocr <doc_id> --engine rapidocr --pages 2 --preprocess remove_color,deskew
python -m landrec bench --engines tesseract,rapidocr --preprocess remove_color   # every engine on every page, active run untouched
python -m landrec report --pages 100000                    # timing of the latest run, projection, accuracy tables
```

Input: PDF, single- or multi-page TIF, PNG, JPG. An index file with the same name and a `.md`
extension beside the document supplies the expected values (`landrec/expected.py` parses it).

## How it fits together

```
file ──► 1 render (process pool) ──► page images on disk + scan metrics
         2 OCR (thread pool)      ──► router picks engine + clean-up; re-OCR if the result is poor
         3 assemble (per document)──► one text string, every word with page, box, char offsets
           extract                ──► regex → ML → LLM candidates (value + char span)
           ground + compare       ──► span → boxes; compare with the index; fields.json
```

| File | What it does |
|---|---|
| `config.yaml` | Paths, concurrency, engine options, routing rules, re-OCR triggers, LLM endpoint |
| `landrec/schema.py` | `Word`, `PageOcr`, `FieldCandidate`: the contract everything shares |
| `landrec/ingest.py` | Page images. Scanned PDFs: the embedded scan is extracted as is (no re-render). Born-digital PDFs: words come from the text layer, no OCR |
| `landrec/quality.py` | Scan metrics (skew, blur, contrast, speckle, colour) and OCR metrics (confidence, garbage) |
| `landrec/preprocess.py` | `remove_color`, `deskew`, `denoise`, `binarize`, `upscale`, `contrast`; boxes are mapped back to the original image |
| `landrec/engines/` | One adapter per OCR engine + registry |
| `landrec/router.py` | Routing rules, re-OCR, best-run selection |
| `landrec/assemble.py` | `Document`: text, line ids (`P2-L014`), `span_boxes(start, end)` |
| `landrec/extract/` | Extraction methods: `regex_rules.py`, `ml_template.py`, `llm_template.py`, `langextract_template.py` |
| `landrec/expected.py` | Loads the index, locates each expected value in the OCR text, compares |
| `landrec/truth.py` | Verified expected values: `ground_truth/<doc_id>.json` |
| `landrec/evaluate.py` | Scores every stored OCR run against the verified text (character error rate) |
| `landrec/timing.py` | Per-stage wall / CPU / peak memory, per-step seconds, run records, projection |
| `landrec/server.py`, `web/index.html` | Viewer |
| `workspace/<doc_id>/` | Everything produced, as plain JSON: `meta.json`, `pages/`, `ocr/<run>/pNNNN.json`, `active.json`, `fields.json`. A cache: safe to delete |
| `ground_truth/` | Your verified expected values. Not a cache |

## Ground truth (verified expected values)

Expected values start from the index `.md` and are shown with a dashed box at a best-guess
location. They become ground truth when you verify them in the viewer:

- **Drag over text on the page** to open the editor with the OCR text of that region. Choose which
  expected value it belongs to (or add a new one), fix the text if OCR got it wrong, save.
  Shift-drag adds a second region for values that wrap a line or a page. If OCR found nothing
  there (handwriting), the drawn box is kept and you type the text.
- **Confirm** accepts the dashed best-guess box as is. **Use found** starts from an extractor's
  value and location. **Edit** changes value/text. **Reset / Delete** removes your entry.

Each entry in `ground_truth/<doc_id>.json` holds two strings and a location:

| Key | Meaning | Scored against it |
|---|---|---|
| `value` | the normalised answer (`SEDLOCK ROBERT P SR`, `118000`) | extraction methods |
| `text` | what is printed, character for character (`ROBERT P. SEDLOCK, SR.`) | OCR engines |
| `boxes` | `[{page, box}]` in pixels of the original page image | location of found values ("wrong place") |

Also stored: `index_value` (the index's original string when the entry corrects or confirms one),
`on_page: false` for values that are not printed (document type), and `ocr_at_capture`.
Boxes are in image pixels, not text offsets, so they stay valid for every engine and run. The
folder is outside `workspace/`, so `run --force` never touches it; commit it to git.
"Found" values are never edited by hand: they are the thing being measured.

## Scoring

Precision and recall count only these expected values:

- A property address that is a real address. References (`OR 10472-0279`) and notes (`NO COPY SENT`) are unscored.
- On a document where at least one value is verified, a party, property address or return-to that was
  not verified is unscored: it was checked and is taken as not printed in the text
  (`expected.py: NOT_IN_TEXT_IF_UNVERIFIED`). A found value equal to it is shown on that unscored row,
  so it is neither a match nor an extra.
- On a document with nothing verified, every index value counts.

Other unverified values (book and page, consideration, town and so on) still count.

## Timing and compute cost

Every `run`, `bench` and `extract` prints a report and writes `workspace/_runs/<timestamp>.json`
and `.csv` (one row per page per step). Measured:

- per stage (render, OCR, extract): wall time, CPU time, peak memory of this process and its children
- per step: render, scan metrics, each OCR run split into model init / image load / clean-up / engine,
  first pass vs. re-OCR attempts, document assembly, regex, ML, LLM (each separately, plus one-off
  init), comparison; LLM calls and token counts when the server reports them
- machine (cores, RAM) and the concurrency settings used

`report --pages N` projects the latest run to N pages (straight-line). `bench` gives each engine its
own stage, so time and peak memory are comparable engine to engine. Not measured: the memory of a
separately running LLM server, and anything on a cloud OCR provider's side. Peak memory is per
stage, not per step.

The viewer's **Report** tab shows the same for one document, plus OCR accuracy per run and
precision / recall / time per extraction method.

## Filling in the extraction templates

An extractor returns `FieldCandidate(name, value, start, end)` where `start`/`end` are character
offsets into `doc.text`. That is all it takes for the value to be highlighted on the page: the
pipeline converts the span to boxes, including spans that cross a line or page break.

- **Regex** (`regex_rules.py`): add `Rule(...)` entries. The existing rules are examples tuned on
  three samples; on those samples some of them pick up the wrong number (a misread digit, or a
  referenced earlier book/page), which the viewer shows as mismatches. Uses the `regex` module, so anchors can tolerate OCR errors (`{e<=1}`).
- **ML** (`ml_template.py`): `classify()` for document type, `tag_tokens()` for token classifiers.
  `token_features()` gives words + 0–1000 boxes + offsets per page. Enable with `extract.ml.enabled`.
- **LLM** (`llm_template.py`): any OpenAI-compatible endpoint. Set `extract.llm.enabled: true`,
  `base_url` and `model`. The model sees line-numbered text and returns value + verbatim source text
  + line ids; code aligns the source text to the cited lines. Values that cannot be aligned are kept
  and flagged **ungrounded**. For a hosted API, change `base_url`/`model` and export the key named by
  `api_key_env`. `backend: langextract` switches to the LangExtract template.
- **lift** (`lift_template.py`): datalab-to/lift, a 9B vision model that reads the PDF pages instead of
  the OCR text, served by vLLM. Start it with `scripts/serve_lift.sh` (install steps in its header;
  Apple Silicon uses vllm-metal, weights are 19 GB), `pip install lift-pdf` in this venv, then run
  `python -m landrec extract`. Set `extract.lift.enabled: false` when the server is not running. Weights
  licence: modified OpenRAIL-M, research / personal use.

A property address is scored only when the index holds a real address. References (`OR 10472-0279`,
`TS 64-10`) and notes (`NO COPY SENT`) show as **unscored** (`expected.py: scored`).

Sources run in `extract.order`; for a single-valued field the first source to answer wins
(`extract/__init__.py: merge`). Every source's own candidates are kept in `fields.json` under
`candidates`, and scored separately under `by_source`. After editing a template, restart the
viewer (or use `python -m landrec extract`) so the new code is loaded.

## OCR router

`routing.rules` in `config.yaml` map scan metrics to clean-up steps and an engine for the first
pass. `reocr.trigger_any` decides when a page is retried with each entry in `reocr.attempts`; the
run with the best score (`quality.score`: mean confidence × (1 − garbage) × word coverage) becomes
active. Confidence scales differ between engines, so treat the automatic choice as a first guess:
the viewer's **OCR runs** tab lists every run for a page, lets you view any of them, make one
active, or launch a new run with any engine and clean-up combination.

| Engine | Returns | Status | Pages | CER | text CER | s/page |
|---|---|---|---|---|---|---|
| `tesseract` | words + confidence | Tested (pytesseract 0.3.13). `pip install tesserocr` for the in-process binding (not run) | 118 | 18.6% | 7.9% | – |
| `rapidocr` | words + confidence | Tested (3.10) | 18 | 15.5% | 6.8% | – |
| `paddleocr` | lines; word boxes from the recogniser (`return_word_box`) | Tested (3.7, PP-OCRv6 medium), process mode | 151 | 15.8% | 5.6% | 16.5 |
| `paddle_mobile` | same adapter, PP-OCRv5 mobile models | Tested, process mode; 1.5x faster than `paddleocr`, similar peak memory | 151 | 26.9% | 9.7% | 10.8 |
| `docling` | blocks (word boxes interpolated) | Tested (2.150), process mode; models from `docling-tools models download`, `engines.docling.artifacts_path` | 151 | 48.9% | 7.2% | 3.0 |
| `mineru` | blocks (word boxes interpolated) | Tested (4.2, `mineru-kit parse`, tier basic, offline); models from `mineru-kit models download --tier basic` | 151 | 70.2% | 8.0% | 13.0 |
| `native` | PDF text layer | Not run: the samples are all scans | – | – | – | – |
| `cloud` | words + confidence | Azure Document Intelligence template, **not run**; sends page images off the machine | – | – | – | – |

Measured on the original 46-document sample set, of which this repo includes 4 (151 pages, 419 verified fields on the page) with `remove_color`, scored with
`evaluate.py` on 2026-11-23. `s/page` is wall time from the latest full `bench` (2026-11-19, 18-core Apple Silicon,
`config.yaml` settings); `–` means no full bench. Only the 151-page rows are comparable with each other:
Tesseract misses pages routed to other clean-ups, and RapidOCR ran only on the 18 pages sent to re-OCR.
See "Two OCR scores" below for CER vs. text CER.

To add an engine: subclass `OcrEngine` in `landrec/engines/`, implement `ocr(image) -> list[Word]`,
add it to `REGISTRY`.

## Concurrency and memory

- Rendering runs in processes (PyMuPDF is not thread-safe). OCR dispatch uses `ocr_threads`
  threads; what happens inside each depends on the engine's **mode** (`engines.<name>.mode`):

  | mode | how it runs | default for |
  |---|---|---|
  | `thread` | one engine instance per thread | tesseract, rapidocr |
  | `shared` | one instance behind a lock (serial; the library uses cores itself) | cloud, mineru |
  | `process` | spawned worker processes, each holding its own model | paddleocr, paddle_mobile, docling |

- Process mode: `workers` x `threads` should stay <= physical cores. Memory is roughly
  `workers x model size`. Start with `workers: 1`, `threads` = physical cores, and raise
  workers only if cores and RAM allow. `recycle_after_pages` swaps in a fresh pool after N pages
  to give memory back (done by landrec itself: Python's `max_tasks_per_child` can hang the pool,
  CPython gh-115634). A worker killed by the OS (usually out of memory) is
  rebuilt and the page raises a clear error. The first page per worker includes model load.
- Paddle and Docling are `process_only`; they are forced into process mode.
- `OMP_THREAD_LIMIT=1` is applied to Tesseract only; Paddle/Docling workers do not inherit it.
- MinerU runs one `mineru-kit parse` process per page, offline (`MINERU_MODEL_SOURCE=local`, telemetry
  off; the adapter refuses `--remote`). A rare start-up deadlock inside safetensors 0.8 is handled by
  killing and retrying the parse (`engines.mineru.timeout_s`). If the CLI changes again, edit
  `engines.mineru.command` / `result_glob`. For high throughput use `mineru-kit api-server` (client not written yet).
- Maps, plats and surveys: the `drawing_ink` scan metric (~0 on text pages and forms, ~0.15+ on
  linework) routes them to RapidOCR (rule `map-or-plat`) and `engines.paddleocr.skip_when` keeps them
  out of Paddle in bench / re-OCR. Threshold 0.08 was set on a small sample; check it on yours.
- Each page has a timeout (`engines.<name>.timeout_s`, default 900 s). On timeout the workers are killed and
  restarted and the page reports an error instead of hanging. First pages are slow (model load, and a
  first-run model download for Paddle/Docling).
- If a run seems stuck: `kill -USR1 <pid>` (pid from `ps aux | grep landrec`) prints every thread's stack
  to the terminal without stopping the run.
- Page images are written to disk between stages, so memory stays flat with batch size.
- Extraction is per document and only touches text and boxes.
- Compare settings with `python -m landrec bench --engines ... ` then `report`.

## Things to know

- **Two OCR scores.** `CER` reads the words inside each verified box; `text CER` takes the best match anywhere
  on the page. Engines with line or block boxes (Paddle, Docling, MinerU) interpolate word positions, so their
  `CER` mixes misplacement with misreading; compare engines on `text CER`.
- **Unverified expected locations are heuristic.** The index value is searched for in the OCR text
  with fuzzy token matching. Abbreviated index values (`LONG BCH`), handwriting, and values the index
  stores differently from the page will show as "not located" until you mark them. Only verified
  entries are used to score OCR engines.
- All sample pages carry a pale green "not an official document" watermark; the
  `colour-watermark-or-stamp` rule removes it before OCR.
- **Licences.** PyMuPDF is AGPL (fine for a portfolio; swap `ingest.py` to pypdfium2/pdfplumber
  for permissive reuse). Tesseract, RapidOCR, PaddleOCR, LangExtract: Apache-2.0. Docling: MIT code.
