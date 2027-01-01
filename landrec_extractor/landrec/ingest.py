"""Stage 1: turn a PDF or TIF into cached page images plus per-page metadata.
Runs in worker processes (PyMuPDF is not thread-safe); each worker opens the file itself."""
from __future__ import annotations
from pathlib import Path
import time
import numpy as np
from PIL import Image
from . import config, quality, store
from .schema import Word

PDF_EXT = {".pdf"}
TIF_EXT = {".tif", ".tiff"}
IMG_EXT = {".png", ".jpg", ".jpeg"}
SUPPORTED = PDF_EXT | TIF_EXT | IMG_EXT


def page_count(path: str) -> int:
    ext = Path(path).suffix.lower()
    if ext in PDF_EXT:
        import pymupdf
        with pymupdf.open(path) as d:
            return len(d)
    with Image.open(path) as im:
        return getattr(im, "n_frames", 1)


def load_image(path: str | Path) -> np.ndarray:
    """Cached page image as an RGB or grayscale numpy array."""
    with Image.open(path) as im:
        if im.mode not in ("L", "RGB"):
            im = im.convert("L" if im.mode in ("1", "I;16", "P", "LA") else "RGB")
        return np.asarray(im)


def ingest_page(path: str, page: int) -> dict:
    """Write the page image to the workspace and return its metadata. `page` is 1-based."""
    t0 = time.perf_counter()
    cfg = config.load()
    r = cfg["render"]
    Image.MAX_IMAGE_PIXELS = int(r["max_pixels"])
    doc_id = store.doc_id_for(path)
    out_dir = store.doc_dir(doc_id) / "pages"
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(path).suffix.lower()
    native: list[dict] = []
    source = "render"

    if ext in PDF_EXT:
        import pymupdf
        with pymupdf.open(path) as d:
            pg = d[page - 1]
            imgs = pg.get_images(full=True)
            raw = pg.get_text("words")
            out = None
            # A scanned page is one image covering the page: take the original scan as is.
            if r.get("use_embedded_image", True) and len(imgs) == 1 and not raw and pg.rotation == 0:
                info = d.extract_image(imgs[0][0])
                if info["ext"] in ("jpeg", "jpg", "png") and info["width"] * info["height"] <= r["max_pixels"]:
                    out = out_dir / f"p{page:04d}.{'jpg' if info['ext'].startswith('jp') else 'png'}"
                    out.write_bytes(info["image"])
                    dpi = info["width"] / (pg.rect.width / 72)
                    source = "embedded"
            if out is None:
                dpi = float(r["dpi"])
                pix = pg.get_pixmap(dpi=int(dpi), colorspace=pymupdf.csGRAY if not imgs else pymupdf.csRGB)
                out = out_dir / f"p{page:04d}.png"
                pix.save(out)
                scale = dpi / 72
                # PyMuPDF words: (x0, y0, x1, y1, text, block, line, word_no) in points
                lines: dict[tuple, int] = {}
                for x0, y0, x1, y1, text, b, ln, _ in raw:
                    li = lines.setdefault((b, ln), len(lines))
                    native.append(Word(text, x0 * scale, y0 * scale, x1 * scale, y1 * scale, 1.0, li, b).to_dict())
            pymupdf.TOOLS.store_shrink(100)   # release PyMuPDF's global cache between pages
    else:
        with Image.open(path) as im:
            im.seek(page - 1)                 # lazy: only this frame is decoded
            dpi = float((im.info.get("dpi") or (300, 300))[0] or 300)
            frame = im.convert("L") if im.mode in ("1", "L", "P", "I;16") else im.convert("RGB")
            out = out_dir / f"p{page:04d}.png"
            frame.save(out)

    t1 = time.perf_counter()
    img = load_image(out)
    h, w = img.shape[:2]
    m = quality.image_metrics(img, dpi)
    t2 = time.perf_counter()
    m["has_native_text"] = int(len(native) >= 20)
    if native:
        store._write(store.doc_dir(doc_id) / "native" / f"p{page:04d}.json", native)
    return {"page": page, "image": f"pages/{out.name}", "width": w, "height": h,
            "dpi": round(dpi), "image_source": source, "quality": m,
            "timing": {"render_s": round(t1 - t0, 3), "metrics_s": round(t2 - t1, 3)}}
