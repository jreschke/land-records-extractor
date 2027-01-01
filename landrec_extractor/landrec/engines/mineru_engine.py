from __future__ import annotations
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from ..schema import Word
from .base import OcrEngine, split_block, split_line


def _which(exe: str) -> str | None:
    """On PATH, or beside this Python (a venv that is used but not activated)."""
    return shutil.which(exe) or shutil.which(exe, path=str(Path(sys.executable).parent))


def _texts(content) -> list[str]:
    """A block's `content` is a string, a list of strings, or a list of nested items with their own `content`."""
    if isinstance(content, str):
        return [re.sub(r"<[^>]+>", " ", content)]    # table blocks come as HTML: keep the cell text only
    if isinstance(content, dict):
        return _texts(content.get("content"))
    if isinstance(content, list):
        return [t for c in content for t in _texts(c)]
    return []


class MinerUEngine(OcrEngine):
    """MinerU 4.x via its command-line tool, run locally (never --remote).
    Runs `mineru-kit parse <page.png> -o <dir> -f middle_json` and reads the JSON it writes
    (schema docvortex.middle 2.0: pages -> blocks, each with a 0-1 normalised bbox and its text).
    MinerU 4 gives no line geometry, so a block's rows are found in the ink and word boxes are interpolated.
    A process per page is slow; treat this as a comparison engine, not the bulk default."""
    name = "mineru"
    granularity = "block"

    @classmethod
    def available(cls):
        return (True, "") if _which("mineru-kit") else (False, "pip install mineru  (provides mineru-kit)")

    def ocr(self, image: np.ndarray) -> list[Word]:
        h, w = image.shape[:2]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "page.png"
            Image.fromarray(image).save(src)
            # MinerU's command line has changed between releases: the command and the result file
            # pattern come from config.yaml (engines.mineru.command / result_glob), so a new release
            # is a config edit. {input} and {output} are filled in here.
            cmd = [c.format(input=str(src), output=str(Path(tmp) / "out"))
                   for c in self.options.get("command", ["mineru-kit", "parse", "{input}", "-o", "{output}",
                                                         "-f", "middle_json", "--tier", "basic", "--ocr-mode", "ocr"])]
            cmd[0] = _which(cmd[0]) or cmd[0]
            if "--remote" in cmd or "--remote-url" in cmd:
                raise RuntimeError("engines.mineru.command must not send pages off this machine (--remote)")
            env = {k: v for k, v in os.environ.items() if k != "OMP_THREAD_LIMIT"}   # Tesseract's cap, not MinerU's
            # Offline: model source "auto" probes Hugging Face / ModelScope on every run (~3x slower);
            # telemetry off. Models come from `mineru-kit models download`.
            env = {"MINERU_MODEL_SOURCE": "local", "MINERU_TELEMETRY_DISABLED": "1", "HF_HUB_OFFLINE": "1", **env}
            # About 1 run in 75 deadlocks at start-up inside safetensors 0.8.0 (two threads in its PyO3
            # one-time init wait on each other) and never finishes, so a stuck run is killed and retried.
            for attempt in (1, 2):
                try:
                    subprocess.run(cmd, check=True, capture_output=True, env=env,
                                   timeout=int(self.options.get("timeout_s", 120)))
                    break
                except subprocess.TimeoutExpired:
                    if attempt == 2:
                        raise
            found = list((Path(tmp) / "out").rglob(self.options.get("result_glob", "*.json")))
            if not found:
                raise RuntimeError(f"MinerU wrote no file matching {self.options.get('result_glob', '*.json')}; "
                                   f"its output layout or command line may have changed (see engines.mineru in config.yaml)")
            data = json.loads(found[0].read_text())
        if "pages" not in data:
            raise RuntimeError(f"MinerU output schema {data.get('schema')!r} is not docvortex.middle 2.x; adapter needs updating")
        blocks = []
        for b in data["pages"][0]["blocks"]:
            text = " ".join(_texts(b.get("content"))).strip()
            if text:
                x0, y0, x1, y1 = b["bbox"]
                blocks.append((text, x0 * w, y0 * h, x1 * w, y1 * h))
        if not blocks:
            return []
        # Fallback when split_block finds no ink rows. shortcut: one text line's height = the shortest block's height (headers / footers are usually
        # one line); rows within a block are filled by character count. Use line geometry if MinerU adds it.
        line_h = max(1.0, min(statistics.median(b[4] - b[2] for b in blocks), min(b[4] - b[2] for b in blocks)))
        words: list[Word] = []
        line = 0
        for bi, (text, x0, y0, x1, y1) in enumerate(blocks):
            got = split_block(text, x0, y0, x1, y1, 1.0, line, bi, image)   # rows from the ink
            if got:
                words += got
                line = got[-1].line + 1
                continue
            parts = text.split()
            n_rows = max(1, min(len(parts), round((y1 - y0) / line_h)))
            per_row = sum(len(p) + 1 for p in parts) / n_rows
            rows, cur, size = [], [], 0
            for p in parts:
                if cur and size + len(p) > per_row and len(rows) < n_rows - 1:
                    rows.append(cur)
                    cur, size = [], 0
                cur.append(p)
                size += len(p) + 1
            rows.append(cur)
            rh = (y1 - y0) / len(rows)
            for k, row in enumerate(rows):
                words += split_line(" ".join(row), x0, y0 + k * rh, x1, y0 + (k + 1) * rh, 1.0, line, bi, image=image)
                line += 1
        return words
