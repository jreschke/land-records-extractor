from __future__ import annotations
import io
import os
import time
import numpy as np
from PIL import Image
from ..schema import Word
from .base import OcrEngine, assign_lines


class CloudOcrEngine(OcrEngine):
    """Template for a hosted OCR API, written for Azure Document Intelligence `prebuilt-read`
    (word polygons + per-word confidence). NOT exercised: it needs your endpoint and key.
    Page images leave your machine when this engine runs. To use another provider
    (AWS Textract, Google Document AI) keep the class and replace the body of `ocr`."""
    name = "cloud"
    local = False
    thread_safe = True
    API_VERSION = "2024-11-30"

    @classmethod
    def available(cls):
        from .. import config
        o = config.load().get("engines", {}).get("cloud", {})
        ep, key = o.get("endpoint_env", "AZURE_DI_ENDPOINT"), o.get("key_env", "AZURE_DI_KEY")
        if os.environ.get(ep) and os.environ.get(key):
            return True, ""
        return False, f"set {ep} and {key} in the environment"

    def ocr(self, image: np.ndarray) -> list[Word]:
        import httpx
        endpoint = os.environ[self.options.get("endpoint_env", "AZURE_DI_ENDPOINT")].rstrip("/")
        key = os.environ[self.options.get("key_env", "AZURE_DI_KEY")]
        buf = io.BytesIO()
        Image.fromarray(image).save(buf, format="PNG")
        headers = {"Ocp-Apim-Subscription-Key": key}
        with httpx.Client(timeout=120) as c:
            r = c.post(f"{endpoint}/documentintelligence/documentModels/prebuilt-read:analyze",
                       params={"api-version": self.API_VERSION}, content=buf.getvalue(),
                       headers=headers | {"Content-Type": "image/png"})
            r.raise_for_status()
            poll = r.headers["Operation-Location"]
            for _ in range(120):
                body = c.get(poll, headers=headers).json()
                if body.get("status") in ("succeeded", "failed"):
                    break
                time.sleep(1)
        if body.get("status") != "succeeded":
            raise RuntimeError(f"cloud OCR did not succeed: {body.get('status')}")
        words = []
        for w in body["analyzeResult"]["pages"][0].get("words", []):
            xs, ys = w["polygon"][0::2], w["polygon"][1::2]     # pixels for image input
            words.append(Word(w["content"], min(xs), min(ys), max(xs), max(ys), float(w.get("confidence", 1.0))))
        return assign_lines(words)
