from __future__ import annotations
from pathlib import Path
import os
import yaml

ROOT = Path(__file__).resolve().parent.parent
_cfg: dict | None = None


def load(path: str | os.PathLike | None = None) -> dict:
    """Load config.yaml once. LANDREC_CONFIG or `path` overrides the default location."""
    global _cfg
    if _cfg is not None and path is None:
        return _cfg
    p = Path(path or os.environ.get("LANDREC_CONFIG") or ROOT / "config.yaml").resolve()
    cfg = yaml.safe_load(p.read_text()) or {}
    os.environ["LANDREC_CONFIG"] = str(p)          # worker processes load the same file
    base = p.parent
    for key, default in (("source_dir", "."), ("workspace", "workspace"), ("truth_dir", "ground_truth")):
        v = Path(cfg.get(key, default))
        cfg[key] = str(v if v.is_absolute() else (base / v).resolve())
    _cfg = cfg
    return cfg


def compare(value: float, expr: str) -> bool:
    """Evaluate a tiny condition such as '>0.6', '<200' or '==1' against a metric."""
    expr = str(expr).strip()
    for op in (">=", "<=", "==", "!=", ">", "<"):
        if expr.startswith(op):
            rhs = float(expr[len(op):])
            return {">=": value >= rhs, "<=": value <= rhs, "==": value == rhs,
                    "!=": value != rhs, ">": value > rhs, "<": value < rhs}[op]
    raise ValueError(f"bad condition {expr!r}; use e.g. '>0.5'")
