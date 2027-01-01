"""Per-step timing and resource use. Every `run` / `bench` writes
  workspace/_runs/<timestamp>.json   machine, per-stage wall / CPU / peak memory, per-step totals
  workspace/_runs/<timestamp>.csv    one row per page per step, for pandas
and `python -m landrec report` prints the latest one."""
from __future__ import annotations
import csv
import json
import os
import platform
import threading
import time
from datetime import datetime
from pathlib import Path
from . import config

try:
    import psutil
except Exception:                       # the report still works, without memory figures
    psutil = None


def machine() -> dict:
    info = {"platform": platform.platform(), "arch": platform.machine(), "python": platform.python_version(),
            "cpu_logical": os.cpu_count()}
    if psutil:
        info["cpu_physical"] = psutil.cpu_count(logical=False)
        info["ram_gb"] = round(psutil.virtual_memory().total / 2 ** 30, 1)
    return info


def _tree_rss() -> int:
    """Resident memory of this process plus every child (render workers, tesseract subprocesses)."""
    p = psutil.Process()
    total = p.memory_info().rss
    for c in p.children(recursive=True):
        try:
            total += c.memory_info().rss
        except psutil.Error:
            pass
    return total


class Stage:
    """Context manager measuring wall time, CPU time (incl. finished children) and peak memory."""

    def __init__(self, interval: float = 0.2):
        self.interval, self.peak, self.result = interval, 0, {}
        self._stop = threading.Event()

    def _sample(self):
        while not self._stop.wait(self.interval):
            try:
                self.peak = max(self.peak, _tree_rss())
            except Exception:
                pass

    def __enter__(self):
        from .engines import pool
        self._t, self._cpu, self._w = time.perf_counter(), sum(os.times()[:4]), pool.WORKER_CPU_S
        if psutil:
            self.peak = _tree_rss()
            self._thread = threading.Thread(target=self._sample, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        from .engines import pool
        self._stop.set()
        if psutil:
            self._thread.join()
            self.peak = max(self.peak, _tree_rss())
        self.result = {"wall_s": round(time.perf_counter() - self._t, 2),
                       "cpu_s": round(sum(os.times()[:4]) - self._cpu + (pool.WORKER_CPU_S - self._w), 2),
                       "peak_rss_mb": round(self.peak / 2 ** 20) if psutil else None}


class Recorder:
    def __init__(self, command: str):
        cfg = config.load()
        self.rec = {"started": datetime.now().isoformat(timespec="seconds"), "command": command,
                    "machine": machine(), "concurrency": cfg.get("concurrency", {}), "stages": {}}
        self.rows: list[dict] = []

    def stage(self, name: str, pages: int) -> Stage:
        st = Stage()
        self.rec["stages"][name] = {"pages": pages, "_stage": st}
        return st

    def step(self, doc_id: str, page, stage: str, step: str, seconds: float, role: str = "", **parts):
        self.rows.append({"doc_id": doc_id, "page": page or "", "stage": stage, "step": step, "role": role,
                          "seconds": round(float(seconds), 3), **{k: parts.get(k, "") for k in PARTS}})

    def finish(self) -> dict:
        for name, st in self.rec["stages"].items():
            st.update(st.pop("_stage").result)
            steps: dict[str, dict] = {}
            for r in self.rows:
                if r["stage"] != name:
                    continue
                key = r["step"] + (f"  [{r['role']}]" if r["role"] else "")
                s = steps.setdefault(key, {"n": 0, "total_s": 0.0})
                s["n"] += 1
                s["total_s"] += r["seconds"]
                for k in PARTS:
                    if r[k] != "":
                        s[k] = round(s.get(k, 0.0) + r[k], 3)
            for s in steps.values():
                s["total_s"], s["mean_s"] = round(s["total_s"], 2), round(s["total_s"] / s["n"], 3)
            st["steps"] = steps
            st["s_per_page"] = round(st["wall_s"] / st["pages"], 3) if st["pages"] else None
        out = Path(config.load()["workspace"]) / "_runs"
        out.mkdir(parents=True, exist_ok=True)
        stem = datetime.now().strftime("%Y%m%d-%H%M%S")
        (out / f"{stem}.json").write_text(json.dumps(self.rec, indent=1))
        with open(out / f"{stem}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["doc_id", "page", "stage", "step", "role", "seconds", *PARTS])
            w.writeheader()
            w.writerows(self.rows)
        self.rec["file"] = str(out / f"{stem}.json")
        return self.rec


PARTS = ("init_s", "load_s", "preprocess_s", "engine_s")


def latest() -> dict | None:
    d = Path(config.load()["workspace"]) / "_runs"
    files = sorted(d.glob("*.json")) if d.exists() else []
    if not files:
        return None
    rec = json.loads(files[-1].read_text())
    rec["file"] = str(files[-1])
    return rec


def _dur(s: float) -> str:
    return f"{s:.1f} s" if s < 120 else f"{s / 60:.1f} min" if s < 7200 else f"{s / 3600:.1f} h"


def format_report(rec: dict, project_pages: int | None = None) -> str:
    m = rec["machine"]
    L = [f"Run {rec['started']}  ({rec['command']})",
         f"Machine: {m['platform']}, {m.get('cpu_physical', '?')} cores ({m['cpu_logical']} logical), "
         f"{m.get('ram_gb', '?')} GB RAM, Python {m['python']}",
         f"Concurrency: {rec['concurrency']}", ""]
    for name, st in rec["stages"].items():
        mem = f"{st['peak_rss_mb']} MB peak memory" if st.get("peak_rss_mb") is not None else "memory n/a (pip install psutil)"
        L.append(f"{name.upper():<8} {st['pages']} page(s)   wall {_dur(st['wall_s'])}   CPU {_dur(st['cpu_s'])}   {mem}"
                 + (f"   {st['s_per_page']} s/page" if st.get("s_per_page") else ""))
        for step, s in sorted(st["steps"].items(), key=lambda kv: -kv[1]["total_s"]):
            parts = "  ".join(f"{k[:-2]} {s[k]:.1f}" for k in PARTS if s.get(k))
            L.append(f"    {step:<52} n={s['n']:<4} total {s['total_s']:>8.2f} s   mean {s['mean_s']:>7.3f} s"
                     + (f"   ({parts})" if parts else ""))
        L.append("")
    total = sum(st["wall_s"] for st in rec["stages"].values())
    L.append(f"Total wall time {_dur(total)}")
    if project_pages:
        est = sum(st["s_per_page"] * project_pages for st in rec["stages"].values() if st.get("s_per_page"))
        L.append(f"Projected for {project_pages:,} pages on this machine with these settings: about {_dur(est)} "
                 f"(straight-line from this run; a small sample overweights model start-up)")
    L.append(f"Details: {rec.get('file', '')} (+ .csv)")
    return "\n".join(L)
