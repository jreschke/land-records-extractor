"""Run an OCR engine in worker processes.

Each worker loads the model once and keeps it; threads in the main process only submit pages and
wait. That gives real parallelism without thread-safety questions, keeps an out-of-memory kill
inside a worker (the pool is rebuilt and the page reports an error), and lets worker memory be
returned by recycling workers every N pages.

  parallelism = workers                         (pages processed at the same time)
  CPU use     = workers x threads               (threads = the engine's own inference threads)
  memory      ~ workers x (model + one page's working memory)
Keep workers x threads at or below the physical core count."""
from __future__ import annotations
import multiprocessing as mp
import os
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FutureTimeout
from concurrent.futures.process import BrokenProcessPool
import numpy as np
from ..schema import Word
from .base import OcrEngine

_ENGINE: OcrEngine | None = None          # lives in the worker process
_PENDING_INIT_CPU = 0.0                   # worker: CPU spent starting up, reported with its first page
WORKER_CPU_S = 0.0                        # main process: CPU seconds reported by all worker processes
_cpu_lock = threading.Lock()


def physical_cores() -> int:
    try:
        import psutil
        return psutil.cpu_count(logical=False) or os.cpu_count() or 1
    except Exception:
        return os.cpu_count() or 1


def _init(name: str, opts: dict, cfg_path: str | None, threads: int) -> None:
    global _ENGINE, _PENDING_INIT_CPU
    os.environ.pop("OMP_THREAD_LIMIT", None)           # that cap is Tesseract's, not for these engines
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "DOCLING_NUM_THREADS"):
        os.environ[var] = str(threads)
    if cfg_path:
        os.environ["LANDREC_CONFIG"] = cfg_path
    from . import REGISTRY
    _ENGINE = REGISTRY[name](dict(opts, threads=threads))
    _PENDING_INIT_CPU = time.process_time()           # imports + model load


def _run(image_path: str):
    """Returns (words, CPU seconds this worker spent). process_time counts all threads of the worker,
    which is what lets timing.py report CPU for work done outside the main process."""
    global _PENDING_INIT_CPU
    t = time.process_time()
    words = _ENGINE.ocr(np.load(image_path))
    cpu = time.process_time() - t + _PENDING_INIT_CPU
    _PENDING_INIT_CPU = 0.0
    return words, cpu


class PooledEngine(OcrEngine):
    def __init__(self, cls: type[OcrEngine], opts: dict):
        super().__init__(opts)
        self.name, self.granularity, self.local = cls.name, cls.granularity, cls.local
        self.workers = max(1, int(opts.get("workers", 1)))
        self.threads = int(opts.get("threads") or max(1, physical_cores() // self.workers))
        self.recycle = int(opts.get("recycle_after_pages", 0))
        self.timeout = float(opts.get("timeout_s", 900))   # per page, includes model load on a worker's first page
        self._lock = threading.Lock()
        self._idle = threading.Condition(self._lock)
        self._busy = 0                                      # pages in flight on the current pool
        self._pages = 0                                     # pages sent to the current pool
        self._pool = self._make()

    def _make(self) -> ProcessPoolExecutor:
        print(f"[landrec] {self.name}: starting {self.workers} worker process(es), {self.threads} thread(s) each "
              f"(first page includes model load; timeout {self.timeout:g} s/page)", flush=True)
        # Recycling is done by swapping whole pools (see _take_pool), NOT with max_tasks_per_child:
        # CPython documents that option as able to hang the executor (gh-115634; fixed only in 3.15).
        self._pages = 0
        return ProcessPoolExecutor(
            max_workers=self.workers, mp_context=mp.get_context("spawn"), initializer=_init,
            initargs=(self.name, self.options, os.environ.get("LANDREC_CONFIG"), self.threads))

    def _take_pool(self) -> ProcessPoolExecutor:
        """The pool to use for the next page. Every `recycle_after_pages` pages the pool is drained
        (callers wait until no page is in flight), shut down, and replaced, returning its memory.
        Swapping while other threads still submitted to the old pool left its queue feeder blocked
        forever on a dead worker's pipe, hanging the run and interpreter exit."""
        with self._lock:
            while self.recycle and self._pages >= self.recycle:
                if self._busy:
                    self._idle.wait()
                    continue
                self._pool.shutdown(wait=True)
                self._pool = self._make()
            self._pages += 1
            self._busy += 1
            return self._pool

    def ocr(self, image: np.ndarray) -> list[Word]:
        pool = self._take_pool()
        global WORKER_CPU_S
        # Pass a file, not the array: a ~25 MB pickle through a 64 KB pipe blocks the feeder thread
        # forever if the worker dies or is killed mid-transfer.
        fd, path = tempfile.mkstemp(suffix=".npy")
        os.close(fd)
        try:
            np.save(path, image)
            words, cpu = pool.submit(_run, path).result(timeout=self.timeout)
            with _cpu_lock:
                WORKER_CPU_S += cpu
            return words
        except FutureTimeout as e:                         # a worker is hung (model download, deadlock, huge page)
            with self._lock:
                if self._pool is pool:
                    for proc in list(getattr(pool, "_processes", {}).values()):
                        proc.terminate()
                    pool.shutdown(wait=False, cancel_futures=True)
                    self._pool = self._make()
            raise RuntimeError(f"{self.name}: no result after {self.timeout:g} s; workers were killed and restarted. "
                               f"Test the engine alone (see README) or raise engines.{self.name}.timeout_s.") from e
        except BrokenProcessPool as e:                     # a worker died, usually killed for memory
            with self._lock:
                if self._pool is pool:
                    pool.shutdown(wait=False, cancel_futures=True)
                    self._pool = self._make()
            raise RuntimeError(f"{self.name} worker process died (most likely out of memory). "
                               f"The pool was restarted; lower workers or threads, or cap the input size.") from e
        finally:
            os.unlink(path)
            with self._lock:
                self._busy -= 1
                self._idle.notify_all()

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


class LockedEngine(OcrEngine):
    """One shared instance; calls take turns. For engines that are not thread-safe and already
    use several cores inside a single call."""

    def __init__(self, inner: OcrEngine):
        super().__init__(inner.options)
        self.name, self.granularity, self.local = inner.name, inner.granularity, inner.local
        self._inner, self._lock = inner, threading.Lock()

    def ocr(self, image: np.ndarray) -> list[Word]:
        with self._lock:
            return self._inner.ocr(image)
