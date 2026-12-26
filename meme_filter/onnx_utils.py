"""CPU sessions with optional serialized, fail-safe DirectML inference."""

from __future__ import annotations

import logging
import sys
import threading
from pathlib import Path

import onnxruntime as ort

from meme_filter.directml import DirectMLWorker, runtime_dir

log = logging.getLogger(__name__)
BACKENDS = ("cpu", "directml", "auto")


def directml_installed() -> bool:
    return sys.platform == "win32" and (runtime_dir(Path(sys.prefix)) / "onnxruntime" / "__init__.py").is_file()


def make_onnx_session_options(num_threads: int = 1) -> ort.SessionOptions:
    """Create optimized CPU SessionOptions with busy-spinning disabled to keep idle CPU low."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(num_threads))
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    for key in ("session.intra_op.allow_spinning", "session.inter_op.allow_spinning"):
        try:
            opts.add_session_config_entry(key, "0")
        except Exception:
            pass
    return opts


class InferenceBackend:
    """All GPU models in one detector share the same lock and failure state."""

    def __init__(self, requested: str = "cpu"):
        self._lock = threading.Lock()
        self._switch_lock = threading.Lock()
        self._paths: list[Path] = []
        self._worker = None
        self._closed = False
        self.select(requested)

    def select(self, requested: str):
        """Prepare a replacement in the control thread while CPU detection continues."""
        if requested not in BACKENDS:
            raise ValueError(f"Unknown inference backend: {requested}")
        with self._switch_lock:
            if self._closed:
                raise RuntimeError("Inference backend is closed")
            self.available = directml_installed()
            self.requested = requested
            self.failed = False
            if requested == "cpu" or not self.available:
                if requested == "directml":
                    log.warning("DirectML unavailable. Using CPU. On Windows run run.bat --setup-only --backend directml.")
                with self._lock:
                    self._stop()
                return
            if self._worker is not None:
                return
            worker = None
            try:
                worker = DirectMLWorker()
                for path in self._paths:
                    worker.load(path)
            except Exception as exc:
                self._fallback("startup", exc)
                self._close_worker(worker)
                return
            with self._lock:
                self._worker = worker

    @property
    def active(self) -> str:
        return "directml" if self._worker is not None else "cpu"

    def _stop(self):
        worker, self._worker = self._worker, None
        self._close_worker(worker)

    @staticmethod
    def _close_worker(worker):
        if worker is not None:
            try:
                worker.close()
            except Exception:
                log.exception("Could not close DirectML worker")

    def _fallback(self, name: str, exc: Exception):
        self.failed = True
        log.warning("DirectML failed (%s, %s: %s). Switching all models to CPU.",
                    name, type(exc).__name__, exc)
        self._stop()

    def close(self):
        with self._switch_lock, self._lock:
            self._closed = True
            self._stop()

    def load(self, path: Path):
        with self._switch_lock, self._lock:
            self._paths.append(path)
            if self._worker is not None:
                try:
                    self._worker.load(path)
                except Exception as exc:
                    self._fallback(path.name, exc)

    def run(self, name: str, cpu: ort.InferenceSession, outputs, feed):
        if self._worker is not None:
            with self._lock:
                # A previous caller may have disabled DirectML while we waited.
                if self._worker is not None:
                    try:
                        return self._worker.run(name, outputs, feed)
                    except Exception as exc:
                        self._fallback(name, exc)
        # Retry the same input outside the GPU lock. CPU failures must propagate.
        return cpu.run(outputs, feed)
