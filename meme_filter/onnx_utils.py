"""CPU sessions with optional serialized, fail-safe DirectML inference."""

from __future__ import annotations

import logging
import sys
import threading
from pathlib import Path

import onnxruntime as ort

from meme_filter.directml import BACKENDS, ROOT, DirectMLWorker, landmark_paths, landmarks_ready, runtime_dir

log = logging.getLogger(__name__)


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

    def __init__(self, requested: str = "cpu", models_dir: Path = ROOT / "models"):
        self._models_dir = models_dir
        self._pipeline = None
        self._lock = threading.Lock()
        self._switch_lock = threading.Lock()
        self._models: dict[str, tuple[Path, int]] = {}
        self._cpu_sessions: dict[str, ort.InferenceSession] = {}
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
            self.full_available = self.available and landmarks_ready(self._models_dir)
            self.requested = requested
            self.failed = False
            full = requested == "full-gpu"
            if requested == "cpu" or not self.available or (full and not self.full_available):
                if full:
                    log.warning("Full GPU unavailable. Using CPU. On Windows run run.bat --setup-only --backend full-gpu.")
                elif requested == "directml":
                    log.warning("DirectML unavailable. Using CPU. On Windows run run.bat --setup-only --backend directml.")
                with self._lock:
                    self._stop()
                return
            with self._lock:
                if self._worker is not None and full == (self._pipeline is not None):
                    return
                self._stop()
            worker = pipeline = None
            try:
                worker = DirectMLWorker()
                for path, _ in self._models.values():
                    worker.load(path)
                if full:
                    from meme_filter.gpu_landmarks import LandmarkPipeline
                    for path in landmark_paths(self._models_dir):
                        worker.load(path)
                    pipeline = LandmarkPipeline(worker, self._models_dir)
            except Exception as exc:
                self._fallback("startup", exc)
                self._close_worker(worker)
                return
            with self._lock:
                self._worker = worker
                self._pipeline = pipeline
                # In-flight CPU calls retain a local reference until run() returns.
                self._cpu_sessions.clear()

    @property
    def active(self) -> str:
        if self._pipeline is not None:
            return "full-gpu"
        return "directml" if self._worker is not None else "cpu"

    def landmarks(self, rgb, count, timestamp):
        """Return None to run the original MediaPipe pipeline on this same frame."""
        if self._pipeline is not None:
            with self._lock:
                if self._pipeline is not None:
                    try:
                        return self._pipeline.detect(rgb, count, timestamp)
                    except Exception as exc:
                        self._fallback("landmarks", exc)
        return None

    def reset_tracking(self):
        with self._lock:
            if self._pipeline is not None:
                self._pipeline.last = None

    def _stop(self):
        self._pipeline = None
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
            self._cpu_sessions.clear()

    def _cpu_session(self, name: str) -> ort.InferenceSession:
        """Called with the backend lock held, including the first retry after GPU failure."""
        if name not in self._cpu_sessions:
            path, threads = self._models[name]
            self._cpu_sessions[name] = ort.InferenceSession(
                str(path), sess_options=make_onnx_session_options(threads),
                providers=["CPUExecutionProvider"],
            )
        return self._cpu_sessions[name]

    def load(self, path: Path, num_threads: int = 2):
        """Read input metadata from the active runtime without loading a second copy."""
        with self._switch_lock, self._lock:
            self._models[path.name] = path, num_threads
            if self._worker is not None:
                try:
                    return self._worker.load(path)
                except Exception as exc:
                    self._fallback(path.name, exc)
            inp = self._cpu_session(path.name).get_inputs()[0]
            return inp.name, inp.shape

    def run(self, name: str, outputs, feed):
        with self._lock:
            if self._closed:
                raise RuntimeError("Inference backend is closed")
            if self._worker is not None:
                try:
                    return self._worker.run(name, outputs, feed)
                except Exception as exc:
                    self._fallback(name, exc)
            cpu = self._cpu_session(name)
        # CPU sessions can run concurrently, including during a hot switch.
        return cpu.run(outputs, feed)
