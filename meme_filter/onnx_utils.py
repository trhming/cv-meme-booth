"""CPU inference with independent DirectML and NPU workers."""

from __future__ import annotations

import logging
import sys
import threading
from pathlib import Path

import onnxruntime as ort

from meme_filter.npu import (
    LANDMARK_FILES, LANDMARK_GROUPS, TUNED_HAND, VITIS, model_path, qualified, qualified_landmarks,
    tuned_hand_ready,
)
from meme_filter.directml import BACKENDS, ROOT, DirectMLWorker, ModelError, landmark_paths, landmarks_ready, runtime_dir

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
    """Serialize requests per worker while allowing GPU and NPU inference to overlap."""

    def __init__(self, requested: str = "cpu", models_dir: Path = ROOT / "models", *, npu=False):
        self._models_dir = models_dir
        # When both are needed, acquire the base lock before the NPU lock.
        self._lock = threading.Lock()
        self._npu_lock = threading.Lock()
        self._switch_lock = threading.RLock()
        self._models: dict[str, tuple[Path, int]] = {}
        self._cpu_sessions: dict[str, ort.InferenceSession] = {}
        self._worker = self._pipeline = None
        self._gpu_deferred = set()
        self._npu_worker = self._npu_pipeline = None
        self._hand_pipeline = None
        self._npu_inputs = {}
        self.npu_failed = False
        self._closed = False
        self.npu_models = {}
        self.select("cpu" if requested == "npu" else requested)
        if npu or requested == "npu":
            self.set_npu(True)

    def _eligible(self):
        models = dict(qualified(self._models_dir))
        # Vitis partitions YOLO around the attention block and detection head.
        # Leave that work on DirectML rather than moving the tail back to CPU.
        if self._worker is not None and models.get("yolo11n.onnx") == VITIS:
            del models["yolo11n.onnx"]
        ready = qualified_landmarks(models, self._models_dir)
        for group, files in LANDMARK_GROUPS.items():
            if group not in ready:
                for name in files:
                    models.pop(name, None)
        if (self.requested == "cpu" and VITIS in models.values() and "hand" not in ready
                and tuned_hand_ready(self._models_dir)):
            models[TUNED_HAND] = VITIS
        return models

    @property
    def npu_enabled(self):
        return self._npu_worker is not None

    def set_npu(self, enabled: bool):
        """Change only the overlay. Keep the base backend available for retries."""
        with self._switch_lock:
            if self._closed:
                raise RuntimeError("Inference backend is closed")
            self.npu_failed = False
            if not enabled:
                with self._lock, self._npu_lock:
                    self._stop_npu()
                return
            if self.npu_enabled:
                return
            self.npu_models = self._eligible()
            if not self.npu_models:
                log.warning("No eligible NPU models. Run setup with --setup-only --npu.")
                return
            worker = pipeline = hand_pipeline = None
            inputs = {}
            try:
                worker = DirectMLWorker(npu=True)
                for name, provider in self.npu_models.items():
                    try:
                        info = worker.load_info(model_path(self._models_dir, name))
                        if info["provider"] != provider:
                            raise ModelError("NPU provider changed. Repeat NPU setup.")
                        inputs[name] = info["input_name"], info["input_shape"]
                    except ModelError as exc:
                        log.warning("Skipping NPU model %s: %s", name, exc)
                groups = qualified_landmarks(inputs)
                incomplete = [name for kind, files in LANDMARK_GROUPS.items() if kind not in groups
                              for name in files if name in inputs]
                if incomplete:
                    worker.unload(incomplete)
                    for name in incomplete:
                        inputs.pop(name)
                if groups:
                    from meme_filter.gpu_landmarks import LandmarkPipeline
                    pipeline = LandmarkPipeline(worker, self._models_dir, groups=groups)
                if TUNED_HAND in inputs:
                    try:
                        from meme_filter.gpu_landmarks import LandmarkPipeline
                        from meme_filter.guarded_hands import CpuHands, GuardedHands, SharedHandWorker

                        adapter = GuardedHands(CpuHands(self._models_dir), SharedHandWorker(self, worker))
                        hand_pipeline = LandmarkPipeline(adapter, self._models_dir, groups=("hand",))
                    except Exception as exc:
                        log.warning("Using MediaPipe hands: %s", exc)
                        inputs.pop(TUNED_HAND)
                        worker.unload([TUNED_HAND])
                if not inputs:
                    raise RuntimeError("No usable NPU sessions")
            except Exception as exc:
                self._close_worker(worker)
                self.npu_failed = True
                log.warning("NPU initialization failed. Keeping %s: %s", self.active, exc)
                return
            with self._lock, self._npu_lock:
                self._npu_inputs = inputs
                self._npu_worker = worker
                self._npu_pipeline = pipeline
                self._hand_pipeline = hand_pipeline
                for name in inputs:
                    self._cpu_sessions.pop(name, None)
                # Destroying one live DirectML session can invalidate other sessions
                # on the same device. Rebuild the GPU worker without duplicate models.
                release = set(inputs).intersection(self._models)
                if pipeline is not None and self._pipeline is not None:
                    release.update(set(inputs).intersection(LANDMARK_FILES))
                rebuild = self._worker is not None and bool(release - self._gpu_deferred)
                if rebuild:
                    self._stop()
            if rebuild:
                self._select_base(self.requested)

    def _stop_npu(self, error=None):
        if error is not None:
            self.npu_failed = True
            log.warning("NPU failed. Retrying on %s: %s", self.active, error)
        if self._npu_pipeline is not None and self._pipeline is not None:
            self._pipeline.last = None
        self._npu_pipeline = None
        self._hand_pipeline = None
        self._npu_inputs = {}
        worker, self._npu_worker = self._npu_worker, None
        self._close_worker(worker)

    def select(self, requested: str):
        """Prepare a replacement in the control thread while CPU detection continues."""
        if requested == "npu":
            self.set_npu(True)
            return
        with self._switch_lock:
            self._select_base(requested)
            eligible = self._eligible()
            if eligible != self.npu_models:
                restart = self.npu_enabled
                if restart:
                    self.set_npu(False)
                self.npu_models = eligible
                if restart and eligible:
                    self.set_npu(True)

    def _select_base(self, requested):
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
                if requested in ("directml", "full-gpu"):
                    log.warning("%s unavailable. Using CPU. Run setup with --backend %s.", requested, requested)
                with self._lock:
                    self._stop()
                return
            with self._lock:
                if self._worker is not None and full == (self._pipeline is not None):
                    return
                self._stop()
                deferred = set(self._models).intersection(self._npu_inputs)
            worker = pipeline = None
            try:
                worker = DirectMLWorker()
                for name, (path, _) in self._models.items():
                    if name not in deferred:
                        worker.load(path)
                if full:
                    from meme_filter.gpu_landmarks import LandmarkPipeline
                    for path in landmark_paths(self._models_dir):
                        if path.name in self._npu_inputs:
                            deferred.add(path.name)
                        else:
                            worker.load(path)
                    pipeline = LandmarkPipeline(worker, self._models_dir)
            except Exception as exc:
                self._fallback("startup", exc)
                self._close_worker(worker)
                return
            with self._lock:
                self._gpu_deferred = deferred
                self._worker = worker
                self._pipeline = pipeline
                self._cpu_sessions.clear()

    @property
    def npu_landmark_groups(self):
        models = self._npu_inputs if self.npu_enabled else self.npu_models
        groups = qualified_landmarks(models)
        return groups | {"hand"} if TUNED_HAND in models else groups

    @property
    def npu_landmarks_available(self) -> bool:
        return bool(self.npu_landmark_groups)

    @property
    def npu_model_count(self) -> int:
        return len(self._npu_inputs if self.npu_enabled else self.npu_models)

    @property
    def npu_provider(self) -> str:
        return next(iter(self.npu_models.values()), "")

    @property
    def has_landmark_pipeline(self) -> bool:
        return self._pipeline is not None or self._npu_pipeline is not None

    @property
    def active(self) -> str:
        if self._pipeline is not None:
            return "full-gpu"
        return "directml" if self._worker is not None else "cpu"

    def landmarks(self, rgb, count, timestamp):
        """None delegates a group to MediaPipe. Empty lists mean no detection."""
        if not self.has_landmark_pipeline:
            return None
        with self._lock:
            result = [None, None, None]
            if self._npu_pipeline is not None:
                try:
                    with self._npu_lock:
                        result = self._npu_pipeline.detect(rgb, count, timestamp)
                except Exception as exc:
                    with self._npu_lock:
                        self._stop_npu(exc)
            remaining = {kind for kind, data in zip(LANDMARK_GROUPS, result) if data is None}
            if self._pipeline is not None and remaining:
                try:
                    for kind in remaining:
                        for name in LANDMARK_GROUPS[kind]:
                            if name in self._gpu_deferred:
                                self._worker.load(model_path(self._models_dir, name))
                                self._gpu_deferred.remove(name)
                    gpu = self._pipeline.detect(rgb, count, timestamp, remaining)
                    result = [g if n is None else n for n, g in zip(result, gpu)]
                except Exception as exc:
                    self._fallback("landmarks", exc)
            return result if any(item is not None for item in result) else None

    @property
    def parallel_hands(self):
        return self._hand_pipeline if self.requested == "cpu" else None

    def detect_hands(self, pipeline, rgb, timestamp):
        """An obsolete or failed tracker returns None for same-frame MediaPipe recovery."""
        if pipeline is not self.parallel_hands:
            return None
        try:
            hands = pipeline.detect(rgb, 1, timestamp)[1]
            if not pipeline.worker.failures:
                return hands
        except Exception as exc:
            log.warning("Hand tracking failed. Retrying with MediaPipe: %s", exc)
        with self._lock, self._npu_lock:
            if self._hand_pipeline is pipeline:
                self._hand_pipeline = None
                self._npu_inputs.pop(TUNED_HAND, None)
        return None

    def reset_tracking(self):
        with self._lock, self._npu_lock:
            if self._hand_pipeline is not None:
                self._hand_pipeline.last = None
            if self._npu_pipeline is not None:
                self._npu_pipeline.last = None
            if self._pipeline is not None:
                self._pipeline.last = None

    def _stop(self):
        self._pipeline = None
        self._gpu_deferred.clear()
        worker, self._worker = self._worker, None
        self._close_worker(worker)

    @staticmethod
    def _close_worker(worker):
        if worker is not None:
            try:
                worker.close()
            except Exception:
                log.exception("Could not close inference worker")

    def _fallback(self, name: str, exc: Exception):
        self.failed = True
        log.warning("%s failed (%s, %s: %s). Switching GPU models to CPU.",
                    self.requested, name, type(exc).__name__, exc)
        self._stop()

    def close(self):
        with self._switch_lock, self._lock, self._npu_lock:
            self._closed = True
            self._stop_npu()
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
            if path.name in self._npu_inputs:
                if self._worker is not None:
                    self._gpu_deferred.add(path.name)
                return self._npu_inputs[path.name]
            if self._worker is not None:
                try:
                    return self._worker.load(path)
                except Exception as exc:
                    self._fallback(path.name, exc)
            inp = self._cpu_session(path.name).get_inputs()[0]
            return inp.name, inp.shape

    def can_overlap(self, first: str, second: str) -> bool:
        inputs = self._npu_inputs
        return self._worker is not None and (first in inputs) != (second in inputs)

    def run(self, name: str, outputs, feed):
        # A worker owns one shared buffer. Never wait for another device while
        # holding the NPU buffer, including when retrying a failed request.
        while True:
            on_npu = name in self._npu_inputs
            with self._npu_lock if on_npu else self._lock:
                if self._closed:
                    raise RuntimeError("Inference backend is closed")
                if on_npu != (name in self._npu_inputs):
                    continue  # Routing changed while waiting for the worker.
                if not on_npu:
                    if self._worker is not None:
                        try:
                            if name in self._gpu_deferred:
                                self._worker.load(self._models[name][0])
                                self._gpu_deferred.remove(name)
                            return self._worker.run(name, outputs, feed)
                        except Exception as exc:
                            self._fallback(name, exc)
                    cpu = self._cpu_session(name)
                    break
                worker = self._npu_worker
                try:
                    return worker.run(name, outputs, feed)
                except Exception as exc:
                    failure = exc

            with self._lock, self._npu_lock:
                if worker is not self._npu_worker or name not in self._npu_inputs:
                    continue
                if isinstance(failure, ModelError) and len(self._npu_inputs) > 1:
                    self._npu_inputs.pop(name)
                    log.warning("NPU model %s failed. Retrying on %s: %s", name, self.active, failure)
                else:
                    self._stop_npu(failure)
        # CPU sessions can run concurrently, including during a hot switch.
        return cpu.run(outputs, feed)
