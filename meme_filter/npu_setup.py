"""Discover NPU devices without inference and qualify models on explicit opt-in."""
from __future__ import annotations

import logging
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading

from meme_filter import npu

log = logging.getLogger(__name__)


def detect_provider(ort):
    """Called in a disposable process. Do not compile, benchmark or stage packages here."""
    providers = ort.get_available_providers()
    if sys.platform == "darwin":
        return npu.COREML if platform.machine() == "arm64" and npu.COREML in providers else ""

    def devices():
        return {d.ep_name for d in getattr(ort, "get_ep_devices", lambda: [])()
                if d.device.type.name == "NPU"}

    native = next((p for p in (npu.OPENVINO, npu.QNN, npu.VITIS) if p in providers), None)
    if native:
        if native in devices() or (sys.platform == "win32" and npu._drivers()):
            return native
        if sys.platform == "linux" and any(Path("/dev/accel").glob("accel[0-9]*")):
            return native
        return ""
    if sys.platform == "win32" and hasattr(ort, "register_execution_provider_library"):
        for provider, pattern, library, _ in npu._WINML_EPS:
            package = npu._query_winml_package(pattern)
            if not package:
                continue
            folder = Path(package[1]) / "ExecutionProvider"
            dll = folder / library
            if not dll.is_file():
                continue
            try:
                with os.add_dll_directory(str(folder)):
                    ort.register_execution_provider_library(provider, str(dll))
                    if provider in devices():
                        return provider
            except Exception:
                log.debug("Cannot enumerate %s devices", provider, exc_info=True)
    return ""


def discover():
    if not npu.npu_platform_supported():
        return ""
    result = subprocess.run(
        [sys.executable, "-m", "meme_filter.npu_setup"], cwd=npu.ROOT, capture_output=True,
        timeout=35, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode:
        raise RuntimeError(f"Device discovery exited with code {result.returncode}")
    return next((p for p in npu.PROVIDERS if p.encode() in result.stdout.splitlines()), "")


class NpuSetup:
    """Backend changes share one lock. Detection never holds it or opens a session."""

    def __init__(self, backend, lock, save):
        self.backend = backend
        self.lock = lock
        self.save = save
        self.closed = threading.Event()
        self.provider = backend.npu_provider
        self.phase = "ready" if backend.npu_models else "detecting"
        if backend.npu_failed and backend.npu_models:
            self.phase = "failed"
        self.index = 0
        self.total = len(npu.CORE_MODELS)
        self.landmarks_attempted = False

    def needs_setup(self):
        models = self.backend.npu_models
        if not models or self.backend.npu_load_failures:
            return True
        if self.provider != npu.VITIS or self.backend.requested != "cpu" or self.landmarks_attempted:
            return False
        ready = npu.qualified_landmarks(models)
        return (npu.TUNED_HAND not in models and "hand" not in ready) or (
            os.environ.get("MEME_BOOTH_NPU_POSE") != "0"
            and npu.TUNED_POSE not in models and "pose" not in ready
        )

    def start(self):
        if self.phase == "detecting":
            threading.Thread(target=self._detect, daemon=True, name="NPU discovery").start()

    def _detect(self):
        try:
            self.provider = discover()
            self.phase = "available" if self.provider else "unavailable"
        except Exception:
            log.warning("NPU discovery failed", exc_info=True)
            self.phase = "unavailable"

    def state(self):
        phase = self.phase
        if phase == "ready" and self.backend.npu_failed:
            phase = "failed"
        return {
            "npu_setup": phase,
            "npu_available": bool(self.backend.npu_models or self.provider),
            "npu_setup_index": self.index,
            "npu_setup_total": self.total,
        }

    def request(self):
        if not self.lock.acquire(blocking=False):
            return
        if self.closed.is_set() or not self.provider or self.backend.npu_enabled:
            self.lock.release()
            return
        self.phase = "preparing"
        self.index = 0
        try:
            threading.Thread(target=self._setup, daemon=True, name="NPU setup").start()
        except RuntimeError:
            self.phase = "failed"
            self.lock.release()
            raise

    def _progress(self, index):
        if self.closed.is_set():
            raise InterruptedError("Booth closed during NPU setup")
        self.index = index
        self.phase = "checking"

    def _setup(self):
        try:
            failed = self.backend.npu_load_failures.copy()
            landmarks = failed.intersection(npu.LANDMARK_FILES)
            if not self.backend.npu_models or failed.intersection(npu.ALL_MODELS):
                if self.provider == npu.VITIS:
                    from run import ensure_npu_converter
                    ensure_npu_converter(Path(sys.executable))
                if self.closed.is_set():
                    return
                candidates = [*npu.CORE_MODELS, *sorted(landmarks)]
                self.total = len(candidates)
                status = npu.probe(only_models=candidates, include_landmarks=bool(landmarks),
                                   progress=self._progress)
                if status or self.closed.is_set():
                    self.phase = "failed"
                    return
            if self.provider == npu.VITIS and self.backend.requested == "cpu":
                from run import ensure_tuned_landmarks
                self.phase = "landmarks"
                ensure_tuned_landmarks(Path(sys.executable), recheck=failed)
                self.landmarks_attempted = True
                if self.closed.is_set():
                    return
            self.phase = "loading"
            self.backend.set_npu(True)
            if not self.backend.npu_enabled:
                self.phase = "failed"
                return
            self.phase = "ready"
            if not self.closed.is_set():
                try:
                    self.save()
                except OSError:
                    self.phase = "unsaved"
                    log.warning("Cannot save NPU preference", exc_info=True)
        except Exception:
            if not self.closed.is_set():
                log.warning("NPU setup failed", exc_info=True)
            self.phase = "failed"
        finally:
            self.lock.release()


if __name__ == "__main__":
    npu.prepare_runtime()
    import onnxruntime
    print(detect_provider(onnxruntime), flush=True)
