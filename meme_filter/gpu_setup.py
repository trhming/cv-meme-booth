"""Check the default Windows adapter and provision DirectML on explicit selection."""
from __future__ import annotations

import logging
from pathlib import Path
import subprocess
import sys
import threading

from meme_filter.directml import ROOT

log = logging.getLogger(__name__)


def supports_d3d12():
    """Probe the default adapter in a disposable process without creating a device."""
    if sys.platform != "win32":
        return False
    import ctypes
    import uuid

    ctypes.windll.kernel32.SetErrorMode(0x8003)
    create = ctypes.WinDLL("d3d12.dll").D3D12CreateDevice
    create.argtypes = (ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p)
    create.restype = ctypes.c_long
    iid = uuid.UUID("189819f1-1db6-4b57-be54-1821339b85f7").bytes_le  # ID3D12Device
    # D3D_FEATURE_LEVEL_11_0, null output pointer. S_FALSE means supported.
    return create(None, 0xB000, ctypes.create_string_buffer(iid), None) == 1


class GpuSetup:
    """Keep package installation and model export off the inference and HTTP threads."""

    def __init__(self, backend, lock, save):
        self.backend = backend
        self.lock = lock
        self.save = save
        self.closed = threading.Event()
        self.target = ""
        self.phase = "unavailable"
        if sys.platform == "win32":
            self.phase = "ready" if backend.active in ("directml", "full-gpu") else "detecting"

    def start(self):
        if self.phase == "detecting":
            threading.Thread(target=self._detect, daemon=True, name="GPU discovery").start()

    def _detect(self):
        try:
            result = subprocess.run(
                [sys.executable, "-m", "meme_filter.gpu_setup"], cwd=ROOT,
                timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            self.phase = "ready" if result.returncode == 0 else "unavailable"
        except (OSError, subprocess.TimeoutExpired):
            log.warning("GPU discovery failed", exc_info=True)
            self.phase = "unavailable"

    def request(self, target):
        if (target not in ("directml", "full-gpu") or self.closed.is_set()
                or self.phase in ("detecting", "unavailable") or not self.lock.acquire(blocking=False)):
            return
        self.target = target
        if not self.backend.available:
            self.phase = "runtime"
        elif target == "full-gpu" and not self.backend.full_available:
            self.phase = "exporting"
        else:
            self.phase = "loading"
        try:
            threading.Thread(target=self._setup, daemon=True, name="GPU setup").start()
        except RuntimeError:
            self.phase = "failed"
            self.lock.release()
            raise

    def _setup(self):
        try:
            from run import ensure_directml, ensure_gpu_landmarks

            py = Path(sys.executable)
            if self.phase == "runtime" and not self.closed.is_set():
                ensure_directml(py)
            if self.target == "full-gpu" and not self.backend.full_available and not self.closed.is_set():
                self.phase = "exporting"
                ensure_gpu_landmarks(py)
            if self.closed.is_set():
                return
            self.phase = "loading"
            self.backend.select(self.target)
            if self.backend.active != self.target:
                raise RuntimeError("GPU worker did not activate the requested mode")
        except Exception:
            log.warning("GPU setup failed", exc_info=True)
            self.phase = "failed"
            if not self.closed.is_set():
                self.backend.select("cpu")
        else:
            self.phase = "ready"
            if not self.closed.is_set():
                try:
                    self.save(self.target)
                except OSError:
                    self.phase = "unsaved"
                    log.warning("Cannot save GPU preference", exc_info=True)
        finally:
            self.lock.release()


if __name__ == "__main__":
    sys.exit(0 if supports_d3d12() else 1)
