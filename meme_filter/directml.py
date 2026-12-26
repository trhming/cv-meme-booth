"""Isolated DirectML worker. Keep launcher imports stdlib-only."""

from __future__ import annotations

import json
import mmap
import secrets
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DML_VERSION = "1.24.4"
# One float32 input or output at a time. YOLO's 1x3x640x640 input is the largest.
BUFFER_BYTES = 8 * 1024 * 1024


def runtime_dir(venv: Path) -> Path:
    return venv / f"directml-{DML_VERSION}"


class DirectMLWorker:
    """One private process and one shared tensor buffer per detector.

    The caller serializes requests. Only small control messages use stdio.
    """

    def __init__(self):
        tag = "meme-booth-" + secrets.token_hex(16)
        self._buffer = mmap.mmap(-1, BUFFER_BYTES, tagname=tag)
        self._reader = ThreadPoolExecutor(max_workers=1)
        try:
            self._process = subprocess.Popen(
                [sys.executable, "-m", "meme_filter.directml", tag],
                cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True, encoding="utf-8", creationflags=subprocess.CREATE_NO_WINDOW,
            )
        except Exception:
            self._buffer.close()
            self._reader.shutdown()
            raise

    def _request(self, message: dict, timeout: float):
        proc = self._process
        proc.stdin.write(json.dumps(message) + "\n")
        proc.stdin.flush()
        line = self._reader.submit(proc.stdout.readline).result(timeout=timeout)
        if not line:
            raise RuntimeError(f"GPU worker exited (code {proc.poll()})")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    def load(self, path: Path):
        self._request({"load": str(path.resolve())}, timeout=30)

    def run(self, name, outputs, feed):
        import numpy as np

        (key, tensor), = feed.items()
        if tensor.dtype != np.float32 or tensor.nbytes > BUFFER_BYTES:
            raise ValueError("Unsupported DirectML input")
        np.copyto(np.ndarray(tensor.shape, np.float32, buffer=self._buffer), tensor)
        reply = self._request(
            {"model": name, "key": key, "shape": tensor.shape, "outputs": outputs}, timeout=3
        )
        # Copy before releasing the lock. Another model can reuse this buffer immediately.
        result = np.ndarray(tuple(reply["shape"]), np.float32, buffer=self._buffer).copy()
        return [result]

    def close(self):
        proc = self._process
        try:
            proc.stdin.close()
            proc.wait(timeout=0.5)
        except (OSError, subprocess.TimeoutExpired):
            proc.kill()
            proc.wait()
        finally:
            self._reader.shutdown()
            proc.stdout.close()
            self._buffer.close()


def _serve(tag: str):
    # Only this child imports the optional wheel. The parent keeps its CPU runtime.
    sys.path.insert(0, str(runtime_dir(Path(sys.prefix))))
    import numpy as np
    import onnxruntime as ort
    from meme_filter.onnx_utils import make_onnx_session_options

    provider = "DmlExecutionProvider"
    if provider not in ort.get_available_providers():
        raise RuntimeError("DirectML provider unavailable")
    sessions = {}
    shared = mmap.mmap(-1, BUFFER_BYTES, tagname=tag)
    for line in sys.stdin:
        msg = json.loads(line)
        if "load" in msg:
            opts = make_onnx_session_options(2)
            opts.enable_mem_pattern = False
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            session = ort.InferenceSession(
                msg["load"], sess_options=opts, providers=[provider, "CPUExecutionProvider"]
            )
            if session.get_providers()[0] != provider:
                raise RuntimeError("DirectML initialization fell back to CPU")
            session.disable_fallback()
            sessions[Path(msg["load"]).name] = session
            reply = {}
        else:
            tensor = np.ndarray(tuple(msg["shape"]), np.float32, buffer=shared)
            result, = sessions[msg["model"]].run(msg["outputs"], {msg["key"]: tensor})
            if result.dtype != np.float32 or not np.isfinite(result).all():
                raise ValueError("Invalid DirectML output")
            np.copyto(np.ndarray(result.shape, np.float32, buffer=shared), result)
            reply = {"shape": result.shape}
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    try:
        _serve(sys.argv[1])
    except Exception as exc:
        print(json.dumps({"error": str(exc)}), flush=True)
        sys.exit(1)
