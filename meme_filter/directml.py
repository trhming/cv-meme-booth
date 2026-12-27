"""Isolated DirectML worker. Keep launcher imports stdlib-only."""

from __future__ import annotations

import json
import mmap
import os
import secrets
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DML_VERSION = "1.24.4"
BACKENDS = ("cpu", "directml", "full-gpu", "npu", "auto")
LANDMARK_MODELS = ("face_detector", "face_landmarks_detector", "face_blendshapes",
                   "hand_detector", "hand_landmarks_detector", "pose_detector", "pose_landmarks_detector")


def landmark_paths(models: Path):
    return [models / "full-gpu-v1" / (name + ".onnx") for name in LANDMARK_MODELS]


def landmarks_ready(models: Path, group: str | None = None) -> bool:
    if group is not None:
        try:
            task = "pose_landmarker_full" if group == "pose" else f"{group}_landmarker"
            stamp = (models / f"{task}.task").stat().st_mtime_ns
            files = [p for p in landmark_paths(models) if p.name.startswith(group + "_")]
            return bool(files) and all(p.stat().st_mtime_ns >= stamp and p.stat().st_size for p in files)
        except OSError:
            return False
    try:
        source_time = max((models / f"{name}.task").stat().st_mtime_ns for name in
                          ("face_landmarker", "hand_landmarker", "pose_landmarker_full"))
        return all(p.stat().st_mtime_ns >= source_time and p.stat().st_size for p in landmark_paths(models))
    except OSError:
        return False


# One float32 input or output at a time. YOLO's 1x3x640x640 input is the largest.
BUFFER_BYTES = 8 * 1024 * 1024


def runtime_dir(venv: Path) -> Path:
    return venv / f"directml-{DML_VERSION}"


class ModelError(RuntimeError):
    """A single session failed, but the worker can still serve other models."""


class DirectMLWorker:
    """One private process and one shared tensor buffer per detector.

    The caller serializes requests. Only small control messages use stdio.
    """

    def __init__(self, *, npu=False):
        self.npu = npu
        extra = {}
        if sys.platform == "win32":
            tag = "meme-booth-" + secrets.token_hex(16)
            self._buffer = mmap.mmap(-1, BUFFER_BYTES, tagname=tag)
            extra["creationflags"] = subprocess.CREATE_NO_WINDOW
        else:
            with tempfile.TemporaryFile() as f:
                f.truncate(BUFFER_BYTES)
                self._buffer = mmap.mmap(f.fileno(), BUFFER_BYTES)
                fd = os.dup(f.fileno())
            tag = str(fd)
            extra["pass_fds"] = (fd,)
        self._reader = ThreadPoolExecutor(max_workers=1)
        try:
            # Follow multiprocessing.popen_spawn_win32. Keep the handle to
            # the actual worker so timeout recovery can terminate a hung DLL.
            exe, env = sys.executable, None
            if sys.platform == "win32" and sys.prefix != sys.base_prefix:
                exe = sys._base_executable
                env = dict(os.environ, __PYVENV_LAUNCHER__=sys.executable)
            self._process = subprocess.Popen(
                [exe, "-m", "meme_filter.directml", tag, "npu" if npu else "dml"], env=env,
                stderr=subprocess.DEVNULL if npu else None,
                cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True, encoding="utf-8", **extra,
            )
        except Exception:
            self._buffer.close()
            self._reader.shutdown()
            raise
        finally:
            if sys.platform != "win32":
                os.close(fd)

    def _request(self, message: dict, timeout: float):
        proc = self._process
        proc.stdin.write(json.dumps(message) + "\n")
        proc.stdin.flush()
        line = self._reader.submit(proc.stdout.readline).result(timeout=timeout)
        if not line:
            raise RuntimeError(f"Inference worker exited (code {proc.poll()})")
        reply = json.loads(line)
        if "model_error" in reply:
            raise ModelError(reply["model_error"])
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    def unload(self, names):
        self._request({"unload": list(names)}, timeout=3)

    def load_info(self, path: Path) -> dict:
        return self._request({"load": str(path.resolve())}, timeout=45 if self.npu else 30)

    def load(self, path: Path):
        reply = self.load_info(path)
        return reply["input_name"], reply["input_shape"]

    def inspect_model(self, path: Path, timeout: float = 45, *, trial: Path | None = None):
        request = {"inspect": str(path.resolve())}
        if trial is not None:
            request["trial"] = str(trial.resolve())
        return self._request(request, timeout=timeout)

    def run(self, name, outputs, feed, *, compact_pose=False):
        import numpy as np

        (key, tensor), = feed.items()
        if tensor.dtype != np.float32 or tensor.nbytes > BUFFER_BYTES:
            raise ValueError("Unsupported inference input")
        np.copyto(np.ndarray(tensor.shape, np.float32, buffer=self._buffer), tensor)
        request = {"model": name, "key": key, "shape": tensor.shape, "outputs": outputs}
        if compact_pose:
            request["compact_pose"] = True
        reply = self._request(request, timeout=3)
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


def _serve(tag: str, npu: bool, control):
    # Only this child imports the optional wheel. The parent keeps its CPU runtime.
    if npu:
        from meme_filter.npu import open_session, prepare_runtime, verified_session
        prepare_runtime()
    else:
        sys.path.insert(0, str(runtime_dir(Path(sys.prefix))))
    import numpy as np
    import onnxruntime as ort
    from meme_filter.onnx_utils import make_onnx_session_options

    provider = "DmlExecutionProvider"
    if not npu and provider not in ort.get_available_providers():
        raise RuntimeError("DirectML provider unavailable")
    sessions = {}
    finite = np.empty(0, dtype=bool)
    shared = (mmap.mmap(-1, BUFFER_BYTES, tagname=tag) if sys.platform == "win32"
              else mmap.mmap(int(tag), BUFFER_BYTES))
    for line in sys.stdin:
        msg = json.loads(line)
        if "unload" in msg and npu:
            for name in msg["unload"]:
                sessions.pop(name, None)
            reply = {}
        elif "inspect" in msg and npu:
            path = Path(msg["inspect"])
            session, reply = verified_session(path, trial=Path(msg["trial"]) if "trial" in msg else None)
            sessions[path.name] = session
        elif "load" in msg and npu:
            path = Path(msg["load"])
            try:
                sessions[path.name], reply = open_session(path)
            except Exception as exc:
                reply = {"model_error": str(exc)}
        elif "load" in msg:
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
            inp = session.get_inputs()[0]
            reply = {"input_name": inp.name, "input_shape": inp.shape}
            del session, inp
        else:
            tensor = np.ndarray(tuple(msg["shape"]), np.float32, buffer=shared)
            name = msg["model"]
            try:
                result, = sessions[name].run(msg["outputs"], {msg["key"]: tensor})
                if result.size > finite.size:
                    finite = np.empty(result.size, dtype=bool)
                check = finite[:result.size].reshape(result.shape)
                if result.dtype != np.float32 or not np.isfinite(result, out=check).all():
                    raise ValueError("Invalid inference output")
                if msg.get("compact_pose"):
                    from meme_filter.gpu_landmarks import compact_pose
                    result = compact_pose(result)
                np.copyto(np.ndarray(result.shape, np.float32, buffer=shared), result)
                reply = {"shape": result.shape}
                del result
            except Exception as exc:
                sessions.pop(name, None)
                reply = {"model_error": str(exc)}
        print(json.dumps(reply), flush=True, file=control)


if __name__ == "__main__":
    # Native providers may log to stdout. Keep the protocol on a private handle.
    control = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    try:
        _serve(sys.argv[1], sys.argv[2] == "npu", control)
    except Exception as exc:
        print(json.dumps({"error": str(exc)}), flush=True, file=control)
        sys.exit(1)
