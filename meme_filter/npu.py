"""Cross-platform NPU qualification and runtime loader.

Native runtimes and Windows ML plugin EPs are imported only inside isolated
worker processes so the main CPU runtime stays unaffected.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
from functools import lru_cache
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from meme_filter.directml import LANDMARK_MODELS, ROOT, DirectMLWorker, landmarks_ready

CORE_MODELS = (
    "libreface_au_encoder.onnx",
    "enet_b0_8_va_mtl.onnx",
    "face_lens_student.onnx",
    "yolo11n.onnx",
)
MODELS = CORE_MODELS
LENS = "face_lens_student.onnx"
LANDMARK_FILES = tuple(f"{name}.onnx" for name in LANDMARK_MODELS)
LANDMARK_GROUPS = {
    kind: tuple(name for name in LANDMARK_FILES if name.startswith(kind + "_"))
    for kind in ("face", "hand", "pose")
}
ALL_MODELS = CORE_MODELS + LANDMARK_FILES

TUNED_POSE = "pose_landmarks_tail194_v1.onnx"
TUNED_HAND = "hand_landmarks_tuned_v1.onnx"
REPORT = ROOT / "profiles" / "npu-v1.json"
RUNTIME = Path(sys.prefix) / "npu-runtime"
CACHE = Path(sys.prefix) / "npu-cache"

VITIS = "VitisAIExecutionProvider"
COREML = "CoreMLExecutionProvider"
OPENVINO = "OpenVINOExecutionProvider"
QNN = "QNNExecutionProvider"
PROVIDERS = (VITIS, OPENVINO, COREML, QNN)

_WINML_EPS = (
    (VITIS, "WindowsWorkload.EP.AMD.VitisAI.Framework.*", "onnxruntime_vitisai_ep.dll", True),
    (OPENVINO, "WindowsWorkload.EP.Intel.OpenVINO.*", "onnxruntime_providers_openvino.dll", False),
    (QNN, "WindowsWorkload.EP.Qualcomm.QNN.*", "onnxruntime_providers_qnn.dll", False),
)

_plugin: str | None = None
_dll_dir = None


def npu_platform_supported() -> bool:
    """Return True on platforms with a supported NPU backend target."""
    if sys.platform in ("win32", "linux"):
        return True
    return sys.platform == "darwin" and platform.machine() == "arm64"


def model_path(models_dir: Path, name: str) -> Path:
    """Resolve a core or exported landmark ONNX model path under models_dir."""
    if name in LANDMARK_FILES:
        return models_dir / "full-gpu-v1" / name
    return models_dir / name


def _safe_npu_dir(path: Path) -> Path:
    """Return a space-free path on Windows so Peano/aiecompiler VFS does not fail."""
    path.mkdir(parents=True, exist_ok=True)
    if sys.platform != "win32":
        return path
    resolved = str(path.resolve())
    if " " not in resolved:
        return path.resolve()
    buf_len = ctypes.windll.kernel32.GetShortPathNameW(resolved, None, 0)
    if buf_len > 0:
        buf = ctypes.create_unicode_buffer(buf_len)
        if ctypes.windll.kernel32.GetShortPathNameW(resolved, buf, buf_len) > 0 and " " not in buf.value:
            return Path(buf.value)
    fallback_root = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()) / "cv_meme_booth_npu" / path.name
    fallback_root.mkdir(parents=True, exist_ok=True)
    resolved_fb = str(fallback_root.resolve())
    if " " not in resolved_fb:
        return fallback_root.resolve()
    return path.resolve()


# Bump when the calibration set, preprocessing or quantization recipe changes.
RECIPE = "aligned-v2"


def _drivers():
    """Use version information only, never hardware serial numbers."""
    versions = []
    if sys.platform == "win32":
        import winreg
        root = r"SYSTEM\CurrentControlSet\Control\Class\{f01a9d53-3ff6-48d2-9f97-c8a7004be10c}"
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, root) as key:
                for index in range(winreg.QueryInfoKey(key)[0]):
                    name = winreg.EnumKey(key, index)
                    if name.isdigit():
                        try:
                            with winreg.OpenKey(key, name) as device:
                                versions.append(winreg.QueryValueEx(device, "DriverVersion")[0])
                        except OSError:
                            continue
        except OSError:
            pass
    elif sys.platform == "linux":
        for module in Path("/sys/class/accel").glob("accel*/device/driver/module"):
            for field in ("version", "srcversion"):
                try:
                    versions.append((module / field).read_text().strip())
                except OSError:
                    continue
    return sorted(versions)


@lru_cache(maxsize=1)
def _runtime_versions():
    """Capture the initial provider list before registering any Windows ML plugin."""
    import onnxruntime as ort

    versions = [ort.__version__, ort.get_available_providers(), ort.get_build_info()]
    if sys.platform == "win32" and hasattr(ort, "register_execution_provider_library"):
        for _, pattern, _, _ in _WINML_EPS:
            package = _query_winml_package(pattern)
            if package:
                versions.append(package[0])
                break
    return versions


def _runtime_key(path: Path):
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    digest.update(json.dumps([fingerprint(path), _runtime_versions()]).encode())
    return digest.hexdigest()[:24]


def trial_key(path: Path) -> str:
    return "trial-" + _runtime_key(path)


def _model_cache(path: Path) -> tuple[Path, str]:
    """Return (cache_root, cache_key) for persistent compiled NPU artifacts."""
    cache_root = _safe_npu_dir(CACHE)
    cache_key = f"{path.stem}-{_runtime_key(path)}"
    return cache_root, cache_key


def _stage_winml_ep(src_dir: Path, ep_name: str, version: str) -> Path:
    """Stage a WindowsApps EP directory into a local space-free folder.

    AMD's Peano compiler fails to load its VFS when registered directly from
    C:\\Program Files\\WindowsApps\\. Staging into .venv/npu-runtime avoids that.
    """
    safe_runtime = _safe_npu_dir(RUNTIME)
    safe_version = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in version) or "default"
    stage_parent = safe_runtime / ep_name.lower().replace("executionprovider", "-ep")
    target = stage_parent / safe_version
    marker = target / ".staged"
    if marker.is_file() and marker.read_text(encoding="utf-8").strip() == version:
        return target
    stage_parent.mkdir(parents=True, exist_ok=True)
    tmp_target = stage_parent / f".staging-{safe_version}-{os.getpid()}"
    if tmp_target.exists():
        shutil.rmtree(tmp_target, ignore_errors=True)
    shutil.copytree(src_dir, tmp_target)
    (tmp_target / ".staged").write_text(version, encoding="utf-8")
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)
    try:
        tmp_target.replace(target)
    except OSError:
        # Another worker may have staged the exact same version concurrently.
        shutil.rmtree(tmp_target, ignore_errors=True)
        if not marker.is_file():
            raise
    return target


@lru_cache(maxsize=4)
def _query_winml_package(pattern: str) -> tuple[str, str] | None:
    """Return (version, install_location) for the newest matching AppX EP package."""
    script = (
        f"$p = Get-AppxPackage '{pattern}' | Sort-Object Version -Descending | Select-Object -First 1; "
        "if ($p) { \"$($p.Version)|$($p.InstallLocation)\" }"
    )
    try:
        out = subprocess.check_output(
            ["powershell.exe", "-NonInteractive", "-NoProfile", "-Command", script],
            text=True,
            timeout=10,
            creationflags=subprocess.CREATE_NO_WINDOW,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None
    if not out or "|" not in out:
        return None
    version, location = out.split("|", 1)
    if not location:
        return None
    return version.strip(), location.strip()


def prepare_runtime():
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetErrorMode(0x8003)
    if RUNTIME.is_dir():
        sys.path.insert(0, str(RUNTIME))
    # Allow onnxruntime.quantization to import onnx from the optional converter folder.
    convert_dir = Path(sys.prefix) / "gpu-convert"
    if convert_dir.is_dir() and str(convert_dir) not in sys.path:
        sys.path.append(str(convert_dir))
    cache_root = _safe_npu_dir(CACHE)
    os.chdir(cache_root)


def _uses_vitis(ort) -> bool:
    """Return True when VitisAIExecutionProvider is the selected backend."""
    available = _runtime_versions()[1] if _plugin else ort.get_available_providers()
    if sys.platform == "darwin" and platform.machine() == "arm64" and COREML in available:
        return False
    if OPENVINO in available or QNN in available:
        return False
    if VITIS in available:
        return True
    if sys.platform == "win32" and hasattr(ort, "register_execution_provider_library"):
        if _plugin is not None:
            return _plugin == VITIS
        return _query_winml_package(_WINML_EPS[0][1]) is not None
    return False


def _qdq_path(path: Path, key: str) -> Path:
    models_cache = _safe_npu_dir(CACHE) / "models"
    models_cache.mkdir(parents=True, exist_ok=True)
    return models_cache / f"{key}-qdq.onnx"


# Keep validation photos out of INT8 calibration, including the held-cup case.
VALIDATION = ("hide_the_pain_harold.jpg", "the_rock_eyebrow.png", "speed_trying_not_to_laugh.jpg",
              "shocked_black_guy.jpg", "roll_safe.jpg", "absolute_cinema.jpg")


def _landmark_samples(src, photos):
    """Replay the exported tracker on CPU to collect real ROIs and blendshape inputs."""
    import cv2
    import onnxruntime as ort
    from meme_filter.gpu_landmarks import LandmarkPipeline
    from meme_filter.onnx_utils import make_onnx_session_options

    group = src.name.split("_")[0]
    sessions, feeds = {}, []

    class Capture:
        def run(self, name, outputs, feed):
            if name == src.name:
                feeds.append({key: value.copy() for key, value in feed.items()})
            if name not in sessions:
                sessions[name] = ort.InferenceSession(
                    str(src.parent / name), sess_options=make_onnx_session_options(2),
                    providers=["CPUExecutionProvider"])
            return sessions[name].run(outputs, feed)

    tracker = LandmarkPipeline(Capture(), src.parent.parent, groups=(group,))
    for photo in photos:
        image = cv2.imread(str(photo))
        if image is None:
            continue
        h, w = image.shape[:2]
        if w > 480:
            image = cv2.resize(image, (480, max(1, int(480 * h / w))), interpolation=cv2.INTER_AREA)
        tracker.detect(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), 1, None, (group,))
    if len(feeds) < 3:
        raise ValueError(f"Insufficient {group} samples ({len(feeds)})")
    return feeds


def _samples(src: Path, input_name: str, shape: list[int], *, validation=False):
    """Use the same face alignment and letterboxing as the live detector."""
    import cv2
    import numpy as np
    from contextlib import ExitStack

    assets = ROOT / "packs" / "classic" / "assets"
    photos = ([assets / name for name in VALIDATION] if validation else
              sorted(p for p in assets.glob("*.jpg") if p.name not in VALIDATION))
    if src.name in LANDMARK_FILES:
        return _landmark_samples(src, photos)
    samples = []
    with ExitStack() as stack:
        if src.name in CORE_MODELS[:3]:
            import mediapipe as mp
            from mediapipe.tasks.python import vision, BaseOptions
            from meme_filter.face_expression import (
                _to_imagenet_nchw, align_face_libreface, crop_face_lens, crop_face_tight,
            )
            crop = (align_face_libreface, crop_face_tight, crop_face_lens)[CORE_MODELS.index(src.name)]
            opts = vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(src.parent / "face_landmarker.task"),
                                         delegate=BaseOptions.Delegate.CPU))
            detector = stack.enter_context(vision.FaceLandmarker.create_from_options(opts))
        for photo in photos:
            img = cv2.imread(str(photo))
            if img is None:
                continue
            if src.name in CORE_MODELS[:3]:
                if not validation and src.name == "libreface_au_encoder.onnx":
                    # Include a wider range of background intensities as well as aligned crops.
                    samples.append({input_name: _to_imagenet_nchw(cv2.resize(img, (224, 224)))})
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                if not result.face_landmarks:
                    continue
                face = crop(img, [(p.x, p.y, p.z) for p in result.face_landmarks[0]])
                if face is None:
                    continue
                tensor = _to_imagenet_nchw(face)
            elif src.name == "yolo11n.onnx":
                from meme_filter.yolo_cup import _letterbox
                padded, *_ = _letterbox(img, shape[2])
                rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
                tensor = (rgb.astype(np.float32) * (1 / 255)).transpose(2, 0, 1)[None]
            else:
                raise ValueError(f"Unsupported model {src.name}")
            samples.append({input_name: np.ascontiguousarray(tensor)})
    if len(samples) < 3:
        raise ValueError("Insufficient bundled samples for NPU qualification")
    return samples


def _prepare_vitis_qdq(src: Path, key: str) -> Path:
    """Create or reuse a static INT8 QDQ ONNX model for AMD AIE2P DPU compilation."""
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    from meme_filter import npu_lens

    target = _qdq_path(src, key)
    if (target.is_file() and target.stat().st_size > 0
            and (src.name != LENS or npu_lens.tail_path(target).is_file())):
        return target

    model = onnx.load(str(src))
    per_channel_landmark = src.name in ("hand_landmarks_detector.onnx", "pose_landmarks_detector.onnx",
                                        "pose_detector.onnx")
    if per_channel_landmark:
        # Per-axis DequantizeLinear requires opset 13. Preserve FP32 output heads.
        model = onnx.version_converter.convert_version(model, 13)
    if src.name == "face_blendshapes.onnx":
        # Vitis requires explicit axes even when ONNX defaults to all axes.
        sizes = {t.name: t.dims[0] for t in model.graph.initializer if len(t.dims) == 1}
        for index, node in enumerate(model.graph.node):
            if node.op_type == "Slice" and len(node.input) == 3:
                axes = list(range(sizes[node.input[1]]))
                key = f"slice_axes_{index}"
                model.graph.initializer.append(onnx.helper.make_tensor(key, onnx.TensorProto.INT64, [len(axes)], axes))
                node.input.append(key)
    for inp_v in model.graph.input:
        for dim in inp_v.type.tensor_type.shape.dim:
            if dim.dim_param:
                dim.ClearField("dim_param")
                dim.dim_value = 1

    tmp_static = target.with_name(f".static-{os.getpid()}-{target.name}")
    tmp_qdq = target.with_name(f".tmp-{os.getpid()}-{target.name}")
    try:
        onnx.save(model, str(tmp_static))
        if src.name == LENS:
            # Only the tongue head is consumed. Fold constant FP16 weight casts before QDQ.
            from onnx.utils import Extractor
            model = Extractor(model).extract_model([model.graph.input[0].name], ["tongue"])
            onnx.save(model, str(tmp_static))
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            opts.optimized_model_filepath = str(tmp_qdq)
            ort.InferenceSession(str(tmp_static), sess_options=opts, providers=["CPUExecutionProvider"])
            os.replace(tmp_qdq, tmp_static)
        cpu = ort.InferenceSession(str(tmp_static), providers=["CPUExecutionProvider"])
        inp = cpu.get_inputs()[0]
        shape = [dim if isinstance(dim, int) and dim > 0 else 1 for dim in inp.shape]
        samples = _samples(src, inp.name, shape)
        if src.name == LENS:
            npu_lens.prepare(tmp_static, target, samples)
            return target
        if per_channel_landmark:
            import numpy as np
            samples += [{inp.name: np.flip(f[inp.name], axis=2).copy()} for f in samples]
        del cpu

        class _Reader(CalibrationDataReader):
            def __init__(self, items):
                self._it = iter(items)

            def get_next(self):
                return next(self._it, None)

        exclude = []
        if src.name == "yolo11n.onnx":
            # Quantizing C2PSA loses the held cup. Keep attention and the final
            # Split/DFL decoder in FP32, but accelerate the head convolutions.
            blocks = tuple(f"/model.{i}/" for i in range(23) if i != 10) + ("/model.23/cv",)
            exclude = [n.name for n in model.graph.node if not n.name.startswith(blocks)]
        quantize_static(
            str(tmp_static),
            str(tmp_qdq),
            _Reader(samples),
            op_types_to_quantize=(["Conv", "Clip", "Add", "Pad", "Relu"] if per_channel_landmark else
                                  ["Conv"] if src.name == "face_blendshapes.onnx" else []),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            nodes_to_exclude=exclude,
            per_channel=per_channel_landmark or src.name == "yolo11n.onnx",
            extra_options={"ActivationSymmetric": False, "WeightSymmetric": True},
        )
        os.replace(tmp_qdq, target)
    finally:
        for leftover in (tmp_static, tmp_qdq):
            if leftover.exists():
                try:
                    leftover.unlink()
                except OSError:
                    pass
    return target


def _winml_ep_options(ep_name: str, cache: Path, cache_key: str) -> dict[str, str]:
    if ep_name == VITIS:
        return {
            "cache_dir": str(cache),
            "cache_key": cache_key,
            "enable_cache_file_io_in_mem": "0",
        }
    if ep_name == OPENVINO:
        return {"device_type": "NPU", "cache_dir": str(cache)}
    if ep_name == QNN:
        return {"backend_type": "htp", "htp_performance_mode": "burst"}
    return {}


def configure(ort, opts, cache: Path, cache_key: str = "model"):
    """Select and register the best available NPU execution provider."""
    global _plugin, _dll_dir
    available = _runtime_versions()[1] if _plugin else ort.get_available_providers()
    if sys.platform == "darwin" and platform.machine() == "arm64" and COREML in available:
        model_cache = cache / cache_key
        model_cache.mkdir(parents=True, exist_ok=True)
        return COREML, [(COREML, {
            "ModelFormat": "MLProgram",
            "MLComputeUnits": "CPUAndNeuralEngine",
            "ModelCacheDirectory": str(model_cache),
        })]
    if OPENVINO in available:
        model_cache = cache / cache_key
        model_cache.mkdir(parents=True, exist_ok=True)
        return OPENVINO, [(OPENVINO, {"device_type": "NPU", "cache_dir": str(model_cache)})]
    if QNN in available:
        model_cache = cache / cache_key
        model_cache.mkdir(parents=True, exist_ok=True)
        opts.add_session_config_entry("ep.context_enable", "1")
        opts.add_session_config_entry("ep.context_file_path", str(model_cache / f"{cache_key}_ctx.onnx"))
        return QNN, [(QNN, {"backend_type": "htp", "htp_performance_mode": "burst"})]
    if VITIS in available:
        return VITIS, [(VITIS, {
            "cache_dir": str(cache),
            "cache_key": cache_key,
            "enable_cache_file_io_in_mem": "0",
        })]
    if sys.platform == "win32" and hasattr(ort, "register_execution_provider_library"):
        if _plugin is None:
            for ep_name, pkg_pattern, dll_name, needs_stage in _WINML_EPS:
                pkg = _query_winml_package(pkg_pattern)
                if not pkg:
                    continue
                version, install_loc = pkg
                src_dir = Path(install_loc) / "ExecutionProvider"
                if not (src_dir / dll_name).is_file():
                    continue
                ep_dir = _stage_winml_ep(src_dir, ep_name, version) if needs_stage else src_dir
                dll = ep_dir / dll_name
                if not dll.is_file():
                    continue
                try:
                    _dll_dir = os.add_dll_directory(str(ep_dir))
                    ort.register_execution_provider_library(ep_name, str(dll))
                except Exception:
                    continue
                devices = [
                    d for d in ort.get_ep_devices()
                    if d.ep_name == ep_name and d.device.type.name == "NPU"
                ]
                if devices:
                    _plugin = ep_name
                    break
        if _plugin:
            devices = [
                d for d in ort.get_ep_devices()
                if d.ep_name == _plugin and d.device.type.name == "NPU"
            ]
            if devices:
                ep_opts = _winml_ep_options(_plugin, cache, cache_key)
                if _plugin == QNN:
                    model_cache = cache / cache_key
                    model_cache.mkdir(parents=True, exist_ok=True)
                    opts.add_session_config_entry("ep.context_enable", "1")
                    opts.add_session_config_entry("ep.context_file_path", str(model_cache / f"{cache_key}_ctx.onnx"))
                opts.add_provider_for_devices(devices[:1], ep_opts)
                return _plugin, None
    raise RuntimeError("No compatible NPU provider found")


def check_results(events, provider: str, actual, reference, *, quantized: bool = False, measure_only=False):
    import numpy as np

    nodes = [e for e in events if e.get("cat") == "Node" and e.get("args", {}).get("provider") == provider]
    if not nodes:
        raise RuntimeError("No model nodes executed by " + provider)
    if actual.shape != reference.shape or actual.dtype != np.float32 or not np.isfinite(actual).all():
        raise ValueError("Invalid accelerated output")
    ref_norm = float(np.linalg.norm(reference))
    act_norm = float(np.linalg.norm(actual))
    error = float(np.linalg.norm(actual - reference) / max(ref_norm, 1e-6))
    cosine = float(np.dot(actual.ravel(), reference.ravel()) / max(act_norm * ref_norm, 1e-6))
    if not np.isfinite([error, cosine]).all():
        raise ValueError("Invalid output comparison")
    if measure_only:
        return len(nodes), error, cosine
    if quantized:
        if not (error <= 0.10 and cosine >= 0.99):
            raise ValueError(f"INT8 output drift too high (error {error:.2%}, cosine {cosine:.4f})")
    elif not error <= 0.05:
        raise ValueError(f"Relative output error {error:.2%} exceeds 5%")
    return len(nodes), error, cosine


def _landmark_signature(models, group, tuned):
    """Bind a local qualification to the tuned model and both CPU models."""
    return {name: hashlib.sha256(model_path(models, name).read_bytes()).hexdigest()
            for name in (tuned, *LANDMARK_GROUPS[group])}


def tuned_hand_ready(models: Path) -> bool:
    return _tuned_ready(models, "hand", TUNED_HAND)


def tuned_pose_ready(models: Path) -> bool:
    return os.environ.get("MEME_BOOTH_NPU_POSE") != "0" and _tuned_ready(models, "pose", TUNED_POSE)


def _tuned_ready(models, group, name):
    path = models / name
    if sys.platform != "win32" or not path.is_file() or not landmarks_ready(models, group):
        return False
    try:
        report = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        return (report["version"] == 1 and report["signature"] == _landmark_signature(models, group, name)
                and report["fingerprint"] == fingerprint(path))
    except (OSError, ValueError, TypeError, KeyError):
        return False


def open_session(path: Path):
    """Fast production NPU session load using the persistent compiled cache."""
    import onnxruntime as ort
    from meme_filter.onnx_utils import make_onnx_session_options

    path = Path(path)
    if path.name in (TUNED_HAND, TUNED_POSE):
        ready = tuned_hand_ready if path.name == TUNED_HAND else tuned_pose_ready
        cache_root = _safe_npu_dir(CACHE)
        report = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        cache_key = trial_key(path)
        if not ready(path.parent) or not _uses_vitis(ort) or report.get("cache_key") != cache_key:
            raise RuntimeError("Landmark model or NPU runtime changed. Repeat qualification.")
        model_to_load = path
    else:
        cache_root, base_key = _model_cache(path)
        entry = json.loads(REPORT.read_text(encoding="utf-8")).get(path.name, {})
        if entry.get("cache_key") != base_key:
            raise RuntimeError("NPU environment changed. Repeat NPU setup.")
        qdq = _qdq_path(path, base_key)
        if _uses_vitis(ort):
            if not qdq.is_file():
                raise RuntimeError("Missing qualified INT8 model. Repeat NPU setup.")
            model_to_load = qdq
            cache_key = f"{base_key}-qdq"
        else:
            model_to_load = path
            cache_key = base_key
    split_lens = path.name == LENS and model_to_load != path
    opts = make_onnx_session_options(1 if split_lens else 2)
    provider, providers = configure(ort, opts, cache_root, cache_key)
    session = ort.InferenceSession(str(model_to_load), sess_options=opts, providers=providers)
    session.disable_fallback()
    if provider not in session.get_providers():
        raise RuntimeError("Provider initialization fell back to CPU")
    inp = session.get_inputs()[0]
    if split_lens:
        from meme_filter.npu_lens import LensSession
        cpu = ort.InferenceSession(str(path), sess_options=make_onnx_session_options(1),
                                   providers=["CPUExecutionProvider"])
        session = LensSession(session, model_to_load, cpu)
    return session, {
        "input_name": inp.name,
        "input_shape": inp.shape,
        "provider": provider,
    }


def _check_detections(actual, reference, index):
    """Compare final cup and phone detections, including negative examples."""
    import cv2
    from meme_filter.yolo_cup import YoloCupDetector, _letterbox

    image = cv2.imread(str(ROOT / "packs" / "classic" / "assets" / VALIDATION[index]))
    height, width = image.shape[:2]
    _, scale, dx, dy = _letterbox(image)

    def decode(output):
        return YoloCupDetector.decode(output, width, height, scale, dx, dy, (), 0.44, 0.40, 0.45)[:2]

    for detected, expected in zip(decode(actual), decode(reference)):
        if len(detected) != len(expected):
            raise ValueError("Cup or phone count differs from CPU")
        for box in expected:
            def overlap(other):
                w = max(0, min(box.x2, other.x2) - max(box.x1, other.x1))
                h = max(0, min(box.y2, other.y2) - max(box.y1, other.y1))
                return w * h / max(1e-8, box.width * box.height + other.width * other.height - w * h)

            closest = max(detected, key=overlap)
            if overlap(closest) < 0.75:
                raise ValueError("Cup or phone location differs from CPU")
            detected.remove(closest)


def _landmark_mismatch(name, actual, reference):
    """Large coordinate arrays can hide broken confidence and handedness outputs."""
    from meme_filter.gpu_landmarks import weighted_boxes

    if name == "hand_landmarks_detector.onnx":
        if (actual[63] >= .55) != (reference[63] >= .55):
            return "Hand presence differs from CPU"
        if reference[63] >= .55 and (actual[64] > .5) != (reference[64] > .5):
            return "Handedness differs from CPU"
    elif name == "pose_landmarks_detector.onnx":
        if (actual[195] >= .5) != (reference[195] >= .5):
            return "Pose presence differs from CPU"
    elif name == "face_landmarks_detector.onnx":
        if (actual[-1] >= 0) != (reference[-1] >= 0):
            return "Face presence differs from CPU"
    elif name.endswith("_detector.onnx"):
        kind = name.split("_")[0]
        size = {"face": 128, "hand": 192, "pose": 224}[kind]
        threshold, overlap, limit = (.58, .3, 2) if kind == "hand" else (.5, .5, 1)
        counts = [len(list(weighted_boxes(x, size, threshold, overlap, limit))) for x in (actual, reference)]
        if counts[0] != counts[1]:
            return f"{kind.title()} count differs from CPU"
    return ""


def _benchmark(cpu, session, outputs, feeds):
    """Interleave CPU and provider runs to limit warm-up and clock bias."""
    import numpy as np

    timings = [[], []]
    for i in range(24):
        for j in ((0, 1) if i % 2 else (1, 0)):
            engine = (cpu, session)[j]
            feed = feeds[i % len(feeds)]
            start = time.perf_counter()
            engine.run(outputs, feed)
            if i >= 4:
                timings[j].append((time.perf_counter() - start) * 1000)
    return [tuple(float(round(v, 3)) for v in np.percentile(row, [50, 95])) for row in timings]


def verified_session(path: Path, *, trial: Path | None = None):
    """Compile/load on NPU, verify accuracy & speedup vs CPU, and persist cache."""
    import onnxruntime as ort
    from meme_filter.onnx_utils import make_onnx_session_options

    path = Path(path)
    cache_root, base_key = _model_cache(path)
    quantized = False
    model_to_load = path
    cache_key = base_key
    if trial is not None:
        if not _uses_vitis(ort) or path.name not in LANDMARK_FILES:
            raise ValueError("Offline trials require a Vitis AI landmark model")
        model_to_load = trial
        cache_key = trial_key(trial)
        quantized = True
    elif _uses_vitis(ort):
        model_to_load = _prepare_vitis_qdq(path, base_key)
        cache_key = f"{base_key}-qdq"
        quantized = True

    split_lens = path.name == LENS and quantized
    opts = make_onnx_session_options(1 if split_lens else 2)
    provider, providers = configure(ort, opts, cache_root, cache_key)
    # Keep temporary profile directory inside cache_root while cwd stays at cache_root
    # so Windows cleans up the temp directory cleanly on exit.
    t_compile = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=cache_root) as tmp:
        opts.enable_profiling = True
        opts.profile_file_prefix = str(Path(tmp) / "trace")
        session = ort.InferenceSession(str(model_to_load), sess_options=opts, providers=providers)
        session.disable_fallback()
        if provider not in session.get_providers():
            raise RuntimeError("Provider initialization fell back to CPU")
        compile_sec = round(time.perf_counter() - t_compile, 2)
        inp = session.get_inputs()[0]
        shape = [dim if isinstance(dim, int) and dim > 0 else 1 for dim in inp.shape]
        feeds = _samples(path, inp.name, shape, validation=True)
        outputs = ["tongue"] if path.name == LENS else None
        session.run(None if split_lens else outputs, feeds[0])
        trace_file = session.end_profiling()
        events = json.loads(Path(trace_file).read_text(encoding="utf-8"))
    cpu = ort.InferenceSession(
        str(path),
        sess_options=make_onnx_session_options(1 if path.name == LENS else 2),
        providers=["CPUExecutionProvider"],
    )
    if split_lens:
        from meme_filter.npu_lens import LensSession, check_thresholds, validation_feeds
        session = LensSession(session, model_to_load, cpu)
        feeds = validation_feeds(feeds)
    error, cosine = 0.0, 1.0
    rejection = ""
    for i, feed in enumerate(feeds):
        reference, = cpu.run(outputs, feed)
        actual, = session.run(outputs, feed)
        if path.name in LANDMARK_FILES:
            nodes, drift, similarity = check_results(events, provider, actual, reference, quantized=quantized, measure_only=True)
            if (drift > (0.10 if quantized else 0.05) or (quantized and similarity < 0.99)):
                rejection = rejection or "Landmark output drift exceeds tolerance"
            rejection = _landmark_mismatch(path.name, actual, reference) or rejection
        else:
            nodes, drift, similarity = check_results(events, provider, actual, reference, quantized=quantized)
        error, cosine = max(error, drift), min(cosine, similarity)
        if path.name == "yolo11n.onnx":
            _check_detections(actual, reference, i)
        if split_lens:
            check_thresholds(actual, reference)
        if path.name in CORE_MODELS[1:3] and actual[0, :8].argmax() != reference[0, :8].argmax():
            raise ValueError("Expression class differs from CPU")

    if split_lens and session.retries > len(feeds) * 0.2:
        rejection = "Too many Face Lens CPU retries"
    (cpu_ms, cpu_p95), (provider_ms, provider_p95) = _benchmark(cpu, session, outputs, feeds)
    if provider_ms >= cpu_ms:
        rejection = (rejection + ", " if rejection else "") + "Slower than CPU"

    return session, {
        "input_name": inp.name,
        "input_shape": inp.shape,
        "provider": provider,
        "nodes": nodes,
        "cpu_nodes": sum(e.get("cat") == "Node" and e.get("args", {}).get("provider") == "CPUExecutionProvider"
                         for e in events),
        "relative_error": round(error, 6),
        "cosine": round(cosine, 5),
        "quantized": quantized,
        "validation_samples": len(feeds),
        "rejection": rejection,
        "cpu_p95_ms": cpu_p95,
        "provider_p95_ms": provider_p95,
        "cpu_ms": cpu_ms,
        "provider_ms": provider_ms,
        "compile_sec": compile_sec,
        "cache_key": cache_key if trial is not None else base_key,
    }


def fingerprint(path: Path):
    stat = path.stat()
    recipe = RECIPE + "-tracker4" if path.name in LANDMARK_FILES else RECIPE
    if path.name == LENS and sys.platform == "win32":
        recipe += "-lens-residual-v1"
    return [stat.st_size, stat.st_mtime_ns, sys.platform, platform.machine(), platform.release(),
            platform.version(), _drivers(), recipe]


def qualified(models: Path, report: Path = REPORT) -> dict[str, str]:
    """Return {model_filename: provider} for qualified models whose fingerprint matches."""
    try:
        results = json.loads(report.read_text(encoding="utf-8"))
        out: dict[str, str] = {}
        for name in ALL_MODELS:
            entry = results.get(name)
            if not isinstance(entry, dict):
                continue
            provider = entry.get("provider")
            if entry.get("rejection") or entry.get("error") or provider not in PROVIDERS:
                continue
            mp = model_path(models, name)
            if not mp.is_file():
                continue
            if entry.get("fingerprint") == fingerprint(mp):
                out[name] = provider
        return out
    except (OSError, ValueError, AttributeError):
        return {}


def qualified_landmarks(npu_models, models_dir=None):
    """Return complete, current tracker groups. Partial groups never own a frame."""
    return frozenset(group for group, files in LANDMARK_GROUPS.items()
                     if all(name in npu_models for name in files)
                     and (models_dir is None or landmarks_ready(models_dir, group)))


def probe(
    models_dir: Path = ROOT / "models",
    report: Path = REPORT,
    *,
    include_landmarks: bool = False,
    timeout: float | None = None,
    only_models: list[str] | None = None,
    progress=None,
) -> int:
    candidates: list[str] = list(CORE_MODELS)
    if include_landmarks:
        for group, files in LANDMARK_GROUPS.items():
            if landmarks_ready(models_dir, group):
                candidates.extend(files)
            else:
                print(f"[NPU] Skipping missing or outdated {group} export")
    if only_models:
        allowed = {Path(m).name for m in only_models}
        candidates = [name for name in candidates if name in allowed]
        if not candidates:
            print("[NPU] No matching models to probe.", flush=True)
            return 1

    results: dict[str, dict] = {}
    if only_models and report.is_file():
        try:
            loaded = json.loads(report.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                results = loaded
        except (OSError, ValueError):
            results = {}

    for index, name in enumerate(candidates, 1):
        if progress is not None:
            progress(index)
        path = model_path(models_dir, name)
        if not path.is_file():
            print(f"[NPU] Skipping missing model {name}", flush=True)
            continue
        print(f"[NPU] Checking {name} ...", flush=True)
        limit = timeout if timeout is not None else (180.0 if name == LENS and sys.platform == "win32" else 75.0)
        worker = DirectMLWorker(npu=True)
        try:
            result = worker.inspect_model(path, timeout=limit)
            results[name] = dict(result, fingerprint=fingerprint(path))
            if result.get("rejection"):
                print("  Rejected:", result["rejection"], flush=True)
            prec = "INT8" if result.get("quantized") else "FP32"
            if name == LENS and result["provider"] == VITIS:
                prec = "A16W8 + FP32"
            print(
                f"  {result['provider']} [{prec}] {result['nodes']} nodes, "
                f"err {result['relative_error']:.2%}, cos {result.get('cosine', 0):.4f}, "
                f"CPU {result['cpu_ms']} ms -> NPU {result['provider_ms']} ms, "
                f"P95 {result['cpu_p95_ms']} -> {result['provider_p95_ms']} ms, "
                f"{result['validation_samples']} samples, compile {result.get('compile_sec', '?')} s",
                flush=True,
            )
        except Exception as exc:
            reason = f"Timeout after {int(limit)} seconds" if isinstance(exc, TimeoutError) else str(exc)
            print("  CPU fallback:", reason, flush=True)
            results[name] = {"error": reason}
            if "No compatible NPU provider" in reason:
                break
        finally:
            worker.close()

    report.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=report.parent, delete=False) as f:
        json.dump(results, f, indent=2)
    os.replace(f.name, report)

    qual = qualified(models_dir, report)
    core_q = sum(1 for m in CORE_MODELS if m in qual)
    lm_q = sum(1 for m in LANDMARK_FILES if m in qual)
    lm_total = len(LANDMARK_FILES) if include_landmarks else 0
    groups = qualified_landmarks(qual, models_dir)
    if include_landmarks:
        for group, files in LANDMARK_GROUPS.items():
            passed = sum(name in qual for name in files)
            status = "NPU" if group in groups else "base backend"
            print(f"[NPU] {group}: {passed}/{len(files)} qualified, {status}")
    print(
        f"[NPU] Qualified: {core_q}/{len(CORE_MODELS)} core"
        + (f", {lm_q}/{lm_total} landmarks" if lm_total else "")
        + f" ({len(qual)} total). Report: {report.relative_to(ROOT) if report.is_relative_to(ROOT) else report}",
        flush=True,
    )
    return 0 if core_q or groups else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Qualify ONNX models for NPU execution")
    parser.add_argument("--timeout", type=float, help="Override per-model compile timeout in seconds")
    parser.add_argument(
        "--include-landmarks",
        action="store_true",
        help="Also probe the 7 exported MediaPipe landmark ONNX models",
    )
    parser.add_argument("--models", nargs="+", default=None, help="Re-probe specific model filenames only")
    args = parser.parse_args(argv)
    return probe(
        include_landmarks=args.include_landmarks,
        timeout=max(10.0, args.timeout) if args.timeout is not None else None,
        only_models=args.models,
    )


if __name__ == "__main__":
    raise SystemExit(main())
