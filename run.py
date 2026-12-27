#!/usr/bin/env python3
"""Cross-platform launcher & auto-installer for Meme Booth (CV Automatic Meme Filter).

Works on Windows, Linux, and macOS using any installed Python 3.8+ (stdlib only):
    python run.py              # Default: Auto-setup + open Web Booth in browser
    python run.py --app        # Auto-setup + open Web Booth in frameless Chrome/Edge app window
    python run.py --desktop    # Auto-setup + open Desktop OpenCV GUI window
    python run.py --no-open    # Start Web Booth server without auto-opening browser
    python run.py --debug      # Start with landmarks & YOLO cup overlay
    python run.py --setup-only # Install dependencies, models & memes without launching camera
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from meme_filter.directml import BACKENDS, DML_VERSION, landmark_paths, landmarks_ready, runtime_dir

BASE_DIR = Path(__file__).resolve().parent
VENV_DIR = BASE_DIR / ".venv"
MODELS_DIR = BASE_DIR / "models"
PACKS_DIR = BASE_DIR / "packs"

REQUIRED_MODELS = [
    "face_landmarker.task",
    "hand_landmarker.task",
    "hagridv2_landmarks.onnx",
    "pose_landmarker_full.task",
    "yolo11n.onnx",
    "enet_b0_8_va_mtl.onnx",
    "face_lens_student.onnx",
    "libreface_au_encoder.onnx",
    "libreface_au_intensity.onnx",
    "libreface_au_presence.onnx",
]
REQUIRED_IMPORTS = ["cv2", "mediapipe", "onnxruntime", "numpy", "PIL", "requests"]
SUPPORTED_MIN = (3, 10)
SUPPORTED_MAX = (3, 12)  # MediaPipe prebuilt wheels support up to Python 3.12


def is_windows() -> bool:
    return platform.system() == "Windows"


def venv_python_path() -> Path:
    if is_windows():
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def run_cmd(cmd: list[str], cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    print(f"  > {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=str(cwd or BASE_DIR), check=check)


def get_python_version(cmd: list[str]) -> tuple[int, int] | None:
    try:
        res = subprocess.run(
            cmd + ["-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        major, minor = res.stdout.strip().split(".")
        return int(major), int(minor)
    except Exception:
        return None


def version_supported(ver: tuple[int, int] | None) -> bool:
    return ver is not None and SUPPORTED_MIN <= ver <= SUPPORTED_MAX


def find_uv() -> str | None:
    uv = shutil.which("uv")
    if uv:
        return uv
    home = Path.home()
    candidates = [
        home / ".local" / "bin" / ("uv.exe" if is_windows() else "uv"),
        home / ".cargo" / "bin" / ("uv.exe" if is_windows() else "uv"),
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return None


def install_uv() -> str | None:
    print("[setup] Installing uv to manage Python 3.12 and dependencies...")
    try:
        if is_windows():
            run_cmd(
                [
                    "powershell",
                    "-ExecutionPolicy",
                    "ByPass",
                    "-c",
                    "irm https://astral.sh/uv/install.ps1 | iex",
                ]
            )
        else:
            run_cmd(["sh", "-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"])
    except subprocess.CalledProcessError as e:
        print(f"[warn] Could not install uv automatically: {e}")
        return None
    return find_uv()


def find_compatible_system_python() -> list[str] | None:
    """Look for a system Python 3.10–3.12 (compatible with MediaPipe)."""
    candidates: list[list[str]] = []
    candidates.append([sys.executable])
    if is_windows():
        if shutil.which("py"):
            candidates.extend([["py", "-3.12"], ["py", "-3.11"], ["py", "-3.10"]])
        for name in ("python3.12", "python3.11", "python3.10", "python"):
            p = shutil.which(name)
            if p:
                candidates.append([p])
    else:
        for name in ("python3.12", "python3.11", "python3.10", "python3"):
            p = shutil.which(name)
            if p:
                candidates.append([p])

    seen = set()
    for cmd in candidates:
        key = tuple(cmd)
        if key in seen:
            continue
        seen.add(key)
        ver = get_python_version(cmd)
        if version_supported(ver):
            return cmd
    return None


def venv_has_dependencies(py: Path) -> bool:
    if not py.exists():
        return False
    ver = get_python_version([str(py)])
    if not version_supported(ver):
        return False
    code = "; ".join(f"import {mod}" for mod in REQUIRED_IMPORTS)
    if sys.platform in ("win32", "darwin"):
        code += "; import pyvirtualcam"
    res = subprocess.run([str(py), "-c", code], capture_output=True, text=True)
    return res.returncode == 0


def ensure_environment() -> Path:
    py = venv_python_path()
    if venv_has_dependencies(py):
        print(f"[ok] Virtual environment ready ({py})")
        return py

    cur_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    print(f"[setup] Preparing Meme Booth on {platform.system()} (current Python: {cur_ver})...")

    # Strategy 1: Use uv (fastest, handles Python 3.12 automatically even if host has Python 3.13/3.14)
    uv = find_uv()
    if uv:
        print(f"[setup] Syncing Python 3.12 and dependencies with uv ({uv})...")
        # Keep optional packages such as OpenVINO when repairing an existing environment.
        run_cmd([uv, "sync", "--inexact", "--python", "3.12"])
        if venv_has_dependencies(py):
            return py

    # Strategy 2: Use compatible system Python 3.10-3.12 + stdlib venv + pip
    sys_py = find_compatible_system_python()
    if sys_py:
        ver = get_python_version(sys_py)
        print(f"[setup] Creating .venv with system Python {ver[0]}.{ver[1]} ({' '.join(sys_py)})...")
        if not py.exists():
            run_cmd(sys_py + ["-m", "venv", str(VENV_DIR)])
        run_cmd([str(py), "-m", "pip", "install", "--upgrade", "pip"])
        run_cmd([str(py), "-m", "pip", "install", "-r", str(BASE_DIR / "requirements.txt")])
        if venv_has_dependencies(py):
            return py

    # Strategy 3: Host only has unsupported Python (e.g., 3.13/3.14) and no uv -> auto-install uv
    print(
        f"[info] This project needs Python 3.10–3.12 for MediaPipe (found Python {cur_ver}).\n"
        "       Installing uv to download Python 3.12 locally without changing your system Python."
    )
    uv = install_uv()
    if uv:
        run_cmd([uv, "sync", "--inexact", "--python", "3.12"])
        if venv_has_dependencies(py):
            return py

    raise RuntimeError(
        "Could not set up Python 3.12 automatically.\n"
        "Install Python 3.12 (https://www.python.org/downloads/) or uv (https://docs.astral.sh/uv/), "
        "then run this script again."
    )


def _verify_pack_assets() -> tuple[int, list[str]]:
    """Verify all bundled pack manifests & image assets under packs/ (stdlib only)."""
    total_assets = 0
    missing: list[str] = []
    if not PACKS_DIR.exists():
        return 0, ["packs/"]

    def _resolve_asset(pack_dir: Path, raw_file: str) -> Path:
        clean = raw_file.strip().replace("\\", "/")
        return (BASE_DIR / clean) if clean.startswith("packs/") else (pack_dir / clean.lstrip("./"))

    for manifest_p in sorted(PACKS_DIR.glob("*/manifest.json")):
        pack_dir = manifest_p.parent
        try:
            data = json.loads(manifest_p.read_text(encoding="utf-8"))
        except Exception:
            missing.append(str(manifest_p.relative_to(BASE_DIR)))
            continue
        if not isinstance(data, dict) or not data.get("id") or not data.get("memes"):
            missing.append(str(manifest_p.relative_to(BASE_DIR)))
            continue
        idle = data.get("idle")
        if isinstance(idle, dict) and idle.get("file"):
            total_assets += 1
            if not _resolve_asset(pack_dir, str(idle["file"])).exists():
                missing.append(str(idle["file"]))
        for m in data.get("memes", []):
            if isinstance(m, dict) and m.get("file"):
                total_assets += 1
                if not _resolve_asset(pack_dir, str(m["file"])).exists():
                    missing.append(str(m["file"]))
    return total_assets, missing


def ensure_assets(py: Path):
    missing_models = [m for m in REQUIRED_MODELS if not (MODELS_DIR / m).exists()]
    if missing_models:
        print(f"[setup] Downloading {len(missing_models)} missing AI models...")
        run_cmd([str(py), str(BASE_DIR / "download_models.py")])
        still_missing = [m for m in REQUIRED_MODELS if not (MODELS_DIR / m).exists()]
        if still_missing:
            raise RuntimeError(
                f"Models still missing from models/: {still_missing}. "
                "If hagridv2_landmarks.onnx is missing, restore it from Git or run scripts/training/train_hagridv2_landmarks.py."
            )
    else:
        print(
            f"[ok] All {len(REQUIRED_MODELS)} AI models are ready in models/ "
            "(MediaPipe + HaGRIDv2 + YOLO11n + EmotiEffLib + LibreFace AU + face-lens Tongue)"
        )

    total_assets, missing_assets = _verify_pack_assets()
    if missing_assets or total_assets == 0:
        raise RuntimeError(f"Missing {len(missing_assets)} images in packs/: {missing_assets[:6]}")
    print(f"[ok] All {total_assets} meme images are ready in packs/")
    run_cmd([str(py), "-m", "meme_filter.pack_engine.validator"])


def ensure_directml(py: Path):
    """Install the Windows-only ONNX wheel outside the CPU import path."""
    if not is_windows():
        raise RuntimeError("DirectML requires Windows")
    target = runtime_dir(VENV_DIR)
    if not (target / "onnxruntime" / "__init__.py").is_file():
        print("[setup] Installing the optional DirectML runtime...")
        uv = find_uv()
        installer = [uv, "pip", "install", "--python", str(py)] if uv else [str(py), "-m", "pip", "install"]
        run_cmd(installer + [
            "--target", str(target), "--only-binary", ":all:", "--no-deps",
            f"onnxruntime-directml=={DML_VERSION}",
        ])
    # Check in a fresh interpreter so even a failed DLL import cannot affect CPU startup.
    run_cmd([str(py), "-c", (
        "import sys; sys.path.insert(0, sys.argv[1]); import onnxruntime as ort; "
        "sys.exit(0 if 'DmlExecutionProvider' in ort.get_available_providers() else 1)"
    ), str(target)])
    print(f"[ok] DirectML runtime {DML_VERSION} ready")


def ensure_converter_packages(py: Path, *packages: str) -> None:
    target = VENV_DIR / "gpu-convert"
    missing = [pkg for pkg in packages if not (target / pkg.split("==")[0] / "__init__.py").is_file()]
    if missing:
        uv = find_uv()
        installer = [uv, "pip", "install", "--python", str(py)] if uv else [str(py), "-m", "pip", "install"]
        run_cmd(installer + ["--target", str(target), "--only-binary", ":all:", "--no-deps", *missing])


def ensure_gpu_landmarks(py: Path, *, group: str | None = None):
    """Export for explicit Full GPU or NPU landmark setup."""
    if not landmarks_ready(MODELS_DIR, group):
        ensure_converter_packages(py, "tflite==2.18.0", "onnx==1.17.0")
        output = landmark_paths(MODELS_DIR)[0].parent
        command = [str(py), str(BASE_DIR / "scripts" / "convert_landmarks.py"), str(output)]
        run_cmd(command + ([f"--{group}-only"] if group else []))
        if not landmarks_ready(MODELS_DIR, group):
            raise RuntimeError("Incomplete landmark export")
    print(f"[ok] {group.title()} landmark models ready" if group else "[ok] Full GPU landmark models ready")


def ensure_palm_openvino(py: Path) -> None:
    """Provision the optional CPU runtime only in the booth virtual environment."""
    if (os.environ.get("MEME_BOOTH_OPENVINO_PALM") == "0"
            or py.absolute() != venv_python_path().absolute()
            or (VENV_DIR / "Lib" / "site-packages" / "openvino" / "__init__.py").is_file()):
        return
    try:
        uv = find_uv()
        installer = [uv, "pip", "install", "--python", str(py)] if uv else [str(py), "-m", "pip", "install"]
        # Keep the existing NumPy and ONNX Runtime versions intact.
        run_cmd(installer + ["--only-binary", ":all:", "--no-deps",
                             "openvino==2026.5.1", "openvino-telemetry==2026.5.1"])
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"[warn] OpenVINO install skipped. Keeping ONNX Runtime for palms: {exc}")


def ensure_tuned_landmarks(py: Path, *, recheck: set[str] | None = None) -> None:
    """Qualify each bundled tracker independently of other NPU models."""
    from meme_filter import npu

    if sys.platform != "win32":
        return
    models = npu.qualified(MODELS_DIR)
    if npu.VITIS not in models.values():
        return
    ready = npu.qualified_landmarks(models, MODELS_DIR)
    for group, name, qualified in (
        ("hand", npu.TUNED_HAND, npu.tuned_hand_ready),
        ("pose", npu.TUNED_POSE, npu.tuned_pose_ready),
    ):
        candidate = MODELS_DIR / name
        if group in ready or not candidate.is_file():
            continue
        if group == "pose" and os.environ.get("MEME_BOOTH_NPU_POSE") == "0":
            continue
        try:
            if group == "hand":
                ensure_palm_openvino(py)
            if name not in (recheck or ()) and qualified(MODELS_DIR):
                continue
            ensure_gpu_landmarks(py, group=group)
            run_cmd([str(py), "-m", "scripts.tune_landmarks", f"install-{group}", group,
                     "--candidate", str(candidate)])
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            print(f"[warn] Optional NPU {group} setup failed. Keeping other models: {exc}")


def ensure_npu_converter(py: Path) -> None:
    try:
        ensure_converter_packages(py, "onnx==1.17.0")
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"[warn] Optional onnx package install skipped for NPU setup: {exc}")


def main() -> int:
    raw_args = sys.argv[1:]
    setup_only = False
    app_args: list[str] = []
    for a in raw_args:
        if a == "--setup-only":
            setup_only = True
        else:
            app_args.append(a)

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--backend", default="cpu", choices=BACKENDS)
    parser.add_argument("--npu", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--include-landmarks", action="store_true")
    options, _ = parser.parse_known_args(app_args)
    if options.include_landmarks:
        app_args = [a for a in app_args if a != "--include-landmarks"]

    # Prioritize Web Booth by default unless user explicitly asks for --desktop, --app, or --web
    if not any(flag in app_args for flag in ("--desktop", "--app", "--web")):
        app_args = ["--web"] + app_args

    try:
        py = ensure_environment()
        ensure_assets(py)
    except Exception as e:
        print(f"\n[ERROR] {e}", file=sys.stderr)
        return 1

    if options.backend in ("directml", "full-gpu"):
        try:
            ensure_directml(py)
            if options.backend == "full-gpu":
                ensure_gpu_landmarks(py)
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            print(f"[warn] DirectML setup failed: {exc}")
            if setup_only:
                return 1
            print("[warn] Starting with CPU inference instead.")
            app_args.extend(["--backend", "cpu"])

    if options.npu or (options.backend == "npu" and options.npu is None):
        from meme_filter.npu import qualified

        rc = 0
        if setup_only or options.include_landmarks or not qualified(MODELS_DIR):
            ensure_npu_converter(py)
            probe = [str(py), "-m", "meme_filter.npu"]
            if options.include_landmarks:
                try:
                    ensure_gpu_landmarks(py)
                except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
                    print(f"[warn] Landmark export failed. Testing available groups only: {exc}")
                probe.append("--include-landmarks")
            rc = subprocess.call(probe, cwd=str(BASE_DIR))
        if rc == 0 and options.backend in ("cpu", "npu"):
            ensure_tuned_landmarks(py)
        if setup_only:
            return rc
        if rc != 0:
            print("[warn] NPU setup failed. Keeping the selected base backend.")
            app_args.append("--no-npu")
            if options.backend == "npu":
                app_args.extend(["--backend", "cpu"])

    if setup_only:
        print("\n[done] Setup complete! Run again without --setup-only to open Meme Booth Web.")
        return 0

    mode_desc = "Desktop OpenCV" if "--desktop" in app_args else ("App Native" if "--app" in app_args else "Web Booth")
    print(f"\n[start] Launching Meme Booth ({mode_desc})...")
    cmd = [str(py), str(BASE_DIR / "app.py")] + app_args
    try:
        return subprocess.call(cmd, cwd=str(BASE_DIR))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
