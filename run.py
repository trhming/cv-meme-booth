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

import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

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
    print("[setup] Đang cài đặt 'uv' để tự động quản lý Python 3.12 & dependencies...")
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
        print(f"[warn] Không cài được uv tự động: {e}")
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
    res = subprocess.run([str(py), "-c", code], capture_output=True, text=True)
    return res.returncode == 0


def ensure_environment() -> Path:
    py = venv_python_path()
    if venv_has_dependencies(py):
        print(f"[ok] Môi trường .venv sẵn sàng ({py})")
        return py

    cur_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    print(f"[setup] Đang chuẩn bị môi trường cho Meme Booth (OS: {platform.system()}, Python hiện tại: {cur_ver})...")

    # Strategy 1: Use uv (fastest, handles Python 3.12 automatically even if host has Python 3.13/3.14)
    uv = find_uv()
    if uv:
        print(f"[setup] Dùng uv ({uv}) để đồng bộ Python 3.12 + dependencies...")
        run_cmd([uv, "sync", "--python", "3.12"])
        if venv_has_dependencies(py):
            return py

    # Strategy 2: Use compatible system Python 3.10-3.12 + stdlib venv + pip
    sys_py = find_compatible_system_python()
    if sys_py:
        ver = get_python_version(sys_py)
        print(f"[setup] Dùng Python hệ thống {ver[0]}.{ver[1]} ({' '.join(sys_py)}) để tạo .venv...")
        if not py.exists():
            run_cmd(sys_py + ["-m", "venv", str(VENV_DIR)])
        run_cmd([str(py), "-m", "pip", "install", "--upgrade", "pip"])
        run_cmd([str(py), "-m", "pip", "install", "-r", str(BASE_DIR / "requirements.txt")])
        if venv_has_dependencies(py):
            return py

    # Strategy 3: Host only has unsupported Python (e.g., 3.13/3.14) and no uv -> auto-install uv
    print(
        f"[info] MediaPipe hiện chỉ hỗ trợ Python 3.10–3.12 (máy đang dùng Python {cur_ver}).\n"
        "       Sẽ cài tự động 'uv' để tải Python 3.12 cục bộ cho dự án (không đụng Python hệ thống)."
    )
    uv = install_uv()
    if uv:
        run_cmd([uv, "sync", "--python", "3.12"])
        if venv_has_dependencies(py):
            return py

    raise RuntimeError(
        "Không thể tự cài đặt môi trường Python 3.12.\n"
        "Hãy cài thủ công Python 3.12 (https://www.python.org/downloads/) hoặc uv (https://docs.astral.sh/uv/), "
        "sau đó chạy lại script này."
    )


def _verify_pack_assets() -> tuple[int, list[str]]:
    """Verify all bundled pack manifests & image assets under packs/ (stdlib only)."""
    total_assets = 0
    missing: list[str] = []
    if not PACKS_DIR.exists():
        return 0, ["packs/"]
    for manifest_p in sorted(PACKS_DIR.glob("*/manifest.json")):
        try:
            data = json.loads(manifest_p.read_text(encoding="utf-8"))
        except Exception:
            missing.append(str(manifest_p.relative_to(BASE_DIR)))
            continue
        idle = data.get("idle")
        if isinstance(idle, dict) and idle.get("file"):
            total_assets += 1
            if not (BASE_DIR / idle["file"]).exists():
                missing.append(idle["file"])
        for m in data.get("memes", []):
            if isinstance(m, dict) and m.get("file"):
                total_assets += 1
                if not (BASE_DIR / m["file"]).exists():
                    missing.append(m["file"])
    return total_assets, missing


def ensure_assets(py: Path):
    missing_models = [m for m in REQUIRED_MODELS if not (MODELS_DIR / m).exists()]
    if missing_models:
        print(f"[setup] Thiếu {len(missing_models)} model AI -> đang tải tự động...")
        run_cmd([str(py), str(BASE_DIR / "download_models.py")])
        still_missing = [m for m in REQUIRED_MODELS if not (MODELS_DIR / m).exists()]
        if still_missing:
            raise RuntimeError(
                f"Vẫn thiếu model trong models/: {still_missing}. "
                "Nếu thiếu hagridv2_landmarks.onnx, hãy khôi phục từ git hoặc chạy scripts/train_hagridv2_landmarks.py."
            )
    else:
        print(
            f"[ok] Đủ {len(REQUIRED_MODELS)} model AI "
            "(MediaPipe + HaGRIDv2 + YOLO11n + EmotiEffLib + LibreFace AU + face-lens Tongue) trong models/"
        )

    total_assets, missing_assets = _verify_pack_assets()
    if missing_assets or total_assets == 0:
        raise RuntimeError(f"Thiếu {len(missing_assets)} ảnh trong packs/: {missing_assets[:6]}")
    print(f"[ok] Đã sẵn sàng đủ {total_assets} ảnh thuộc các bộ meme trong packs/")


def main() -> int:
    raw_args = sys.argv[1:]
    setup_only = False
    app_args: list[str] = []
    for a in raw_args:
        if a == "--setup-only":
            setup_only = True
        else:
            app_args.append(a)

    # Prioritize Web Booth by default unless user explicitly asks for --desktop, --app, or --web
    if not any(flag in app_args for flag in ("--desktop", "--app", "--web")):
        app_args = ["--web"] + app_args

    try:
        py = ensure_environment()
        ensure_assets(py)
    except Exception as e:
        print(f"\n[ERROR] {e}", file=sys.stderr)
        return 1

    if setup_only:
        print("\n[done] Cài đặt hoàn tất! Chạy lại không có --setup-only để mở Meme Booth Web.")
        return 0

    mode_desc = "Desktop OpenCV" if "--desktop" in app_args else ("App Native" if "--app" in app_args else "Web Booth")
    print(f"\n[start] Khởi chạy Meme Booth ({mode_desc})...")
    cmd = [str(py), str(BASE_DIR / "app.py")] + app_args
    try:
        return subprocess.call(cmd, cwd=str(BASE_DIR))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
