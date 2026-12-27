#!/usr/bin/env python3
"""Meme Booth — Real-time Computer Vision Automatic Meme Studio (15 Pose/Gesture/Cup Memes).

Usage:
    python run.py              # Default: Web Booth (auto-opens browser at http://127.0.0.1:8765)
    python run.py --app        # Native frameless desktop app window (Chrome/Edge --app)
    python run.py --desktop    # Desktop OpenCV Zine Photo Booth GUI window
    python run.py --no-open    # Start Web Booth server without auto-opening browser
    python run.py --debug      # Start with landmarks & YOLO cup overlay
"""

from __future__ import annotations

import argparse
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from collections import deque
from datetime import datetime
from functools import partial
from pathlib import Path

# Prevent PyPI OpenCV Qt5 from crashing on Wayland when XWayland DISPLAY is present
if os.environ.get("WAYLAND_DISPLAY") and os.environ.get("DISPLAY") and "QT_QPA_PLATFORM" not in os.environ:
    os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2
import numpy as np

from meme_filter.i18n import DEFAULT_LANGUAGE, LANGUAGES, get_language, set_language, tr
from meme_filter.npu import npu_platform_supported
from meme_filter.gpu_setup import GpuSetup
from meme_filter.npu_setup import NpuSetup
from meme_filter.onnx_utils import BACKENDS
from meme_filter.camera_sources import (
    AndroidUsbCamManager,
    PhoneCameraServer,
    list_local_cameras,
    open_local_camera,
    open_url_camera,
)
from meme_filter.detector import DetectionResult, FrameSignals, MemeDetector, summarize_debug_gestures
from meme_filter.pack_engine import DEFAULT_PACK_ID, discover_pack_ids, list_packs, normalize_pack_id
from meme_filter.personal_model import NEUTRAL_CLASS
from meme_filter.photobooth_strip import PhotoStripSession, StripShot, compose_four_cut_strip
from meme_filter.renderer import ENGINE_LABELS, MODE_LABELS, MemeRenderer, draw_debug_on_cam
from meme_filter.virtual_cam import VCAM_MODES, VirtualCameraManager
from meme_filter.web_server import WebStreamServer

BASE_DIR = Path(__file__).resolve().parent
MODES = ["split", "overlay", "takeover"]
ENGINES = ["hybrid", "personal", "auto"]
CAMERA_ROTATIONS = (0, 90, 180, 270)
CV_FPS_PRESETS = (15, 24, 30, 0)
CV_FPS_PATH = BASE_DIR / "profiles" / "cv_fps.txt"
NPU_PATH = BASE_DIR / "profiles" / "npu_enabled.txt"
BACKEND_PATH = BASE_DIR / "profiles" / "inference_backend.txt"
RES_PRESETS: list[tuple[int, int]] = [
    (640, 360),
    (640, 480),
    (960, 540),
    (1280, 720),
    (1920, 1080),
]


def parse_resolution_str(val: str) -> tuple[int, int] | None:
    """Parse '<w>x<h>' into clamped (width, height) or None if invalid."""
    raw = val.strip().lower().replace("×", "x").replace("*", "x").replace(" ", "")
    if "x" not in raw:
        return None
    parts = raw.split("x", 1)
    try:
        w = int(parts[0])
        h = int(parts[1])
    except ValueError:
        return None
    if not (160 <= w <= 3840 and 120 <= h <= 2160):
        return None
    return (w, h)


def on_off(enabled: bool) -> str:
    return tr("ON") if enabled else tr("OFF")


def should_mirror_frame(
    mirror_override: bool | None,
    no_mirror_flag: bool,
    is_android_usb: bool,
    is_rear_camera: bool = False,
) -> bool:
    """Return whether to horizontally flip the incoming camera frame.

    Standard webcams and front phone cameras mirror by default unless `--no-mirror`
    is passed. Android USB (`scrcpy`) and rear phone cameras (`environment`) skip
    automatic mirroring so text and left/right orientation stay natural.
    An explicit user toggle (`mirror_override`) always takes precedence.
    """
    if mirror_override is not None:
        return bool(mirror_override)
    if no_mirror_flag or is_android_usb or is_rear_camera:
        return False
    return True


def orient_camera_frame(
    frame: np.ndarray,
    rotation: int = 0,
    mirror: bool = False,
    flip_v: bool = False,
) -> np.ndarray:
    """Rotate (0/90/180/270 deg clockwise), then flip vertically/horizontally.

    Rotation is applied first so horizontal mirror and vertical flip always match
    the upright viewer axes in both the booth and the virtual camera.
    """
    rot = int(rotation) % 360
    if rot == 90:
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif rot == 180:
        frame = cv2.rotate(frame, cv2.ROTATE_180)
    elif rot == 270:
        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if flip_v and mirror:
        frame = cv2.flip(frame, -1)
    elif flip_v:
        frame = cv2.flip(frame, 0)
    elif mirror:
        frame = cv2.flip(frame, 1)
    return frame


def submit_virtual_camera_frame(
    camera: VirtualCameraManager, renderer: MemeRenderer, frame: np.ndarray,
    result: DetectionResult, booth_mode: str, manual_id: str | None,
) -> None:
    """Queue the already oriented booth frame. Only the output flip affects the whole layout."""
    camera.submit_render(partial(
        renderer.render_virtual_cam, frame, result,
        mode=booth_mode if camera.mode == "auto" else camera.mode,
        debug=camera.show_debug, manual_meme_id=manual_id,
        out_w=camera.width, out_h=camera.height,
        flip_output=camera.flip_output, blur_sides=camera.blur_sides,
    ))


def load_cv_fps(path: Path) -> int:
    """The interactive preset is shared by all packs and both interfaces."""
    try:
        fps = int(path.read_text(encoding="ascii"))
    except (OSError, ValueError):
        return 0
    return fps if fps in CV_FPS_PRESETS else 0


def load_backend(path: Path) -> str:
    try:
        value = path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return "cpu"
    return value if value in BACKENDS else "cpu"


def save_preference(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            tmp.write(f"{value}\n".encode("ascii"))
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def save_cv_fps(path: Path, fps: int) -> None:
    save_preference(path, str(fps))


def parse_args(argv: list[str] | None = None, *, default_cv_fps: int = 0, default_backend: str = "cpu") -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Meme Booth Multi-Pack CV Studio (Classic 21 + Thinking Monkey 17+1)")
    p.add_argument("--lang", choices=LANGUAGES, default=DEFAULT_LANGUAGE, help="Initial UI language (default: %(default)s)")
    p.add_argument("--pack", default=DEFAULT_PACK_ID, help="Initial meme pack ID from packs/ (default: classic)")
    p.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    p.add_argument("--camera-url", default="", help="Initial HTTP MJPEG / RTSP camera URL (Mode A)")
    p.add_argument("--width", type=int, default=1280, help="Capture width (default: 1280)")
    p.add_argument("--height", type=int, default=720, help="Capture height (default: 720)")
    p.add_argument("--mode", choices=MODES, default="split", help="Initial display mode")
    p.add_argument("--engine", choices=ENGINES, default="hybrid", help="Detection engine (hybrid/personal/auto)")
    p.add_argument("--debug", action="store_true", help="Show landmarks, ML gestures, Emotions/AUs & YOLO cup boxes")
    p.add_argument("--no-face-memes", action="store_true", help="Start with the 6 facial-expression memes disabled")
    p.add_argument("--calibrate", action="store_true", help="Start 2s NEUTRAL baseline calibration immediately")
    p.add_argument("--no-mirror", action="store_true", help="Disable horizontal webcam mirror flip")
    p.add_argument("--rotate", type=int, choices=CAMERA_ROTATIONS, default=0, help="Rotate camera frame clockwise in degrees (default: 0)")
    p.add_argument("--flip-v", action="store_true", help="Flip camera frame vertically")
    p.add_argument("--web", action="store_true", help="Run Meme Booth Web UI in browser (default)")
    p.add_argument("--app", action="store_true", help="Open Meme Booth Web UI as a native frameless desktop app window")
    p.add_argument("--desktop", action="store_true", help="Use Desktop OpenCV GUI window instead of Web UI")
    p.add_argument("--no-open", action="store_true", help="Do not auto-open browser when starting Web UI")
    p.add_argument("--host", default="127.0.0.1", help="Web server host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8765, help="Web server port (default: 8765)")
    p.add_argument("--phone-port", type=int, default=8766, help="Companion Phone Camera HTTPS port (default: 8766)")
    p.add_argument("--virtual-cam", action="store_true", help="Start Virtual Camera output immediately (Discord/Zoom/Meet/OBS)")
    p.add_argument("--virtual-cam-device", default="", help="Optional Virtual Camera device path (e.g. /dev/video11)")
    p.add_argument("--virtual-cam-mode", choices=VCAM_MODES, default="auto", help="Virtual Camera layout mode (default: auto)")
    p.add_argument("--virtual-cam-flip", action="store_true", help="Flip Virtual Camera output horizontally")
    p.add_argument("--two-people", action="store_true", help="Enable simultaneous 2-person detection (up to 2 faces & 4 hands)")
    p.add_argument("--cv-fps", type=float, default=default_cv_fps, help="Override the saved detection FPS limit for this run (0 = unlimited)")
    p.add_argument("--npu", action=argparse.BooleanOptionalAction, default=None,
                   help="Enable or disable qualified NPU models independently of the base backend")
    p.add_argument("--backend", choices=BACKENDS, default=default_backend,
                   help="Override the saved AI backend for this run (initial default: cpu)")
    p.add_argument("--opencv-threads", type=int, default=1, help="OpenCV processing threads (default: 1, 0 = library default)")
    p.add_argument("--always-detect-objects", action="store_true",
                   help="Keep the regular YOLO scan rate even when no hands or people are detected")
    args = p.parse_args(argv)
    if args.opencv_threads < 0:
        p.error("--opencv-threads must be non-negative")
    if not math.isfinite(args.cv_fps) or args.cv_fps < 0:
        p.error("--cv-fps must be a finite, non-negative number")
    return args


def _fit_to_dark_window(img_bgr: np.ndarray, win_w: int, win_h: int) -> np.ndarray:
    """Scale img_bgr cleanly into (win_w, win_h) with deep cosmic dark background (zero white bars)."""
    if win_w < 320 or win_h < 240 or win_w > 4096 or win_h > 2560:
        return img_bgr
    ih, iw = img_bgr.shape[:2]
    if abs(win_w - iw) <= 4 and abs(win_h - ih) <= 4:
        return img_bgr
    scale = min(win_w / iw, win_h / ih)
    nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=interp)
    # Match Direction B Zine paper #F4EFE2 in BGR = (226, 239, 244)
    canvas = np.full((win_h, win_w, 3), (226, 239, 244), dtype=np.uint8)
    x0 = (win_w - nw) // 2
    y0 = (win_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def _launch_native_app_window(url: str):
    """Open URL in a frameless Chromium/Chrome/Edge --app window if available, else default browser."""
    system = platform.system()
    candidates: list[str] = []
    if system == "Linux":
        candidates = ["google-chrome-stable", "google-chrome", "chromium", "chromium-browser", "brave", "microsoft-edge"]
    elif system == "Darwin":
        candidates = [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        ]
    elif system == "Windows":
        candidates = ["chrome", "msedge", "brave"]

    for exe in candidates:
        path = shutil.which(exe) if not os.path.isabs(exe) else (exe if os.path.exists(exe) else None)
        if path:
            try:
                subprocess.Popen(
                    [path, f"--app={url}", "--window-size=1520,860"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return
            except OSError:
                continue
    webbrowser.open(url)


def open_camera(cam_index: int, width: int, height: int) -> cv2.VideoCapture:
    return open_local_camera(cam_index, width, height)


def _make_waiting_frame(title: str, subtitle: str, width: int = 1280, height: int = 720) -> np.ndarray:
    """Clean dark viewfinder placeholder while waiting for phone browser stream."""
    frame = np.full((height, width, 3), (20, 20, 20), dtype=np.uint8)
    cv2.putText(frame, title, (70, height // 2 - 18), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (21, 204, 250), 2, cv2.LINE_AA)
    cv2.putText(frame, subtitle, (70, height // 2 + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 239, 232), 1, cv2.LINE_AA)
    return frame


class AutoCapture:
    """Count a single hold using camera timestamps, independent of UI frame rate."""

    DELAYS = (2, 3, 5, 10, 15)
    DEFAULT_DELAY = 3
    MAX_GAP = 0.5

    def __init__(self):
        self.delay = self.DEFAULT_DELAY
        self.reset()

    def reset(self):
        self.pose = None
        self.started = self.last_match = 0.0
        self.captured = False

    def update(
        self, result: DetectionResult, frame_time: float, now: float, manual: bool = False,
        *, delay: int = DEFAULT_DELAY,
    ) -> int | None:
        """Return seconds left, zero once to take a photo, or None when idle."""
        pose = result.active_meme_id
        if delay != self.delay:
            self.delay = delay
            # Restart pending holds without rearming an already captured pose.
            if not self.captured:
                self.reset()
        if pose != self.pose:
            self.reset()
        if manual and pose:
            # A manual shot during the countdown replaces the pending automatic shot.
            self.pose = pose
            self.captured = True
        if not pose or self.captured:
            return None
        # A locked label can briefly outlive the gesture. Never shoot on that
        # grace period, or advance the timer by polling the same CV result.
        if now - frame_time > self.MAX_GAP or result.raw_meme_id != pose:
            return None
        if self.pose is None or frame_time - self.last_match > self.MAX_GAP:
            self.pose = pose
            self.started = frame_time
        self.last_match = frame_time
        remaining = self.delay - (frame_time - self.started)
        if remaining <= 0:
            self.captured = True
            return 0
        return math.ceil(remaining)


class AsyncCVWorker:
    """Runs MemeDetector.process_frame() on a dedicated background thread (1-slot latest-frame).

    Capture can continue while detection runs or waits for its next deadline.
    """

    def __init__(self, detector: MemeDetector, target_fps: float = 0.0):
        self.detector = detector
        self._last_run_ts = 0.0
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self.set_target_fps(target_fps)
        self.det_lock = threading.Lock()
        self._pending: tuple[np.ndarray, float] | None = None
        self._latest_result: DetectionResult = DetectionResult(
            active_meme_id=None,
            raw_meme_id=None,
            confidence=0.0,
            reason=tr("Waiting for a pose..."),
            signals=FrameSignals(),
        )
        self._result_seq: int = 0
        self._result_frame: np.ndarray | None = None
        self._result_time = 0.0
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def set_target_fps(self, fps: float) -> None:
        with self._cond:
            self._min_interval = 1.0 / fps if fps > 0 else 0.0
            self._next_run_ts = self._last_run_ts + self._min_interval
            self._cond.notify()

    def submit(self, frame_bgr: np.ndarray, now: float) -> None:
        with self._cond:
            self._pending = (frame_bgr, now)
            self._cond.notify()

    def latest(self) -> tuple[DetectionResult, int, np.ndarray | None, float]:
        with self._lock:
            return self._latest_result, self._result_seq, self._result_frame, self._result_time

    def reset(self, pack_id: str | None = None) -> None:
        with self._lock:
            self._pending = None
        with self.det_lock:
            self.detector.reset_temporal_state()
        pid = pack_id or self.detector.pack_id
        with self._lock:
            self._latest_result = DetectionResult(
                active_meme_id=None,
                raw_meme_id=None,
                confidence=0.0,
                reason=tr("Waiting for a pose..."),
                signals=FrameSignals(),
                pack_id=pid,
            )
            self._result_frame = None
            self._result_time = 0.0
            self._result_seq += 1

    def _advance_deadline(self, now: float) -> None:
        # Keep timer overshoot from accumulating. After a missed period,
        # restart from this frame instead of catching up in a burst.
        late = now - self._next_run_ts
        if late >= self._min_interval:
            self._next_run_ts = now
        self._last_run_ts = now
        self._next_run_ts += self._min_interval

    def _run(self) -> None:
        while True:
            with self._cond:
                while self._running:
                    if self._pending is None:
                        self._cond.wait()
                        continue
                    now = time.perf_counter()
                    rem = self._next_run_ts - now
                    if rem <= 0:
                        self._advance_deadline(now)
                        break
                    self._cond.wait(timeout=min(rem, threading.TIMEOUT_MAX))
                if not self._running:
                    return
                item = self._pending
                self._pending = None
            frame_bgr, ts = item
            try:
                with self.det_lock:
                    res = self.detector.process_frame(frame_bgr, now=ts)
            except Exception:
                continue
            with self._lock:
                self._latest_result = res
                self._result_frame = frame_bgr
                self._result_time = ts
                self._result_seq += 1

    def stop(self) -> None:
        with self._cond:
            self._running = False
            self._cond.notify_all()
        self._thread.join(timeout=2.0)


def switch_camera_resolution(
    cap: cv2.VideoCapture,
    cam_index: int,
    req_w: int,
    req_h: int,
    fallback_w: int,
    fallback_h: int,
) -> tuple[cv2.VideoCapture, int, int, bool]:
    """Safely reopen camera at (req_w, req_h) on the capture thread; fallback if opening fails."""
    try:
        cap.release()
    except Exception:
        pass
    time.sleep(0.06)
    try:
        new_cap = open_camera(cam_index, req_w, req_h)
        # Warm up 1 frame so actual frame dimensions settle
        ok, test_frame = new_cap.read()
        if ok and test_frame is not None:
            return new_cap, test_frame.shape[1], test_frame.shape[0], True
        aw = int(new_cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or req_w
        ah = int(new_cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or req_h
        return new_cap, aw, ah, True
    except RuntimeError:
        fb_cap = open_camera(cam_index, fallback_w, fallback_h)
        aw = int(fb_cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or fallback_w
        ah = int(fb_cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or fallback_h
        return fb_cap, aw, ah, False


def main() -> int:
    saved_backend = load_backend(BACKEND_PATH)
    args = parse_args(default_cv_fps=load_cv_fps(CV_FPS_PATH),
                      default_backend="cpu" if saved_backend == "npu" else saved_backend)
    if args.opencv_threads:
        cv2.setNumThreads(args.opencv_threads)
    init_pack_id = normalize_pack_id(args.pack)

    print(f"Initializing Meme Booth Multi-Pack V3 (initial pack: {init_pack_id})...")
    if args.backend == "npu":
        args.backend = "cpu"
        if args.npu is None:
            args.npu = True
    if args.npu is None:
        try:
            args.npu = NPU_PATH.read_text(encoding="ascii").strip() == "1"
        except (OSError, UnicodeError):
            args.npu = saved_backend == "npu"
    detector = MemeDetector(
        models_dir=BASE_DIR / "models",
        pack_id=init_pack_id,
        base_dir=BASE_DIR,
        detection_mode=args.engine,
        face_expressions_enabled=not args.no_face_memes,
        max_people=2 if args.two_people else 1,
        backend=args.backend,
        npu=args.npu,
    )
    print(f"[inference] Active AI backend: {detector.backend.active} (requested: {args.backend}, NPU: {detector.backend.npu_enabled})")
    renderer = MemeRenderer(base_dir=BASE_DIR, pack_id=init_pack_id)
    print(
        f"Loaded [{renderer.pack.id}] {len(renderer.images)}/{len(renderer.catalog)} images | "
        f"EmotiEffLib={detector.face_expr_analyzer.has_emotion_model} | "
        f"LibreFaceAU={detector.face_expr_analyzer.has_au_model} | "
        f"Calibrated={detector.personal.baseline.calibrated} | "
        f"Trained memes={len(detector.personal.trained_meme_ids())}"
    )

    cap: cv2.VideoCapture | None
    if args.camera_url:
        cap = open_url_camera(args.camera_url)
        init_source_id = f"url:{args.camera_url}"
        init_source_label = "IP Camera"
        init_cam_index: int | None = None
    else:
        cap = open_camera(args.camera, args.width, args.height)
        init_source_id = f"local:{args.camera}"
        init_cam_index = args.camera
        init_source_label = f"Cam {args.camera}"

    if args.lang != get_language():
        set_language(args.lang)
        renderer.refresh_language()
    snapshots_dir = BASE_DIR / "snapshots"
    pack_ctx: dict = {}

    def _refresh_pack_ctx():
        m_ids = [m["id"] for m in renderer.catalog]
        pack_ctx["meme_ids"] = m_ids
        pack_ctx["train_targets"] = [NEUTRAL_CLASS] + m_ids
        pack_ctx["name_map"] = {NEUTRAL_CLASS: tr("NEUTRAL (Resting)")} | {m["id"]: m["name"] for m in renderer.catalog}

    _refresh_pack_ctx()

    cur_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or args.width
    cur_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or args.height

    local_cams_cache = list_local_cameras(active_index=init_cam_index)
    init_is_android_usb = False
    for c in local_cams_cache:
        if c["id"] == init_source_id:
            if "android usb" in c.get("name", "").lower():
                init_is_android_usb = True
                init_source_label = "Android USB"
            else:
                init_source_label = f"Cam {c['index']}"
            break

    state: dict = {
        "mode_idx": MODES.index(args.mode),
        "engine_idx": ENGINES.index(args.engine),
        "debug": args.debug,
        "guide": False,
        "manual_idx": -1,
        "train_mode": False,
        "train_idx": 1,
        "toast": "",
        "toast_until": 0.0,
        "save_requested": False,
        "auto_capture": False,
        "auto_capture_delay": AutoCapture.DEFAULT_DELAY,
        "countdown": None,
        "photo_saved": None,
        "photo_notice_until": 0.0,
        "job": None,
        "cur_res": (cur_w, cur_h),
        "local_res": (cur_w, cur_h),
        "pending_res": None,
        "source_id": init_source_id,
        "source_label": init_source_label,
        "local_index": init_cam_index,
        "is_android_usb": init_is_android_usb,
        "mirror_override": None,
        "rotation": int(args.rotate),
        "flip_v": bool(args.flip_v),
        "last_url": args.camera_url,
        "pending_source": None,
        "local_cameras": local_cams_cache,
        "last_active_meme_id": None,
        "last_active_meme_name": "",
        "last_reason": "",
        "two_people": bool(args.two_people),
        "cv_fps_limit": args.cv_fps,
        "latest_strip_url": "",
        "latest_strip_name": "",
    }

    cv_worker = AsyncCVWorker(detector, target_fps=args.cv_fps)
    fps_lock = threading.Lock()
    backend_lock = threading.Lock()
    gpu_setup = GpuSetup(detector.backend, backend_lock, lambda mode: save_preference(BACKEND_PATH, mode))
    npu_setup = NpuSetup(detector.backend, backend_lock, lambda: save_preference(NPU_PATH, "1"))

    def backend_state():
        backend = detector.backend
        return {
            "inference_backend": backend.active,
            "backend_preference": backend.requested,
            "backend_switching": backend_lock.locked(),
            "npu_enabled": backend.npu_enabled,
            "npu_failed": backend.npu_failed,
            **npu_setup.state(),
            "npu_models": backend.npu_model_count,
            "npu_landmarks": backend.npu_landmarks_available,
            "npu_landmark_groups": sorted(backend.npu_landmark_groups),
            "npu_provider": backend.npu_provider,
            "npu_supported": npu_platform_supported(),
            "apple_silicon": sys.platform == "darwin" and platform.machine() == "arm64",
            "gpu_setup": gpu_setup.phase,
            "gpu_target": gpu_setup.target,
            "gpu_available": backend.available,
            "full_gpu_available": backend.full_available,
            "gpu_failed": backend.failed,
            "gpu_supported": sys.platform == "win32",
        }

    auto_capture = AutoCapture()
    strip_session = PhotoStripSession(total_shots=4, countdown_sec=5.0, flash_sec=0.22)
    cam_fps_times: deque[float] = deque(maxlen=25)
    last_phone_ts: float = 0.0
    last_phone_facing: str = "user"

    android_usb = AndroidUsbCamManager()
    managed_usb_index: int | None = None

    def _busy_v4l2_indices() -> set[int]:
        busy: set[int] = set()
        if state["local_index"] is not None:
            busy.add(int(state["local_index"]))
        u_idx = android_usb.active_index
        if u_idx is not None:
            busy.add(u_idx)
        return busy

    virtual_cam = VirtualCameraManager(
        width=1280,
        height=720,
        fps=30,
        mode=args.virtual_cam_mode,
        show_debug=False,
        flip_output=args.virtual_cam_flip,
        preferred_device=args.virtual_cam_device,
        busy_indices_provider=_busy_v4l2_indices,
    )

    def _refresh_local_cameras() -> list[dict]:
        excl = {virtual_cam.active_index} if virtual_cam.active_index is not None else None
        cams = list_local_cameras(active_index=state["local_index"], exclude_indices=excl)
        state["local_cameras"] = cams
        return cams

    def toggle_virtual_cam(force: str | None = None) -> tuple[bool, str]:
        if force == "stop" or (force is None and virtual_cam.is_running):
            virtual_cam.stop()
            msg = tr("Virtual camera stopped")
            set_toast(msg)
            return True, msg
        if force == "setup":
            ok_s, msg_s = virtual_cam.setup_linux_loopback(auto_start=True)
            set_toast(msg_s, 5.0)
            return ok_s, msg_s
        st_v = virtual_cam.status()
        if st_v.get("is_linux") and (st_v.get("needs_install") or st_v.get("needs_modprobe")):
            ok_s, msg_s = virtual_cam.setup_linux_loopback(auto_start=True)
            set_toast(msg_s, 5.0)
            return ok_s, msg_s
        ok_v, msg_v = virtual_cam.start()
        set_toast(msg_v, 4.0)
        return ok_v, msg_v

    if args.virtual_cam:
        ok_vc, msg_vc = virtual_cam.start()
        print(f"[VirtualCam] {msg_vc}")

    def set_toast(msg: str, duration: float = 3.0):
        state["toast"] = msg
        state["toast_until"] = time.monotonic() + duration

    def set_auto_capture_delay(seconds: int):
        state["auto_capture_delay"] = seconds
        set_toast(tr("Auto capture delay: {}s", seconds))

    def toggle_auto_capture():
        state["auto_capture"] = not state["auto_capture"]
        set_toast(
            tr("Hold a pose for {} seconds to take a photo.", state["auto_capture_delay"])
            if state["auto_capture"] else tr("Auto capture off")
        )

    def is_mirror_enabled() -> bool:
        is_rear_phone = state["source_id"] == "phone_web" and phone_server.facing == "environment"
        return should_mirror_frame(
            state["mirror_override"],
            args.no_mirror,
            state["is_android_usb"],
            is_rear_camera=is_rear_phone,
        )

    def orientation_state(mirror_active: bool | None = None) -> dict:
        return {
            "mirror": is_mirror_enabled() if mirror_active is None else mirror_active,
            "rotation": state["rotation"],
            "flip_v": state["flip_v"],
        }

    def toggle_mirror():
        nxt = not is_mirror_enabled()
        state["mirror_override"] = nxt
        set_toast(tr("Mirror camera: {}", on_off(nxt)))

    def set_rotation(deg: int):
        norm = int(deg) % 360
        if norm not in CAMERA_ROTATIONS:
            return
        state["rotation"] = norm
        cv_worker.reset()
        auto_capture.reset()
        set_toast(tr("Camera rotation: {}°", norm))

    def rotate_camera(delta: int = 90):
        set_rotation((state["rotation"] + delta) % 360)

    def apply_rotation_value(value: str) -> str | None:
        if value in ("cw", "90_cw", ""):
            rotate_camera(90)
        elif value in ("ccw", "90_ccw"):
            rotate_camera(-90)
        elif value in {"0", "90", "180", "270"}:
            set_rotation(int(value))
        else:
            return "Invalid rotation value"
        return None

    def toggle_flip_v():
        state["flip_v"] = not state["flip_v"]
        cv_worker.reset()
        auto_capture.reset()
        set_toast(tr("Flip camera vertically: {}", on_off(state["flip_v"])))

    def reset_orientation(*, notify: bool = True):
        state["rotation"] = 0
        state["flip_v"] = False
        state["mirror_override"] = None
        cv_worker.reset()
        auto_capture.reset()
        if notify:
            set_toast(tr("Camera orientation reset"))

    def on_phone_control(key: str, value: str) -> dict:
        if key == "rotate":
            err = apply_rotation_value(value)
            if err is not None:
                return {"error": err}
        elif key == "flip_h":
            toggle_mirror()
        elif key == "flip_v":
            toggle_flip_v()
        elif key == "reset_orientation":
            reset_orientation()
        else:
            return {"error": "Unsupported phone control"}
        return {"ok": True, **orientation_state(), "toast": state["toast"]}

    phone_server = PhoneCameraServer(
        port=args.phone_port,
        base_dir=BASE_DIR,
        status_provider=lambda: {
            "active_meme_id": state["last_active_meme_id"],
            "active_meme_name": state["last_active_meme_name"],
            "countdown": state["countdown"] if state["source_id"] == "phone_web" else None,
            "photo_saved": state["photo_saved"] if state["source_id"] == "phone_web" else None,
            "reason": state["last_reason"],
            **orientation_state(),
        },
        control_handler=on_phone_control,
    )

    def get_cameras_info() -> dict:
        return {
            "active_source": state["source_id"],
            "active_label": state["source_label"],
            "local": state["local_cameras"],
            "last_url": state["last_url"],
            "phone": phone_server.info(),
            "android_usb": android_usb.status(),
        }

    def build_web_state(
        *,
        cam_w: int,
        cam_h: int,
        manual_id: str | None,
        mirror_active: bool,
        toast: str,
        result: DetectionResult | None = None,
        display_fps: float = 0.0,
        countdown: int | None = None,
        trained_counts: dict[str, int] | None = None,
        banner_overlay: dict | None = None,
        strip_state: dict | None = None,
        reason_override: str | None = None,
        phone_connected: bool | None = None,
        phone_fps: float | None = None,
    ) -> dict:
        payload = {
            "language": get_language(),
            "auto_capture": state["auto_capture"],
            "auto_capture_delay": state["auto_capture_delay"],
            "countdown": countdown,
            "photo_saved": state["photo_saved"],
            "pack_id": detector.pack_id,
            "pack_name": renderer.pack.name,
            "pack_short_name": renderer.pack.short_name,
            "brand_name": renderer.pack.brand_name,
            "uses_phone": renderer.pack.uses_phone,
            "idle": renderer.pack.idle,
            "active_meme_id": None,
            "raw_meme_id": None,
            "manual_meme_id": manual_id,
            "confidence": 0.0,
            "reason": reason_override or "",
            "source": "auto",
            "hold_progress": 0.0,
            "fps": round(display_fps, 1),
            "cv_fps": 0.0,
            "cv_fps_limit": state["cv_fps_limit"],
            **backend_state(),
            "cam_w": cam_w,
            "cam_h": cam_h,
            "res_presets": [f"{w}x{h}" for w, h in RES_PRESETS],
            "camera_source": state["source_id"],
            "camera_label": state["source_label"],
            "phone_connected": phone_server.is_connected() if phone_connected is None else phone_connected,
            "phone_fps": round(phone_server.phone_fps(), 1) if phone_fps is None else phone_fps,
            "hands": 0,
            "ml_gestures": "—",
            "gesture_active": False,
            "cups": 0,
            "cup_held": False,
            "phones": 0,
            "phone_held": False,
            "face_expressions": detector.face_expressions_enabled,
            "top_emotion": "—",
            "active_aus": "—",
            "is_talking": False,
            "mode": MODES[state["mode_idx"]],
            "engine": detector.detection_mode,
            "debug": state["debug"],
            **orientation_state(mirror_active),
            "calibrated": detector.personal.baseline.calibrated,
            "trained_counts": (
                trained_counts
                if trained_counts is not None
                else {k: len(v) for k, v in detector.personal.samples.items()}
            ),
            "job": banner_overlay,
            "vcam_running": virtual_cam.is_running,
            "vcam_fps": round(virtual_cam.output_fps(), 1) if virtual_cam.is_running else 0.0,
            "vcam_mode": virtual_cam.mode,
            "vcam_debug": virtual_cam.show_debug,
            "two_people": state["two_people"],
            "people_count": 0,
            "secondary_meme_id": None,
            "secondary_confidence": 0.0,
            "secondary_reason": "",
            "strip": strip_state,
            "latest_strip_url": state["latest_strip_url"],
            "latest_strip_name": state["latest_strip_name"],
            "toast": toast,
        }
        if result is not None:
            sig = result.signals
            gest_str, gest_active = summarize_debug_gestures(result, pack_id=detector.pack_id)
            fx = sig.face_expr
            au_tags = fx.active_au_tags()[:5] if (fx is not None and fx.has_au) else []
            payload.update(
                {
                    "active_meme_id": result.active_meme_id,
                    "raw_meme_id": result.raw_meme_id,
                    "confidence": round(result.confidence, 3),
                    "reason": reason_override if reason_override is not None else result.reason,
                    "source": result.source,
                    "hold_progress": round(result.hold_progress, 3),
                    "cv_fps": round(result.fps, 1),
                    "hands": len(sig.hands),
                    "ml_gestures": gest_str,
                    "gesture_active": gest_active,
                    "cups": len(sig.cups),
                    "cup_held": sig.cup_is_held,
                    "phones": len(sig.phones),
                    "phone_held": sig.phone_is_held,
                    "top_emotion": f"{fx.top_emotion} {fx.top_emotion_score:.0%}" if (fx is not None and fx.has_emotion) else "—",
                    "active_aus": ", ".join(au_tags) if au_tags else "—",
                    "is_talking": sig.is_talking,
                    "people_count": int(getattr(result, "people_count", 0)),
                    "secondary_meme_id": None if manual_id else getattr(result, "secondary_meme_id", None),
                    "secondary_confidence": round(float(getattr(result, "secondary_confidence", 0.0)), 3),
                    "secondary_reason": getattr(result, "secondary_reason", ""),
                }
            )
        return payload

    def set_cv_fps(fps: int):
        # Serialize concurrent changes from multiple Web Booth tabs.
        with fps_lock:
            cv_worker.set_target_fps(fps)
            state["cv_fps_limit"] = fps
            try:
                save_cv_fps(CV_FPS_PATH, fps)
            except OSError:
                set_toast(tr("Detection FPS changed for this session only. Could not save the setting."))
            else:
                set_toast(tr("Detection FPS set to {}", str(fps) if fps else tr("Unlimited")))

    def toggle_two_people():
        target = 1 if state["two_people"] else 2
        with cv_worker.det_lock:
            actual = detector.set_max_people(target)
        state["two_people"] = actual >= 2
        set_toast(tr("2-person mode: {}", on_off(state["two_people"])))

    def toggle_photo_strip(action: str = "toggle"):
        if action == "cancel" or (action == "toggle" and strip_session.active):
            strip_session.cancel()
            set_toast(tr("4-cut photo strip canceled"))
            return
        state["manual_idx"] = -1
        state["guide"] = False
        state["job"] = None
        strip_session.start()
        set_toast(tr("4-cut photo strip started — strike 4 poses!"), 3.5)

    def save_photo_strip(shots: list[StripShot]) -> str:
        strip_bgr = compose_four_cut_strip(
            shots=shots,
            pack_name=renderer.pack.name,
            brand_name=renderer.pack.brand_name,
            font_mgr=renderer.fonts,
        )
        fname = snapshots_dir / f"strip_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        try:
            snapshots_dir.mkdir(parents=True, exist_ok=True)
            saved = cv2.imwrite(str(fname), strip_bgr)
        except (OSError, cv2.error):
            saved = False
        if saved:
            url = f"/snapshots/{fname.name}"
            state["latest_strip_url"] = url
            state["latest_strip_name"] = fname.name
            set_toast(tr("4-cut photo strip saved: snapshots/{}", fname.name), 4.5)
            return url
        set_toast(tr("Could not save the 4-cut strip to snapshots/"), 4.0)
        return ""

    def save_snapshot(image: np.ndarray):
        fname = snapshots_dir / f"meme_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
        try:
            snapshots_dir.mkdir(parents=True, exist_ok=True)
            saved = cv2.imwrite(str(fname), image, [cv2.IMWRITE_JPEG_QUALITY, 94])
        except (OSError, cv2.error):
            saved = False
        state["photo_saved"] = saved
        state["photo_notice_until"] = time.monotonic() + 1.5
        set_toast(tr("Snapshot saved: snapshots/{}", fname.name) if saved else tr("Could not save the photo to snapshots/"))

    def start_calibration():
        now = time.monotonic()
        state["job"] = {
            "kind": "calibrate",
            "target_id": NEUTRAL_CLASS,
            "prep_end": now + 0.8,
            "end_at": now + 2.8,
            "samples": [],
        }
        set_toast(tr("Preparing to calibrate your neutral pose (2s)..."), 3.0)

    def start_recording(target_id: str):
        now = time.monotonic()
        state["job"] = {
            "kind": "record",
            "target_id": target_id,
            "prep_end": now + 0.9,
            "end_at": now + 2.9,
            "samples": [],
        }
        set_toast(tr("Preparing to record 2s for {}", pack_ctx['name_map'].get(target_id, target_id)), 3.2)

    web_server: WebStreamServer | None = None

    def switch_language(language: str):
        with cv_worker.det_lock:
            set_language(language)
            renderer.refresh_language()
            _refresh_pack_ctx()
            if state["source_id"] == "phone_web":
                state["source_label"] = tr("Phone · Web QR")
            if web_server is not None:
                web_server.set_catalog(renderer.catalog)
            set_toast(tr("Language: English"))

    def _next_pack_id(current_id: str) -> str:
        order = discover_pack_ids(BASE_DIR)
        if not order:
            return current_id
        if current_id in order:
            return order[(order.index(current_id) + 1) % len(order)]
        return order[0]

    def switch_pack(new_pack_id: str):
        pid = normalize_pack_id(new_pack_id)
        with cv_worker.det_lock:
            detector.set_pack(pid)
            renderer.set_pack(pid)
        cv_worker.reset(pack_id=pid)
        _refresh_pack_ctx()
        state["manual_idx"] = -1
        state["train_mode"] = False
        state["train_idx"] = 1
        state["job"] = None
        if web_server is not None:
            web_server.set_catalog(renderer.catalog)
        set_toast(tr("Switched to {}", renderer.pack.name), 3.5)

    if args.calibrate:
        start_calibration()

    use_web = not args.desktop or args.web or args.app
    if use_web:
        gpu_setup.start()
        npu_setup.start()

        def on_web_control(key: str, value: str) -> dict:
            meme_ids = pack_ctx["meme_ids"]
            train_targets = pack_ctx["train_targets"]
            name_map = pack_ctx["name_map"]
            if key == "language":
                switch_language(value)
            elif key == "pack":
                if value == "cycle":
                    switch_pack(_next_pack_id(detector.pack_id))
                else:
                    switch_pack(value)
            elif key == "mode" and value in MODES:
                state["mode_idx"] = MODES.index(value)
                set_toast(tr("Layout changed to {}", tr(MODE_LABELS[value])))
            elif key == "engine" and value in ENGINES:
                state["engine_idx"] = ENGINES.index(value)
                detector.detection_mode = value
                set_toast(tr("Engine changed to {}", tr(ENGINE_LABELS[value])))
            elif key == "cycle_engine":
                state["engine_idx"] = (state["engine_idx"] + 1) % len(ENGINES)
                detector.detection_mode = ENGINES[state["engine_idx"]]
                set_toast(tr("Engine changed to {}", tr(ENGINE_LABELS[detector.detection_mode])))
            elif key in ("inference_backend", "npu_enabled"):
                toggle = key == "npu_enabled"
                if (toggle and value not in ("0", "1")) or (not toggle and value not in BACKENDS):
                    return {"error": "Invalid inference backend"}
                if not toggle and value in ("directml", "full-gpu"):
                    gpu_setup.request(value)
                    return backend_state()
                if ((toggle and value == "1") or value == "npu") and npu_setup.needs_setup():
                    npu_setup.request()
                    return backend_state()
                if not backend_lock.acquire(blocking=False):
                    return {**backend_state(), "toast": tr("Switching AI processor…")}
                toast = ""
                try:
                    if toggle or value == "npu":
                        enabled = value != "0"
                        detector.backend.set_npu(enabled)
                        applied = detector.backend.npu_enabled == enabled
                        path, setting = NPU_PATH, str(int(enabled))
                    else:
                        detector.backend.select(value)
                        if gpu_setup.phase in ("failed", "unsaved"):
                            gpu_setup.phase = "ready"
                        applied = True
                        path, setting = BACKEND_PATH, value
                    if applied:
                        try:
                            save_preference(path, setting)
                        except OSError:
                            toast = tr("Could not save the AI processor setting. It applies to this session only.")
                finally:
                    backend_lock.release()
                return {**backend_state(), "toast": toast}
            elif key == "cv_fps_limit":
                if value not in {str(fps) for fps in CV_FPS_PRESETS}:
                    return {"error": "Invalid detection FPS preset"}
                set_cv_fps(int(value))
                return {"cv_fps_limit": state["cv_fps_limit"], "toast": state["toast"]}
            elif key == "calibrate":
                start_calibration()
            elif key == "record" and value in train_targets:
                state["train_idx"] = train_targets.index(value)
                state["manual_idx"] = -1
                start_recording(value)
            elif key == "clear_train" and value in train_targets:
                with cv_worker.det_lock:
                    detector.personal.clear_class(value)
                set_toast(tr("Cleared training samples for {}", name_map.get(value, value)))
            elif key == "preview":
                if not value:
                    state["manual_idx"] = -1
                    set_toast(tr("Preview off — automatic detection resumed"))
                elif value in meme_ids:
                    idx = meme_ids.index(value)
                    if state["manual_idx"] == idx:
                        state["manual_idx"] = -1
                        set_toast(tr("Preview off — automatic detection resumed"))
                    else:
                        state["manual_idx"] = idx
                        set_toast(tr("Previewing {} (click again or press Esc to exit)", name_map.get(value, value)))
            elif key == "auto_capture_delay":
                if value in map(str, AutoCapture.DELAYS):
                    set_auto_capture_delay(int(value))
            elif key == "toggle":
                if value == "auto_capture":
                    toggle_auto_capture()
                elif value == "mirror":
                    toggle_mirror()
                elif value == "flip_v":
                    toggle_flip_v()
                elif value == "two_people":
                    toggle_two_people()
                elif value == "debug":
                    state["debug"] = not state["debug"]
                    set_toast(tr("Skeleton and telemetry: {}", on_off(state["debug"])))
                elif value == "face_expr":
                    detector.face_expressions_enabled = not detector.face_expressions_enabled
                    set_toast(
                        tr("Facial expressions (EmotiEffLib + LibreFace AU): {}",
                           on_off(detector.face_expressions_enabled))
                    )
                elif value == "guide":
                    state["guide"] = not state["guide"]
            elif key == "rotate":
                err = apply_rotation_value(value)
                if err is not None:
                    return {"error": err}
            elif key == "reset_orientation":
                reset_orientation()
            elif key == "strip":
                if value == "start":
                    toggle_photo_strip("start")
                elif value == "cancel":
                    toggle_photo_strip("cancel")
                else:
                    toggle_photo_strip("toggle")
            elif key == "snapshot":
                state["save_requested"] = True
                set_toast(tr("Saving snapshot to snapshots/..."))
            elif key == "resolution":
                if value == "cycle":
                    cur = state["cur_res"]
                    idx = (RES_PRESETS.index(cur) + 1) % len(RES_PRESETS) if cur in RES_PRESETS else 3
                    state["pending_res"] = RES_PRESETS[idx]
                    set_toast(tr("Changing camera resolution to {}×{}...", RES_PRESETS[idx][0], RES_PRESETS[idx][1]))
                else:
                    parsed = parse_resolution_str(value)
                    if parsed is None:
                        set_toast(tr("Invalid resolution (enter width × height from 160×120 to 3840×2160)"))
                    else:
                        state["pending_res"] = parsed
                        set_toast(tr("Changing camera resolution to {}×{}...", parsed[0], parsed[1]))
            elif key == "refresh_cameras":
                _refresh_local_cameras()
                set_toast(tr("Local cameras found: {}", len(state['local_cameras'])))
            elif key == "virtual_cam":
                if value == "start":
                    toggle_virtual_cam("start")
                elif value == "stop":
                    toggle_virtual_cam("stop")
                elif value == "setup":
                    toggle_virtual_cam("setup")
                else:
                    toggle_virtual_cam()
            elif key == "virtual_cam_resolution":
                size = None if value == "auto" else parse_resolution_str(value)
                if value != "auto" and (size is None or size[0] < 320 or size[1] < 240 or any(n % 2 for n in size)):
                    set_toast(tr("Use even dimensions from 320×240 to 3840×2160."))
                elif not virtual_cam.set_output_size(size):
                    set_toast(tr("Stop the virtual camera before changing resolution."))
            elif key == "virtual_cam_mode" and value in VCAM_MODES:
                virtual_cam.set_mode(value)
                lbl_m = tr("Follow booth layout") if value == "auto" else tr(MODE_LABELS[value])
                set_toast(tr("Virtual camera layout: {}", lbl_m))
            elif key == "virtual_cam_debug":
                nxt_d = (not virtual_cam.show_debug) if value == "toggle" else (value in ("1", "true", "on"))
                virtual_cam.set_show_debug(nxt_d)
                set_toast(tr("Virtual camera debug overlay: {}", on_off(virtual_cam.show_debug)))
            elif key == "virtual_cam_blur":
                enabled = not virtual_cam.blur_sides if value == "toggle" else value in ("1", "true", "on")
                virtual_cam.set_blur_sides(enabled)
                set_toast(tr("Virtual camera background blur: {}", on_off(enabled)))
            elif key == "virtual_cam_flip":
                nxt_f = (not virtual_cam.flip_output) if value == "toggle" else (value in ("1", "true", "on"))
                virtual_cam.set_flip_output(nxt_f)
                set_toast(tr("Virtual camera horizontal flip: {}", on_off(virtual_cam.flip_output)))
            elif key == "phone_server":
                if value == "start":
                    try:
                        info = phone_server.start()
                        set_toast(tr("Phone camera server started at {}", info['url']), 3.5)
                    except Exception as e:
                        set_toast(tr("Could not start the phone camera server: {}", e), 4.0)
                elif value == "disconnect":
                    phone_server.disconnect()
                    set_toast(tr("Phone disconnected"))
                elif value == "stop":
                    phone_server.stop()
                    if state["source_id"] == "phone_web":
                        state["pending_source"] = f"local:{args.camera}"
                    set_toast(tr("Phone camera server stopped"))
            elif key == "camera_source":
                if value == "phone_web":
                    try:
                        phone_server.start()
                        state["pending_source"] = "phone_web"
                        set_toast(tr("Switching to phone camera (/phone)..."), 3.5)
                    except Exception as e:
                        set_toast(tr("Phone server error: {}", e), 4.0)
                elif value.startswith("local:"):
                    state["pending_source"] = value
                    set_toast(tr("Switching to {}...", value.replace('local:', 'Camera ')))
                elif value.startswith("url:"):
                    url_v = value[4:].strip()
                    if not url_v.startswith(("http://", "https://", "rtsp://")):
                        set_toast(tr("Invalid URL (expected http://, https:// or rtsp://)"), 3.5)
                    else:
                        state["last_url"] = url_v
                        state["pending_source"] = f"url:{url_v}"
                        set_toast(tr("Connecting to IP camera: {}...", url_v), 3.5)
                elif value.startswith(("android_usb_install", "android_usb:")):
                    _, _, selection = value.partition(":")
                    facing, _, device_id = selection.partition(":")
                    rw, rh = state["local_res"]

                    def _on_usb_ready(sink_idx: int):
                        state["local_cameras"] = list_local_cameras(active_index=state["local_index"])
                        state["pending_source"] = f"local:{sink_idx}"

                    _, msg_i = android_usb.install_dependencies(
                        auto_start_facing=facing or None,
                        size=f"{rw}x{rh}",
                        device_id=device_id,
                        on_started=_on_usb_ready,
                    )
                    set_toast(msg_i, 4.5)
                elif value == "android_usb_stop":
                    android_usb.stop()
                    state["local_cameras"] = list_local_cameras(active_index=state["local_index"])
                    state["pending_source"] = f"local:{args.camera}"
                    set_toast(tr("Android USB camera stopped. Returning to the default webcam."))
            return {
                "language": get_language(),
                "auto_capture": state["auto_capture"],
                "auto_capture_delay": state["auto_capture_delay"],
                "two_people": state["two_people"],
                "strip": strip_session.update(),
                "latest_strip_url": state["latest_strip_url"],
                "latest_strip_name": state["latest_strip_name"],
                "pack_id": detector.pack_id,
                "pack": renderer.pack.summary_dict(),
                "catalog": renderer.catalog,
                "mode": MODES[state["mode_idx"]],
                "engine": detector.detection_mode,
                "calibrated": detector.personal.baseline.calibrated,
                "trained_count": len(detector.personal.trained_meme_ids()),
                "debug": state["debug"],
                **orientation_state(),
                "face_expressions": detector.face_expressions_enabled,
                "camera_source": state["source_id"],
                "camera_label": state["source_label"],
                "cam_w": state["cur_res"][0],
                "cam_h": state["cur_res"][1],
                "toast": state["toast"],
                "cameras": get_cameras_info(),
                "virtual_cam": virtual_cam.status(),
            }

        web_server = WebStreamServer(
            args.host,
            args.port,
            on_web_control,
            base_dir=BASE_DIR,
            catalog=renderer.catalog,
            cameras_provider=get_cameras_info,
            packs_provider=lambda: list_packs(BASE_DIR),
            virtual_cam_provider=virtual_cam.status,
        )
        web_server.start()
        url = f"http://{args.host}:{args.port}"
        if args.app:
            print(f"\nOpening the Meme Booth app window at {url}")
            threading.Timer(0.35, _launch_native_app_window, args=(url,)).start()
        else:
            print(f"\nMeme Booth Web Studio is running at {url}")
            if not args.no_open:
                print("Opening your browser... Press Ctrl+C to stop.\n")
                threading.Timer(0.35, webbrowser.open, args=(url,)).start()
            else:
                print("Open the link above in your browser. Press Ctrl+C to stop.\n")
    else:
        print("\nOpening Meme Booth (OpenCV desktop window)...")
        print(
            "Keyboard shortcuts:\n"
            "  [L] Switch language  |  [K] Switch meme packs  |  [G] Show pose guide\n"
            "  [M] Change layout (split / PiP / full screen)  |  [F] Toggle facial expressions\n"
            "  [R] Change resolution  |  [B] Calibrate for 2s  |  [C] Switch cameras\n"
            "  [A] Toggle auto capture  |  [Y] Cycle auto capture delay  |  [4] 4-cut strip  |  [2] 2-person mode\n"
            "  [V] Virtual cam  |  [I] Detection FPS  |  [O] Rotate 90°  |  [H] Mirror  |  [U] Flip V\n"
            "  [S] Capture  |  [Q] Quit  |  [T] Teach a pose ([ / ], SPACE, X)  |  [P] Engine  |  [D] Debug\n"
        )

    window_name = "Meme Booth"
    window_created = False

    try:
        while True:
            # 1. Hot-switch camera source safely on capture thread
            pending_src = state["pending_source"]
            if pending_src is not None:
                auto_capture.reset()
                state["pending_source"] = None
                prev_src = state["source_id"]
                prev_label = state["source_label"]
                prev_idx = state["local_index"]
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cap = None
                    time.sleep(0.06)

                if pending_src == "phone_web":
                    managed_usb_index = None
                    state["source_id"] = "phone_web"
                    state["source_label"] = tr("Phone · Web QR")
                    state["local_index"] = None
                    state["is_android_usb"] = False
                    reset_orientation(notify=False)
                    cam_fps_times.clear()
                    set_toast(tr("Switched to phone camera. Scan the QR code and start streaming on your phone."), 4.0)
                elif pending_src.startswith("local:"):
                    new_idx = int(pending_src.split(":", 1)[1])
                    rw, rh = state["local_res"]
                    try:
                        cap = open_local_camera(new_idx, rw, rh)
                        state["source_id"] = pending_src
                        state["local_index"] = new_idx
                        cam_entry = next((c for c in state["local_cameras"] if c["id"] == pending_src), None)
                        managed_usb_index = new_idx if android_usb.active_index == new_idx else None
                        is_usb_cam = bool(
                            managed_usb_index is not None
                            or (cam_entry is not None and "android usb" in cam_entry.get("name", "").lower())
                        )
                        short_nm = "Android USB" if is_usb_cam else f"Cam {new_idx}"
                        state["source_label"] = short_nm
                        state["is_android_usb"] = is_usb_cam
                        reset_orientation(notify=False)
                        cam_fps_times.clear()
                        set_toast(tr("Switched to {}", cam_entry['name'] if cam_entry else short_nm), 3.0)
                    except RuntimeError as e:
                        set_toast(tr("{} — keeping the previous source", e), 4.0)
                        if prev_idx is not None:
                            cap = open_local_camera(prev_idx, rw, rh)
                        state["source_id"] = prev_src
                        state["source_label"] = prev_label
                        state["local_index"] = prev_idx
                elif pending_src.startswith("url:"):
                    url_v = pending_src[4:]
                    try:
                        cap = open_url_camera(url_v)
                        managed_usb_index = None
                        state["source_id"] = pending_src
                        state["source_label"] = "IP Camera"
                        state["local_index"] = None
                        state["is_android_usb"] = False
                        reset_orientation(notify=False)
                        cam_fps_times.clear()
                        set_toast(tr("Connected to IP camera: {}", url_v), 3.5)
                    except RuntimeError as e:
                        set_toast(tr("{} — returning to the previous source", e), 4.5)
                        rw, rh = state["local_res"]
                        if prev_idx is not None:
                            cap = open_local_camera(prev_idx, rw, rh)
                        state["source_id"] = prev_src
                        state["source_label"] = prev_label
                        state["local_index"] = prev_idx

            # 2. Hot-switch camera resolution (local cameras)
            pending_res = state["pending_res"]
            if pending_res is not None:
                state["pending_res"] = None
                req_w, req_h = pending_res
                if state["local_index"] is None or cap is None:
                    set_toast(tr("For network sources, change the resolution on the phone or in the IP camera app."), 3.5)
                else:
                    prev_w, prev_h = state["cur_res"]
                    cap, actual_w, actual_h, ok_sw = switch_camera_resolution(
                        cap, state["local_index"], req_w, req_h, prev_w, prev_h
                    )
                    state["cur_res"] = (actual_w, actual_h)
                    state["local_res"] = (actual_w, actual_h)
                    cv_worker.reset()
                    cam_fps_times.clear()
                    if not ok_sw:
                        set_toast(tr("Could not open {}×{}, keeping {}×{}", req_w, req_h, actual_w, actual_h), 3.5)
                    elif actual_w == req_w and actual_h == req_h:
                        set_toast(tr("Camera resolution set to {}×{}", actual_w, actual_h), 3.0)
                    else:
                        set_toast(tr("Using the closest resolution: {}×{} (requested {}×{})", actual_w, actual_h, req_w, req_h), 4.0)

            # A managed USB stream may disappear while its loopback device still exists.
            if managed_usb_index is not None and android_usb.disconnected(managed_usb_index):
                managed_usb_index = None
                if cap is not None:
                    cap.release()
                    cap = None
                state["local_index"] = None
                state["source_id"] = "usb_disconnected"
                state["is_android_usb"] = False
                state["countdown"] = None
                state["photo_saved"] = None
                auto_capture.reset()
                cv_worker.reset()
                set_toast(tr("Android USB disconnected. Choose a camera in URL & USB."), 5.0)

            if state["source_id"] == "usb_disconnected":
                if web_server is not None:
                    placeholder = _make_waiting_frame("Android USB", "URL & USB")
                    web_server.update_cam_frame(placeholder)
                    web_server.update_state(build_web_state(
                        cam_w=placeholder.shape[1], cam_h=placeholder.shape[0], manual_id=None, mirror_active=False,
                        toast=state["toast"] if time.monotonic() < state["toast_until"] else "",
                        reason_override=tr("Android USB disconnected. Choose a camera in URL & USB."),
                    ))
                time.sleep(0.15)
                continue

            # 3. Acquire next frame from active source (Phone Web Server OR Local/URL VideoCapture)
            if state["source_id"] == "phone_web":
                frame, cur_phone_ts, cur_phone_facing = phone_server.wait_for_frame(last_phone_ts, timeout=0.05)
                if frame is None:
                    if not phone_server.is_connected():
                        auto_capture.reset()
                        state["countdown"] = None
                        state["photo_saved"] = None
                        placeholder = _make_waiting_frame(
                            tr("Waiting for phone camera (/phone)..."),
                            tr("Scan the QR code or open {}", phone_server.url),
                        )
                        if web_server is not None:
                            meme_ids = pack_ctx["meme_ids"]
                            waiting_manual = meme_ids[state["manual_idx"]] if 0 <= state["manual_idx"] < len(meme_ids) else None
                            web_server.update_cam_frame(placeholder, quality=80)
                            web_server.update_state(
                                build_web_state(
                                    cam_w=placeholder.shape[1],
                                    cam_h=placeholder.shape[0],
                                    manual_id=waiting_manual,
                                    mirror_active=is_mirror_enabled(),
                                    toast=state["toast"] if time.monotonic() < state["toast_until"] else "",
                                    strip_state=strip_session.update(),
                                    reason_override=tr("Waiting for a phone to connect to {}...", phone_server.url),
                                    phone_connected=False,
                                    phone_fps=0.0,
                                )
                            )
                        time.sleep(0.05)
                    continue
                if cur_phone_facing != last_phone_facing:
                    last_phone_facing = cur_phone_facing
                    state["mirror_override"] = None
                last_phone_ts = cur_phone_ts
            else:
                if cap is None:
                    time.sleep(0.05)
                    continue
                if managed_usb_index is not None and cap.getBackendName() == "V4L2":
                    # Avoid blocking on a loopback reader after its producer exits.
                    try:
                        ready, _ = cv2.VideoCapture.waitAny([cap], 100_000_000)
                        if not ready:
                            continue
                        ok, frame = cap.retrieve()
                    except cv2.error:
                        if android_usb.disconnected(managed_usb_index):
                            continue
                        ok, frame = cap.read()
                else:
                    ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.02)
                    continue

            raw_w, raw_h = frame.shape[1], frame.shape[0]
            state["cur_res"] = (raw_w, raw_h)
            if state["local_index"] is not None:
                state["local_res"] = (raw_w, raw_h)

            mirror_active = is_mirror_enabled()
            frame = orient_camera_frame(
                frame,
                rotation=state["rotation"],
                mirror=mirror_active,
                flip_v=state["flip_v"],
            )

            now = time.monotonic()
            cam_fps_times.append(now)
            cam_fps = 0.0
            if len(cam_fps_times) >= 2:
                dt_c = cam_fps_times[-1] - cam_fps_times[0]
                if dt_c > 1e-3:
                    cam_fps = (len(cam_fps_times) - 1) / dt_c

            # Non-blocking submit to background CV worker so capture + MJPEG stays locked at full 30 FPS!
            detector.adaptive_objects = not (
                args.always_detect_objects or state["debug"] or (virtual_cam.is_running and virtual_cam.show_debug)
            )
            cv_worker.submit(frame, now)
            result, res_seq, matched_frame, frame_time = cv_worker.latest()

            meme_ids = pack_ctx["meme_ids"]
            train_targets = pack_ctx["train_targets"]
            name_map = pack_ctx["name_map"]

            banner_overlay = None
            job = state["job"]
            if job is not None:
                target_id = job["target_id"]
                target_label = name_map.get(target_id, target_id)
                if now < job["prep_end"]:
                    rem = max(0.0, job["prep_end"] - now)
                    banner_overlay = {
                        "phase": "prep",
                        "title": tr("GET READY ({:.1f}s) — {}", rem, target_label),
                        "subtitle": (
                            tr("Sit naturally with your hands down...")
                            if job["kind"] == "calibrate"
                            else tr("Strike the pose you want to teach!")
                        ),
                        "progress": 1.0 - rem / 0.9,
                    }
                elif now < job["end_at"]:
                    if res_seq > 0 and res_seq != job.get("last_seq", -1):
                        job["samples"].append(result.signals)
                        job["last_seq"] = res_seq
                    total_d = max(job["end_at"] - job["prep_end"], 0.1)
                    banner_overlay = {
                        "phase": "recording",
                        "title": tr("RECORDING ({} frames) — {}", len(job['samples']), target_label),
                        "subtitle": (
                            tr("Sit normally, talk or look at the screen...")
                            if job["kind"] == "calibrate"
                            else tr("Hold your pose. Vary your hand angle slightly to improve detection.")
                        ),
                        "progress": (now - job["prep_end"]) / total_d,
                    }
                else:
                    samples = job["samples"]
                    if job["kind"] == "calibrate":
                        with cv_worker.det_lock:
                            detector.personal.set_baseline_from_frames(samples)
                        set_toast(tr("Neutral pose saved ({} frames)!", len(samples)), 4.0)
                    else:
                        with cv_worker.det_lock:
                            cnt = detector.personal.add_recorded_batch(target_id, samples, replace=False)
                        set_toast(tr("Learned '{}' ({} samples total)!", target_label, cnt), 4.0)
                    state["job"] = None

            manual_id = meme_ids[state["manual_idx"]] if 0 <= state["manual_idx"] < len(meme_ids) else None
            train_overlay = {"target_id": train_targets[state["train_idx"]]} if state["train_mode"] else None
            trained_counts = {k: len(v) for k, v in detector.personal.samples.items()}
            shown_now = manual_id or result.active_meme_id
            state["last_active_meme_id"] = shown_now
            state["last_active_meme_name"] = renderer.by_id.get(shown_now, {}).get("name_en", "")
            state["last_reason"] = result.reason
            display_fps = phone_server.phone_fps() if state["source_id"] == "phone_web" else cam_fps

            # 4-Cut Photo Strip state machine (takes precedence over AutoCapture while active)
            strip_state = strip_session.update(now)
            if strip_state is not None and strip_state.get("capture_now"):
                shot_cam = draw_debug_on_cam(frame, result, show_phone=renderer.pack.uses_phone) if state["debug"] else frame.copy()
                p1_id = shown_now
                p1_meta = renderer.by_id.get(p1_id) if p1_id else None
                p1_rgb = renderer.get_meme_rgb(p1_id, now=now) if p1_id else None
                p2_id = None if manual_id else getattr(result, "secondary_meme_id", None)
                p2_meta = renderer.by_id.get(p2_id) if p2_id else None
                p2_rgb = renderer.get_meme_rgb(p2_id, now=now) if p2_id else None
                shot = StripShot(
                    cam_bgr=shot_cam,
                    meme_id=p1_id,
                    meme_name=p1_meta["name"] if p1_meta else "",
                    meme_rgb=p1_rgb.copy() if p1_rgb is not None else None,
                    secondary_meme_name=p2_meta["name"] if p2_meta else "",
                    secondary_meme_rgb=p2_rgb.copy() if p2_rgb is not None else None,
                )
                done_strip = strip_session.record_shot(shot, now=now)
                if done_strip:
                    save_photo_strip(list(strip_session.shots))
                    strip_state = None
                else:
                    strip_state = strip_session.update(now)

            countdown = None
            if (
                state["auto_capture"]
                and strip_state is None
                and matched_frame is not None
                and result.pack_id == detector.pack_id
                and not (manual_id or job or train_overlay or state["guide"])
            ):
                countdown = auto_capture.update(
                    result, frame_time, now, manual=state["save_requested"], delay=state["auto_capture_delay"]
                )
            else:
                auto_capture.reset()
            state["countdown"] = countdown
            if now >= state["photo_notice_until"]:
                state["photo_saved"] = None

            # Save the exact frame that passed detection, before adding a live countdown.
            if countdown == 0 or (web_server is not None and state["save_requested"]):
                state["save_requested"] = False
                snapshot = renderer.render(
                    cam_bgr=matched_frame if countdown == 0 else frame,
                    result=result,
                    mode=MODES[state["mode_idx"]],
                    debug=state["debug"],
                    manual_meme_id=manual_id,
                    calibrated=detector.personal.baseline.calibrated,
                    det_mode=detector.detection_mode,
                    face_expressions=detector.face_expressions_enabled,
                    trained_counts=trained_counts,
                    auto_capture_delay=state["auto_capture_delay"],
                )
                save_snapshot(snapshot)

            # Stream clean HD broadcast frame to Virtual Camera asynchronously (zero capture-thread stalls!)
            if virtual_cam.is_running:
                submit_virtual_camera_frame(
                    virtual_cam, renderer, frame, result, MODES[state["mode_idx"]], manual_id,
                )

            toast = state["toast"] if now < state["toast_until"] else ""
            if web_server is not None:
                # Stream clean HD webcam (with optional zine debug landmarks) at full native 30 FPS!
                cam_out = draw_debug_on_cam(frame, result, show_phone=renderer.pack.uses_phone) if state["debug"] else frame
                web_server.update_cam_frame(cam_out)
                web_server.update_state(
                    build_web_state(
                        cam_w=raw_w,
                        cam_h=raw_h,
                        manual_id=manual_id,
                        mirror_active=mirror_active,
                        toast=toast,
                        result=result,
                        display_fps=display_fps,
                        countdown=countdown,
                        trained_counts=trained_counts,
                        banner_overlay=banner_overlay,
                        strip_state=strip_state,
                    )
                )

            else:
                rendered = renderer.render(
                    cam_bgr=frame,
                    result=result,
                    mode=MODES[state["mode_idx"]],
                    debug=state["debug"],
                    show_guide=state["guide"],
                    manual_meme_id=manual_id,
                    status_toast=toast,
                    calibrated=detector.personal.baseline.calibrated,
                    det_mode=detector.detection_mode,
                    face_expressions=detector.face_expressions_enabled,
                    trained_counts=trained_counts,
                    train_overlay=train_overlay,
                    banner_overlay=banner_overlay,
                    auto_capture_delay=state["auto_capture_delay"],
                    auto_capture=state["auto_capture"] and not state["save_requested"],
                    countdown=countdown if not state["save_requested"] else None,
                    strip_overlay=strip_state,
                    two_people=state["two_people"],
                    camera_fps=display_fps,
                    now=now,
                )

                if state["save_requested"]:
                    state["save_requested"] = False
                    save_snapshot(rendered)

                try:
                    if not window_created:
                        # WINDOW_GUI_NORMAL removes the ugly Qt5 toolbar & pixel statusbar;
                        # WINDOW_FREERATIO removes OpenCV's white letterbox canvas on tiling WMs!
                        flags = cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL | cv2.WINDOW_FREERATIO
                        cv2.namedWindow(window_name, flags)
                        cv2.resizeWindow(window_name, rendered.shape[1], rendered.shape[0])
                        window_created = True
                    # Dynamically fill tiled/maximized window with cosmic dark background (no white margins!)
                    display_frame = rendered
                    try:
                        _, _, win_w, win_h = cv2.getWindowImageRect(window_name)
                        if win_w > 0 and win_h > 0:
                            display_frame = _fit_to_dark_window(rendered, win_w, win_h)
                    except cv2.error:
                        pass
                    cv2.imshow(window_name, display_frame)
                except cv2.error as e:
                    print(
                        f"\n[!] Could not open the OpenCV window ({e}).\n"
                        "    Start Web Studio with this command:\n"
                        "    python3 run.py --web\n",
                        file=sys.stderr,
                    )
                    return 2

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key in (ord("a"), ord("A")):
                    toggle_auto_capture()
                elif key in (ord("y"), ord("Y")):
                    delays = AutoCapture.DELAYS
                    set_auto_capture_delay(delays[(delays.index(state["auto_capture_delay"]) + 1) % len(delays)])
                elif key in (ord("h"), ord("H")):
                    toggle_mirror()
                elif key in (ord("o"), ord("O")):
                    rotate_camera(90)
                elif key in (ord("u"), ord("U")):
                    toggle_flip_v()
                elif key == ord("4"):
                    toggle_photo_strip("toggle")
                elif key == ord("2"):
                    toggle_two_people()
                elif key in (ord("i"), ord("I")):
                    current = state["cv_fps_limit"]
                    index = CV_FPS_PRESETS.index(current) if current in CV_FPS_PRESETS else -1
                    set_cv_fps(CV_FPS_PRESETS[(index + 1) % len(CV_FPS_PRESETS)])
                elif key in (ord("l"), ord("L")):
                    switch_language("en" if get_language() == "vi" else "vi")
                elif key in (ord("k"), ord("K")):
                    switch_pack(_next_pack_id(detector.pack_id))
                elif key in (ord("b"), ord("B")):
                    start_calibration()
                elif key in (ord("t"), ord("T")):
                    state["train_mode"] = not state["train_mode"]
                    state["manual_idx"] = -1
                    if state["train_mode"]:
                        state["mode_idx"] = 0
                        set_toast(tr("Personal training: [ / ] select, SPACE record 2s, X clear, T exit"), 4.5)
                    else:
                        set_toast(tr("Back to live detection!"))
                elif key in (ord("p"), ord("P")):
                    state["engine_idx"] = (state["engine_idx"] + 1) % len(ENGINES)
                    detector.detection_mode = ENGINES[state["engine_idx"]]
                    set_toast(tr("Engine changed to {}", tr(ENGINE_LABELS[detector.detection_mode])))
                elif key == ord(" ") and state["train_mode"] and state["job"] is None:
                    start_recording(train_targets[state["train_idx"]])
                elif key in (ord("x"), ord("X")) and state["train_mode"]:
                    tid = train_targets[state["train_idx"]]
                    with cv_worker.det_lock:
                        detector.personal.clear_class(tid)
                    set_toast(tr("Cleared samples for '{}'", name_map.get(tid, tid)))
                elif key in (ord("n"), ord("N")) and state["train_mode"]:
                    state["train_idx"] = 0
                    set_toast(tr("Neutral selected — press SPACE to record 2s"))
                elif key in (ord("m"), ord("M")):
                    state["mode_idx"] = (state["mode_idx"] + 1) % len(MODES)
                    set_toast(tr("Layout: {}", tr(MODE_LABELS[MODES[state["mode_idx"]]])))
                elif key in (ord("r"), ord("R")):
                    cur = state["cur_res"]
                    idx = (RES_PRESETS.index(cur) + 1) % len(RES_PRESETS) if cur in RES_PRESETS else 3
                    state["pending_res"] = RES_PRESETS[idx]
                    set_toast(tr("Changing resolution to {}×{}...", RES_PRESETS[idx][0], RES_PRESETS[idx][1]))
                elif key in (ord("c"), ord("C")):
                    cams = _refresh_local_cameras()
                    if len(cams) >= 2:
                        ids = [c["id"] for c in cams]
                        nxt = ids[(ids.index(state["source_id"]) + 1) % len(ids)] if state["source_id"] in ids else ids[0]
                        state["pending_source"] = nxt
                        set_toast(tr("Switching to {}...", nxt.replace('local:', 'Camera ')))
                    else:
                        set_toast(tr("Only one local camera found. Use Web Booth to connect a phone."))
                elif key in (ord("v"), ord("V")):
                    toggle_virtual_cam()
                elif key in (ord("d"), ord("D")):
                    state["debug"] = not state["debug"]
                    set_toast(tr("Debug: {}", on_off(state["debug"])))
                elif key in (ord("f"), ord("F")):
                    detector.face_expressions_enabled = not detector.face_expressions_enabled
                    set_toast(tr("Facial expressions: {}", on_off(detector.face_expressions_enabled)))
                elif key in (ord("g"), ord("G")):
                    state["guide"] = not state["guide"]
                elif key in (ord("s"), ord("S")):
                    state["save_requested"] = True
                elif key == ord("]"):
                    if state["train_mode"]:
                        state["train_idx"] = (state["train_idx"] + 1) % len(train_targets)
                    else:
                        state["manual_idx"] = (state["manual_idx"] + 1) % len(meme_ids)
                        set_toast(tr("Preview ({}/{}) — press 0 to resume automatic detection", state['manual_idx'] + 1, len(meme_ids)))
                elif key == ord("["):
                    if state["train_mode"]:
                        state["train_idx"] = (state["train_idx"] - 1) % len(train_targets)
                    else:
                        state["manual_idx"] = (state["manual_idx"] - 1) % len(meme_ids)
                        set_toast(tr("Preview ({}/{}) — press 0 to resume automatic detection", state['manual_idx'] + 1, len(meme_ids)))
                elif key == ord("0"):
                    state["manual_idx"] = -1
                    state["train_mode"] = False
                    set_toast(tr("Automatic detection resumed"))

                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        gpu_setup.closed.set()
        npu_setup.closed.set()
        cv_worker.stop()
        virtual_cam.stop()
        if web_server is not None:
            web_server.stop()
        phone_server.stop()
        android_usb.stop()
        if cap is not None:
            cap.release()
        detector.close()
        if web_server is None:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
