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
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from datetime import datetime
from pathlib import Path

# Prevent PyPI OpenCV Qt5 from crashing on Wayland when XWayland DISPLAY is present
if os.environ.get("WAYLAND_DISPLAY") and os.environ.get("DISPLAY") and "QT_QPA_PLATFORM" not in os.environ:
    os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2
import numpy as np

from meme_filter.camera_sources import (
    AndroidUsbCamManager,
    PhoneCameraServer,
    list_local_cameras,
    open_local_camera,
    open_url_camera,
)
from meme_filter.detector import DetectionResult, FrameSignals, MemeDetector, summarize_debug_gestures
from meme_filter.packs import DEFAULT_PACK_ID, PACK_ORDER, list_packs, normalize_pack_id
from meme_filter.personal_model import NEUTRAL_CLASS
from meme_filter.renderer import MemeRenderer, draw_debug_on_cam
from meme_filter.web_server import WebStreamServer

BASE_DIR = Path(__file__).resolve().parent
MODES = ["split", "overlay", "takeover"]
ENGINES = ["hybrid", "personal", "auto"]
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Meme Booth Multi-Pack CV Studio (Classic 21 + Thinking Monkey 17+1)")
    p.add_argument("--pack", default=DEFAULT_PACK_ID, help="Initial meme pack: classic or thinking_monkey (default: classic)")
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
    p.add_argument("--web", action="store_true", help="Run Meme Booth Web UI in browser (default)")
    p.add_argument("--app", action="store_true", help="Open Meme Booth Web UI as a native frameless desktop app window")
    p.add_argument("--desktop", action="store_true", help="Use Desktop OpenCV GUI window instead of Web UI")
    p.add_argument("--no-open", action="store_true", help="Do not auto-open browser when starting Web UI")
    p.add_argument("--host", default="127.0.0.1", help="Web server host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8765, help="Web server port (default: 8765)")
    p.add_argument("--phone-port", type=int, default=8766, help="Companion Phone Camera HTTPS port (default: 8766)")
    return p.parse_args()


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


class AsyncCVWorker:
    """Runs MemeDetector.process_frame() on a dedicated background thread (1-slot latest-frame).

    Keeps webcam capture & MJPEG display locked to full 30 FPS hardware rate (preventing V4L2
    frame-skip quantization down to 15 FPS) while running AI detection continuously at max speed.
    """

    def __init__(self, detector: MemeDetector):
        self.detector = detector
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self.det_lock = threading.Lock()
        self._pending: tuple[np.ndarray, float] | None = None
        self._latest_result: DetectionResult = DetectionResult(
            active_meme_id=None,
            raw_meme_id=None,
            confidence=0.0,
            reason="Đang chờ tạo dáng...",
            signals=FrameSignals(),
        )
        self._result_seq: int = 0
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, frame_bgr: np.ndarray, now: float) -> None:
        with self._cond:
            self._pending = (frame_bgr, now)
            self._cond.notify()

    def latest(self) -> tuple[DetectionResult, int]:
        with self._lock:
            return self._latest_result, self._result_seq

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
                reason="Đang chờ tạo dáng...",
                signals=FrameSignals(),
                pack_id=pid,
            )
            self._result_seq += 1

    def _run(self) -> None:
        while True:
            with self._cond:
                while self._running and self._pending is None:
                    self._cond.wait(timeout=0.25)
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
    args = parse_args()
    init_pack_id = normalize_pack_id(args.pack)

    print(f"Đang khởi tạo Meme Booth Multi-Pack V3 (Bộ khởi đầu: {init_pack_id})...")
    detector = MemeDetector(
        models_dir=BASE_DIR / "models",
        pack_id=init_pack_id,
        base_dir=BASE_DIR,
        detection_mode=args.engine,
        face_expressions_enabled=not args.no_face_memes,
    )
    renderer = MemeRenderer(base_dir=BASE_DIR, pack_id=init_pack_id)
    print(
        f"Đã nạp [{renderer.pack.name}] {len(renderer.images)}/{len(renderer.catalog)} ảnh | "
        f"EmotiEffLib={detector.face_expr_analyzer.has_emotion_model} | "
        f"LibreFaceAU={detector.face_expr_analyzer.has_au_model} | "
        f"Calibrated={detector.personal.baseline.calibrated} | "
        f"Personal trained={len(detector.personal.trained_meme_ids())} meme"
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

    snapshots_dir = BASE_DIR / "snapshots"
    pack_ctx: dict = {}

    def _refresh_pack_ctx():
        m_ids = [m["id"] for m in renderer.catalog]
        pack_ctx["meme_ids"] = m_ids
        pack_ctx["train_targets"] = [NEUTRAL_CLASS] + m_ids
        pack_ctx["name_map"] = {NEUTRAL_CLASS: "NEUTRAL (Bình thường)"} | {m["id"]: m["name"] for m in renderer.catalog}

    _refresh_pack_ctx()

    cur_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or args.width
    cur_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or args.height

    local_cams_cache = list_local_cameras(active_index=init_cam_index)
    for c in local_cams_cache:
        if c["id"] == init_source_id:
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
        "job": None,
        "cur_res": (cur_w, cur_h),
        "pending_res": None,
        "source_id": init_source_id,
        "source_label": init_source_label,
        "local_index": init_cam_index,
        "last_url": args.camera_url,
        "pending_source": None,
        "local_cameras": local_cams_cache,
        "last_active_meme_id": None,
        "last_active_meme_name": "",
        "last_reason": "",
    }

    cv_worker = AsyncCVWorker(detector)
    cam_fps_times: deque[float] = deque(maxlen=25)
    last_phone_ts: float = 0.0

    android_usb = AndroidUsbCamManager()
    phone_server = PhoneCameraServer(
        port=args.phone_port,
        base_dir=BASE_DIR,
        status_provider=lambda: {
            "active_meme_id": state["last_active_meme_id"],
            "active_meme_name": state["last_active_meme_name"],
            "reason": state["last_reason"],
        },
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

    def set_toast(msg: str, duration: float = 3.0):
        state["toast"] = msg
        state["toast_until"] = time.monotonic() + duration

    def start_calibration():
        now = time.monotonic()
        state["job"] = {
            "kind": "calibrate",
            "target_id": NEUTRAL_CLASS,
            "prep_end": now + 0.8,
            "end_at": now + 2.8,
            "samples": [],
        }
        set_toast("Chuẩn bị hiệu chuẩn trạng thái bình thường (2s)...", 3.0)

    def start_recording(target_id: str):
        now = time.monotonic()
        state["job"] = {
            "kind": "record",
            "target_id": target_id,
            "prep_end": now + 0.9,
            "end_at": now + 2.9,
            "samples": [],
        }
        set_toast(f"Chuẩn bị ghi mẫu 2s cho: {pack_ctx['name_map'].get(target_id, target_id)}", 3.2)

    web_server: WebStreamServer | None = None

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
        set_toast(f"Đã chuyển sang {renderer.pack.name}", 3.5)

    if args.calibrate:
        start_calibration()

    use_web = not args.desktop or args.web or args.app
    if use_web:
        def on_web_control(key: str, value: str) -> dict:
            meme_ids = pack_ctx["meme_ids"]
            train_targets = pack_ctx["train_targets"]
            name_map = pack_ctx["name_map"]
            if key == "pack":
                if value == "cycle":
                    nxt = PACK_ORDER[(PACK_ORDER.index(detector.pack_id) + 1) % len(PACK_ORDER)]
                    switch_pack(nxt)
                else:
                    switch_pack(value)
            elif key == "mode" and value in MODES:
                state["mode_idx"] = MODES.index(value)
                set_toast(f"Đã đổi bố cục: {value}")
            elif key == "engine" and value in ENGINES:
                state["engine_idx"] = ENGINES.index(value)
                detector.detection_mode = value
                set_toast(f"Đã chuyển Engine: {value.upper()}")
            elif key == "cycle_engine":
                state["engine_idx"] = (state["engine_idx"] + 1) % len(ENGINES)
                detector.detection_mode = ENGINES[state["engine_idx"]]
                set_toast(f"Engine: {detector.detection_mode.upper()}")
            elif key == "calibrate":
                start_calibration()
            elif key == "record" and value in train_targets:
                state["train_idx"] = train_targets.index(value)
                state["manual_idx"] = -1
                start_recording(value)
            elif key == "clear_train" and value in train_targets:
                with cv_worker.det_lock:
                    detector.personal.clear_class(value)
                set_toast(f"Đã xóa mẫu đã học của {name_map.get(value, value)}")
            elif key == "preview":
                if not value:
                    state["manual_idx"] = -1
                    set_toast("Đã tắt xem trước — quay lại CV tự động")
                elif value in meme_ids:
                    idx = meme_ids.index(value)
                    if state["manual_idx"] == idx:
                        state["manual_idx"] = -1
                        set_toast("Đã tắt xem trước — quay lại CV tự động")
                    else:
                        state["manual_idx"] = idx
                        set_toast(f"Đang xem trước: {name_map.get(value, value)} (bấm lại hoặc ESC để tắt)")
            elif key == "toggle":
                if value == "debug":
                    state["debug"] = not state["debug"]
                    set_toast(f"Khung xương & Telemetry: {'BẬT' if state['debug'] else 'TẮT'}")
                elif value == "face_expr":
                    detector.face_expressions_enabled = not detector.face_expressions_enabled
                    set_toast(
                        f"Nhận diện biểu cảm mặt (EmotiEffLib + LibreFace AU): "
                        f"{'BẬT' if detector.face_expressions_enabled else 'TẮT'}"
                    )
                elif value == "guide":
                    state["guide"] = not state["guide"]
            elif key == "snapshot":
                state["save_requested"] = True
                set_toast("Đang lưu ảnh chụp vào snapshots/...")
            elif key == "resolution":
                if value == "cycle":
                    cur = state["cur_res"]
                    idx = (RES_PRESETS.index(cur) + 1) % len(RES_PRESETS) if cur in RES_PRESETS else 3
                    state["pending_res"] = RES_PRESETS[idx]
                    set_toast(f"Đang đổi độ phân giải camera sang {RES_PRESETS[idx][0]}×{RES_PRESETS[idx][1]}...")
                else:
                    parsed = parse_resolution_str(value)
                    if parsed is None:
                        set_toast("Độ phân giải không hợp lệ (nhập Rộng×Cao từ 160×120 đến 3840×2160)")
                    else:
                        state["pending_res"] = parsed
                        set_toast(f"Đang đổi độ phân giải camera sang {parsed[0]}×{parsed[1]}...")
            elif key == "refresh_cameras":
                state["local_cameras"] = list_local_cameras(active_index=state["local_index"])
                set_toast(f"Tìm thấy {len(state['local_cameras'])} camera cục bộ")
            elif key == "phone_server":
                if value == "start":
                    try:
                        info = phone_server.start()
                        set_toast(f"Đã bật cổng Camera ĐT: {info['url']}", 3.5)
                    except Exception as e:
                        set_toast(f"Không bật được cổng Camera ĐT: {e}", 4.0)
                elif value == "stop":
                    phone_server.stop()
                    if state["source_id"] == "phone_web":
                        state["pending_source"] = f"local:{args.camera}"
                    set_toast("Đã tắt cổng Camera ĐT")
            elif key == "camera_source":
                if value == "phone_web":
                    try:
                        phone_server.start()
                        state["pending_source"] = "phone_web"
                        set_toast("Đang chuyển sang Camera Điện Thoại (/phone)...", 3.5)
                    except Exception as e:
                        set_toast(f"Lỗi bật Phone Server: {e}", 4.0)
                elif value.startswith("local:"):
                    state["pending_source"] = value
                    set_toast(f"Đang chuyển sang {value.replace('local:', 'Camera ')}...")
                elif value.startswith("url:"):
                    url_v = value[4:].strip()
                    if not url_v.startswith(("http://", "https://", "rtsp://")):
                        set_toast("URL không hợp lệ (cần http://, https:// hoặc rtsp://)", 3.5)
                    else:
                        state["last_url"] = url_v
                        state["pending_source"] = f"url:{url_v}"
                        set_toast(f"Đang kết nối IP Camera: {url_v}...", 3.5)
                elif value.startswith("android_usb_install"):
                    facing = value.split(":", 1)[1] if ":" in value else None
                    rw, rh = state["cur_res"]
                    def _on_usb_ready(sink_idx: int):
                        state["local_cameras"] = list_local_cameras(active_index=state["local_index"])
                        state["pending_source"] = f"local:{sink_idx}"
                    _, msg_i = android_usb.install_dependencies(
                        auto_start_facing=facing or None,
                        size=f"{rw}x{rh}",
                        on_started=_on_usb_ready,
                    )
                    set_toast(msg_i, 5.0)
                elif value.startswith("android_usb:"):
                    facing = value.split(":", 1)[1] or "front"
                    rw, rh = state["cur_res"]
                    st_u = android_usb.status()
                    if st_u.get("supported_os") and (st_u.get("needs_install") or st_u.get("needs_modprobe")):
                        def _on_usb_ready_auto(sink_idx: int):
                            state["local_cameras"] = list_local_cameras(active_index=state["local_index"])
                            state["pending_source"] = f"local:{sink_idx}"
                        _, msg_i = android_usb.install_dependencies(
                            auto_start_facing=facing,
                            size=f"{rw}x{rh}",
                            on_started=_on_usb_ready_auto,
                        )
                        set_toast(msg_i, 5.0)
                    else:
                        ok_u, msg_u, sink_idx = android_usb.start(facing=facing, size=f"{rw}x{rh}")
                        set_toast(msg_u, 4.5)
                        if ok_u and sink_idx is not None:
                            state["local_cameras"] = list_local_cameras(active_index=state["local_index"])
                            state["pending_source"] = f"local:{sink_idx}"
                elif value == "android_usb_stop":
                    android_usb.stop()
                    state["local_cameras"] = list_local_cameras(active_index=state["local_index"])
                    state["pending_source"] = f"local:{args.camera}"
                    set_toast("Đã dừng Android USB Cam, quay về webcam mặc định")
            return {
                "pack_id": detector.pack_id,
                "pack": renderer.pack.summary_dict(),
                "catalog": renderer.catalog,
                "mode": MODES[state["mode_idx"]],
                "engine": detector.detection_mode,
                "calibrated": detector.personal.baseline.calibrated,
                "trained_count": len(detector.personal.trained_meme_ids()),
                "debug": state["debug"],
                "face_expressions": detector.face_expressions_enabled,
                "camera_source": state["source_id"],
                "camera_label": state["source_label"],
                "cam_w": state["cur_res"][0],
                "cam_h": state["cur_res"][1],
                "toast": state["toast"],
                "cameras": get_cameras_info(),
            }

        web_server = WebStreamServer(
            args.host,
            args.port,
            on_web_control,
            base_dir=BASE_DIR,
            catalog=renderer.catalog,
            cameras_provider=get_cameras_info,
            packs_provider=lambda: list_packs(BASE_DIR),
        )
        web_server.start()
        url = f"http://{args.host}:{args.port}"
        if args.app:
            print(f"\nĐang mở cửa sổ App Native (Meme Booth): {url}")
            threading.Timer(0.35, _launch_native_app_window, args=(url,)).start()
        else:
            print(f"\nMeme Booth Web Studio đang chạy tại: {url}")
            if not args.no_open:
                print("Đang tự động mở trình duyệt... (nhấn Ctrl+C để dừng)\n")
                threading.Timer(0.35, webbrowser.open, args=(url,)).start()
            else:
                print("Mở link trên trong trình duyệt. Nhấn Ctrl+C để dừng.\n")
    else:
        print("\nĐang mở cửa sổ Meme Booth (Desktop Zine Photo Booth UI)...")
        print(
            "Phím tắt:\n"
            "  [K] Đổi bộ meme (Classic 21 ↔ Thinking Monkey 17) |  [G] Xem bảng ảnh meme\n"
            "  [M] Đổi bố cục (Chia đôi / Góc / Toàn màn)       |  [F] Bật/tắt biểu cảm mặt\n"
            "  [R] Đổi độ phân giải camera  |  [B] Hiệu chuẩn 2s |  [C] Đổi camera\n"
            "  [T] Tự dạy pose 2s ([ / ], SPACE, X)  |  [P] Engine  |  [D] Debug  |  [S] Chụp  |  [Q] Thoát\n"
        )

    window_name = "Meme Booth"
    window_created = False

    try:
        while True:
            # 1. Hot-switch camera source safely on capture thread
            pending_src = state["pending_source"]
            if pending_src is not None:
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
                    state["source_id"] = "phone_web"
                    state["source_label"] = "ĐT · QR Web"
                    state["local_index"] = None
                    cv_worker.reset()
                    cam_fps_times.clear()
                    set_toast("Đã chuyển sang Camera Điện Thoại — quét QR & bấm Bật camera trên ĐT", 4.0)
                elif pending_src.startswith("local:"):
                    new_idx = int(pending_src.split(":", 1)[1])
                    rw, rh = state["cur_res"]
                    try:
                        cap = open_local_camera(new_idx, rw, rh)
                        state["source_id"] = pending_src
                        state["local_index"] = new_idx
                        cam_entry = next((c for c in state["local_cameras"] if c["id"] == pending_src), None)
                        short_nm = f"Cam {new_idx}" if cam_entry is None else (
                            "Android USB" if (android_usb.is_running() and android_usb.status().get("active_index") == new_idx)
                            else f"Cam {new_idx}"
                        )
                        state["source_label"] = short_nm
                        cv_worker.reset()
                        cam_fps_times.clear()
                        set_toast(f"Đã chuyển sang {cam_entry['name'] if cam_entry else short_nm}", 3.0)
                    except RuntimeError as e:
                        set_toast(f"{e} — giữ lại nguồn cũ", 4.0)
                        if prev_idx is not None:
                            cap = open_local_camera(prev_idx, rw, rh)
                        state["source_id"] = prev_src
                        state["source_label"] = prev_label
                        state["local_index"] = prev_idx
                elif pending_src.startswith("url:"):
                    url_v = pending_src[4:]
                    try:
                        cap = open_url_camera(url_v)
                        state["source_id"] = pending_src
                        state["source_label"] = "IP Camera"
                        state["local_index"] = None
                        cv_worker.reset()
                        cam_fps_times.clear()
                        set_toast(f"Đã kết nối IP Camera: {url_v}", 3.5)
                    except RuntimeError as e:
                        set_toast(f"{e} — quay lại nguồn cũ", 4.5)
                        rw, rh = state["cur_res"]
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
                    set_toast("Đổi độ phân giải trên điện thoại / app IP Cam khi dùng nguồn mạng", 3.5)
                else:
                    prev_w, prev_h = state["cur_res"]
                    cap, actual_w, actual_h, ok_sw = switch_camera_resolution(
                        cap, state["local_index"], req_w, req_h, prev_w, prev_h
                    )
                    state["cur_res"] = (actual_w, actual_h)
                    cv_worker.reset()
                    cam_fps_times.clear()
                    if not ok_sw:
                        set_toast(f"Không mở được {req_w}×{req_h}, giữ lại {actual_w}×{actual_h}", 3.5)
                    elif actual_w == req_w and actual_h == req_h:
                        set_toast(f"Đã đổi camera sang {actual_w}×{actual_h}", 3.0)
                    else:
                        set_toast(f"Camera dùng mức gần nhất: {actual_w}×{actual_h} (yêu cầu {req_w}×{req_h})", 4.0)

            # 3. Acquire next frame from active source (Phone Web Server OR Local/URL VideoCapture)
            if state["source_id"] == "phone_web":
                frame = phone_server.get_latest_frame()
                if frame is None:
                    placeholder = _make_waiting_frame(
                        "Dang cho Camera Dien Thoai (/phone)...",
                        f"Quet ma QR hoac mo: {phone_server.url}",
                    )
                    if web_server is not None:
                        meme_ids = pack_ctx["meme_ids"]
                        web_server.update_cam_frame(placeholder, quality=80)
                        web_server.update_state(
                            {
                                "pack_id": detector.pack_id,
                                "pack_name": renderer.pack.name,
                                "pack_short_name": renderer.pack.short_name,
                                "brand_name": renderer.pack.brand_name,
                                "uses_phone": renderer.pack.uses_phone,
                                "idle": renderer.pack.idle,
                                "active_meme_id": None,
                                "raw_meme_id": None,
                                "manual_meme_id": meme_ids[state["manual_idx"]] if 0 <= state["manual_idx"] < len(meme_ids) else None,
                                "confidence": 0.0,
                                "reason": f"Đang chờ điện thoại kết nối tới {phone_server.url}...",
                                "source": "auto",
                                "hold_progress": 0.0,
                                "fps": 0.0,
                                "cam_w": placeholder.shape[1],
                                "cam_h": placeholder.shape[0],
                                "res_presets": [f"{w}x{h}" for w, h in RES_PRESETS],
                                "camera_source": state["source_id"],
                                "camera_label": state["source_label"],
                                "phone_connected": False,
                                "phone_fps": 0.0,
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
                                "calibrated": detector.personal.baseline.calibrated,
                                "trained_counts": {k: len(v) for k, v in detector.personal.samples.items()},
                                "job": None,
                                "toast": state["toast"] if time.monotonic() < state["toast_until"] else "",
                            }
                        )
                    time.sleep(0.08)
                    continue
                cur_phone_ts = phone_server._last_frame_ts
                if cur_phone_ts == last_phone_ts:
                    time.sleep(0.012)
                    continue
                last_phone_ts = cur_phone_ts
            else:
                if cap is None:
                    time.sleep(0.05)
                    continue
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.02)
                    continue

            state["cur_res"] = (frame.shape[1], frame.shape[0])

            if not args.no_mirror:
                frame = cv2.flip(frame, 1)

            now = time.monotonic()
            cam_fps_times.append(now)
            cam_fps = 0.0
            if len(cam_fps_times) >= 2:
                dt_c = cam_fps_times[-1] - cam_fps_times[0]
                if dt_c > 1e-3:
                    cam_fps = (len(cam_fps_times) - 1) / dt_c

            # Non-blocking submit to background CV worker so capture + MJPEG stays locked at full 30 FPS!
            cv_worker.submit(frame, now)
            result, res_seq = cv_worker.latest()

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
                        "title": f"CHUẨN BỊ ({rem:.1f}s) — {target_label}",
                        "subtitle": (
                            "Ngồi tự nhiên, không giơ tay..."
                            if job["kind"] == "calibrate"
                            else "Hãy vào đúng tư thế meme bạn muốn dạy!"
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
                        "title": f"ĐANG GHI MẪU ({len(job['samples'])} khung hình) — {target_label}",
                        "subtitle": (
                            "Ngồi bình thường, nói chuyện hoặc nhìn màn hình..."
                            if job["kind"] == "calibrate"
                            else "Giữ nguyên dáng (hơi xoay nhẹ góc tay để học mượt hơn)!"
                        ),
                        "progress": (now - job["prep_end"]) / total_d,
                    }
                else:
                    samples = job["samples"]
                    if job["kind"] == "calibrate":
                        with cv_worker.det_lock:
                            detector.personal.set_baseline_from_frames(samples)
                        set_toast(f"Đã lưu mẫu NEUTRAL ({len(samples)} khung hình)!", 4.0)
                    else:
                        with cv_worker.det_lock:
                            cnt = detector.personal.add_recorded_batch(target_id, samples, replace=False)
                        set_toast(f"Đã học xong '{target_label}' (tổng {cnt} mẫu)!", 4.0)
                    state["job"] = None

            toast = state["toast"] if now < state["toast_until"] else ""
            manual_id = meme_ids[state["manual_idx"]] if 0 <= state["manual_idx"] < len(meme_ids) else None
            train_overlay = {"target_id": train_targets[state["train_idx"]]} if state["train_mode"] else None
            trained_counts = {k: len(v) for k, v in detector.personal.samples.items()}
            shown_now = manual_id or result.active_meme_id
            state["last_active_meme_id"] = shown_now
            state["last_active_meme_name"] = name_map.get(shown_now, "") if shown_now else ""
            state["last_reason"] = result.reason
            display_fps = phone_server.phone_fps() if state["source_id"] == "phone_web" else cam_fps

            if web_server is not None:
                # Stream clean HD webcam (with optional zine debug landmarks) at full native 30 FPS!
                cam_out = draw_debug_on_cam(frame, result, show_phone=renderer.pack.uses_phone) if state["debug"] else frame
                web_server.update_cam_frame(cam_out)

                sig = result.signals
                gest_str, gest_active = summarize_debug_gestures(result, pack_id=detector.pack_id)
                fx = sig.face_expr
                emo_str = f"{fx.top_emotion} {fx.top_emotion_score:.0%}" if (fx is not None and fx.has_emotion) else "—"
                au_tags = fx.active_au_tags()[:5] if (fx is not None and fx.has_au) else []
                au_str = ", ".join(au_tags) if au_tags else "—"
                web_server.update_state(
                    {
                        "pack_id": detector.pack_id,
                        "pack_name": renderer.pack.name,
                        "pack_short_name": renderer.pack.short_name,
                        "brand_name": renderer.pack.brand_name,
                        "uses_phone": renderer.pack.uses_phone,
                        "idle": renderer.pack.idle,
                        "active_meme_id": result.active_meme_id,
                        "raw_meme_id": result.raw_meme_id,
                        "manual_meme_id": manual_id,
                        "confidence": round(result.confidence, 3),
                        "reason": result.reason,
                        "source": result.source,
                        "hold_progress": round(result.hold_progress, 3),
                        "fps": round(display_fps, 1),
                        "cv_fps": round(result.fps, 1),
                        "cam_w": frame.shape[1],
                        "cam_h": frame.shape[0],
                        "res_presets": [f"{w}x{h}" for w, h in RES_PRESETS],
                        "camera_source": state["source_id"],
                        "camera_label": state["source_label"],
                        "phone_connected": phone_server.is_connected(),
                        "phone_fps": round(phone_server.phone_fps(), 1),
                        "hands": len(sig.hands),
                        "ml_gestures": gest_str,
                        "gesture_active": gest_active,
                        "cups": len(sig.cups),
                        "cup_held": sig.cup_is_held,
                        "phones": len(sig.phones),
                        "phone_held": sig.phone_is_held,
                        "face_expressions": detector.face_expressions_enabled,
                        "top_emotion": emo_str,
                        "active_aus": au_str,
                        "is_talking": sig.is_talking,
                        "mode": MODES[state["mode_idx"]],
                        "engine": detector.detection_mode,
                        "debug": state["debug"],
                        "calibrated": detector.personal.baseline.calibrated,
                        "trained_counts": trained_counts,
                        "job": banner_overlay,
                        "toast": toast,
                    }
                )

                if state["save_requested"]:
                    snap_img = renderer.render(
                        cam_bgr=frame,
                        result=result,
                        mode=MODES[state["mode_idx"]],
                        debug=state["debug"],
                        manual_meme_id=manual_id,
                        calibrated=detector.personal.baseline.calibrated,
                        det_mode=detector.detection_mode,
                        face_expressions=detector.face_expressions_enabled,
                        trained_counts=trained_counts,
                    )
                    snapshots_dir.mkdir(parents=True, exist_ok=True)
                    fname = snapshots_dir / f"meme_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(str(fname), snap_img, [cv2.IMWRITE_JPEG_QUALITY, 94])
                    set_toast(f"Đã lưu ảnh: snapshots/{fname.name}")
                    state["save_requested"] = False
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
                )

                if state["save_requested"]:
                    snapshots_dir.mkdir(parents=True, exist_ok=True)
                    fname = snapshots_dir / f"meme_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(str(fname), rendered, [cv2.IMWRITE_JPEG_QUALITY, 94])
                    set_toast(f"Đã lưu ảnh: snapshots/{fname.name}")
                    state["save_requested"] = False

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
                        f"\n[!] Không mở được cửa sổ OpenCV GUI ({e}).\n"
                        "    Hãy chạy giao diện Web Studio đẹp nhất:\n"
                        "    python3 run.py --web\n",
                        file=sys.stderr,
                    )
                    return 2

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key in (ord("k"), ord("K")):
                    nxt_p = PACK_ORDER[(PACK_ORDER.index(detector.pack_id) + 1) % len(PACK_ORDER)]
                    switch_pack(nxt_p)
                elif key in (ord("b"), ord("B")):
                    start_calibration()
                elif key in (ord("t"), ord("T")):
                    state["train_mode"] = not state["train_mode"]
                    state["manual_idx"] = -1
                    if state["train_mode"]:
                        state["mode_idx"] = 0
                        set_toast("BẬT dạy Pose Cá Nhân: [ / ] chọn, SPACE ghi 2s, X xóa, T thoát", 4.5)
                    else:
                        set_toast("Đã quay lại chế độ chạy CV Filter!")
                elif key in (ord("p"), ord("P")):
                    state["engine_idx"] = (state["engine_idx"] + 1) % len(ENGINES)
                    detector.detection_mode = ENGINES[state["engine_idx"]]
                    set_toast(f"Engine: {detector.detection_mode.upper()}")
                elif key == ord(" ") and state["train_mode"] and state["job"] is None:
                    start_recording(train_targets[state["train_idx"]])
                elif key in (ord("x"), ord("X")) and state["train_mode"]:
                    tid = train_targets[state["train_idx"]]
                    with cv_worker.det_lock:
                        detector.personal.clear_class(tid)
                    set_toast(f"Đã xóa mẫu của '{name_map.get(tid, tid)}'")
                elif key in (ord("n"), ord("N")) and state["train_mode"]:
                    state["train_idx"] = 0
                    set_toast("Đã chọn NEUTRAL — bấm SPACE ghi 2s")
                elif key in (ord("m"), ord("M")):
                    state["mode_idx"] = (state["mode_idx"] + 1) % len(MODES)
                    set_toast(f"Bố cục: {MODES[state['mode_idx']]}")
                elif key in (ord("r"), ord("R")):
                    cur = state["cur_res"]
                    idx = (RES_PRESETS.index(cur) + 1) % len(RES_PRESETS) if cur in RES_PRESETS else 3
                    state["pending_res"] = RES_PRESETS[idx]
                    set_toast(f"Đang đổi độ phân giải sang {RES_PRESETS[idx][0]}×{RES_PRESETS[idx][1]}...")
                elif key in (ord("c"), ord("C")):
                    cams = list_local_cameras(active_index=state["local_index"])
                    state["local_cameras"] = cams
                    if len(cams) >= 2:
                        ids = [c["id"] for c in cams]
                        nxt = ids[(ids.index(state["source_id"]) + 1) % len(ids)] if state["source_id"] in ids else ids[0]
                        state["pending_source"] = nxt
                        set_toast(f"Đang chuyển sang {nxt.replace('local:', 'Camera ')}...")
                    else:
                        set_toast("Chỉ tìm thấy 1 camera cục bộ (dùng Web để nối Camera ĐT)")
                elif key in (ord("d"), ord("D")):
                    state["debug"] = not state["debug"]
                    set_toast(f"Debug: {'BẬT' if state['debug'] else 'TẮT'}")
                elif key in (ord("f"), ord("F")):
                    detector.face_expressions_enabled = not detector.face_expressions_enabled
                    set_toast(f"Biểu cảm mặt (6 meme): {'BẬT' if detector.face_expressions_enabled else 'TẮT'}")
                elif key in (ord("g"), ord("G")):
                    state["guide"] = not state["guide"]
                elif key in (ord("s"), ord("S")):
                    state["save_requested"] = True
                elif key == ord("]"):
                    if state["train_mode"]:
                        state["train_idx"] = (state["train_idx"] + 1) % len(train_targets)
                    else:
                        state["manual_idx"] = (state["manual_idx"] + 1) % len(meme_ids)
                        set_toast(f"Xem trước ({state['manual_idx'] + 1}/{len(meme_ids)}) — bấm 0 về Auto CV")
                elif key == ord("["):
                    if state["train_mode"]:
                        state["train_idx"] = (state["train_idx"] - 1) % len(train_targets)
                    else:
                        state["manual_idx"] = (state["manual_idx"] - 1) % len(meme_ids)
                        set_toast(f"Xem trước ({state['manual_idx'] + 1}/{len(meme_ids)}) — bấm 0 về Auto CV")
                elif key == ord("0"):
                    state["manual_idx"] = -1
                    state["train_mode"] = False
                    set_toast("Đã quay lại chế độ nhận diện CV tự động")

                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cv_worker.stop()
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
