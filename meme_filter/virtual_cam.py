"""Cross-Platform Virtual Camera Output for Meme Booth (Discord / Zoom / Google Meet / OBS).

Backends:
- Linux: Zero-dependency native V4L2 loopback writer (`v4l2loopback`, YUYV 4:2:2 with YU12 fallback)
  using stdlib `fcntl` ioctl (`VIDIOC_S_FMT`), plus one-click multi-distro `v4l2loopback` setup.
- Windows / macOS (and optional Linux fallback): `pyvirtualcam` (OBS Virtual Camera / Unity Capture).

Runs frame composition and device writes on a dedicated 1-slot latest-frame background thread so
the main 30 FPS webcam capture and MJPEG pipeline never blocks.
"""

from __future__ import annotations

import configparser
import ctypes
import os
import platform
import shutil
import struct
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from meme_filter.camera_sources import (
    _MODPROBE_LOOPBACK_CMD,
    _linux_query_v4l2_caps,
    detect_v4l2loopback_install_plan,
    run_privileged_linux_command,
)
from meme_filter.i18n import tr
from meme_filter.zine_draw import fit_contain_rgb

# Linux V4L2 constants verified against <linux/videodev2.h>
_V4L2_BUF_TYPE_VIDEO_OUTPUT = 2
_V4L2_FIELD_NONE = 1
_V4L2_COLORSPACE_SRGB = 8
_V4L2_PIX_FMT_YUYV = 0x56595559  # 'YUYV' (packed 4:2:2 — universal UVC webcam format)
_V4L2_PIX_FMT_YUV420 = 0x32315559  # 'YU12' (planar I420 fallback)
_V4L2_CAP_VIDEO_OUTPUT = 0x00000002
_V4L2_CAP_DEVICE_CAPS = 0x80000000
_VIDIOC_QUERYCAP = 0x80685600

VCAM_MODES: tuple[str, ...] = ("auto", "overlay", "takeover", "split")
VCAM_DEFAULT_LABEL = "Meme Booth Cam"
VCAM_DEFAULT_NR = 11


def _v4l2_format_abi() -> tuple[int, int, int]:
    """Return (sizeof_v4l2_format, pix_offset, VIDIOC_S_FMT) for the active pointer width."""
    ptr_size = ctypes.sizeof(ctypes.c_void_p)
    if ptr_size == 8:
        size = 208
        pix_off = 8
    else:
        size = 204
        pix_off = 4
    # _IOWR('V', 5, struct v4l2_format) = (3 << 30) | (size << 16) | (ord('V') << 8) | 5
    vidioc_s_fmt = (3 << 30) | (size << 16) | (ord("V") << 8) | 5
    return size, pix_off, vidioc_s_fmt


def encode_bgr_to_yuyv(bgr: np.ndarray) -> bytes:
    """Convert BGR24 image (even width) to packed V4L2 YUYV bytes."""
    h, w = bgr.shape[:2]
    if w & 1:
        bgr = bgr[:, : w - 1]
    yuyv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_YUYV)
    return yuyv.tobytes()


def encode_bgr_to_yu12(bgr: np.ndarray) -> bytes:
    """Convert BGR24 image (even width & height) to planar V4L2 YU12 (I420) bytes."""
    h, w = bgr.shape[:2]
    if (w & 1) or (h & 1):
        bgr = bgr[: h - (h & 1), : w - (w & 1)]
    yu12 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
    return yu12.tobytes()


def _linux_query_v4l2_output(dev_path: str) -> tuple[bool, str, str]:
    """Query whether a Linux V4L2 device supports VIDEO_OUTPUT and return (can_output, driver, card)."""
    try:
        import fcntl

        fd = os.open(dev_path, os.O_RDONLY | os.O_NONBLOCK)
        try:
            buf = bytearray(104)
            fcntl.ioctl(fd, _VIDIOC_QUERYCAP, buf, True)
            driver = buf[0:16].split(b"\x00", 1)[0].decode("utf-8", errors="ignore").strip()
            card = buf[16:48].split(b"\x00", 1)[0].decode("utf-8", errors="ignore").strip()
            caps, dev_caps = struct.unpack_from("<II", buf, 84)
            eff_caps = dev_caps if (caps & _V4L2_CAP_DEVICE_CAPS) else caps
            return bool(eff_caps & _V4L2_CAP_VIDEO_OUTPUT), driver, card
        finally:
            os.close(fd)
    except Exception:
        return False, "", ""


def list_linux_loopback_outputs(exclude_indices: set[int] | None = None) -> list[dict[str, Any]]:
    """Discover all writable Linux `v4l2loopback` video devices, preferring 'Meme Booth Cam' (/dev/video11)."""
    if platform.system() != "Linux":
        return []
    excluded = exclude_indices or set()
    sys_v4l = Path("/sys/class/video4linux")
    if not sys_v4l.exists():
        return []

    found: list[dict[str, Any]] = []
    for p in sorted(sys_v4l.iterdir(), key=lambda x: int(x.name[5:]) if x.name.startswith("video") and x.name[5:].isdigit() else 9999):
        if not (p.name.startswith("video") and p.name[5:].isdigit()):
            continue
        idx = int(p.name[5:])
        if idx in excluded:
            continue
        dev_path = f"/dev/{p.name}"
        can_out, driver, card = _linux_query_v4l2_output(dev_path)
        if "loopback" not in driver.lower():
            # Also check capture query in case exclusive_caps hides OUTPUT before open
            _, drv2, card2 = _linux_query_v4l2_caps(dev_path)
            if "loopback" not in drv2.lower():
                continue
            driver = drv2
            card = card or card2
        sys_name = ""
        try:
            sys_name = (p / "name").read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            pass
        label = card or sys_name or p.name
        found.append(
            {
                "index": idx,
                "path": dev_path,
                "name": label,
                "driver": driver,
                "can_output": can_out,
                "preferred": ("meme booth" in label.lower()) or (idx == VCAM_DEFAULT_NR),
            }
        )

    # Sort preferred ("Meme Booth Cam" / video11) first, then avoid "Android USB Cam" unless it's the only free sink
    found.sort(
        key=lambda d: (
            0 if "meme booth" in d["name"].lower() else (1 if d["index"] == VCAM_DEFAULT_NR else (3 if "android usb" in d["name"].lower() else 2)),
            d["index"],
        )
    )
    return found


def has_pyvirtualcam() -> bool:
    try:
        import pyvirtualcam  # noqa: F401

        return True
    except Exception:
        return False


def _has_linux_loopback_module() -> bool:
    if platform.system() != "Linux":
        return False
    modinfo = shutil.which("modinfo") or ("/usr/sbin/modinfo" if Path("/usr/sbin/modinfo").exists() else None)
    if not modinfo:
        return False
    try:
        return subprocess.run([modinfo, "v4l2loopback"], capture_output=True, timeout=3).returncode == 0
    except Exception:
        return False


class LinuxV4L2LoopbackWriter:
    """Direct zero-dependency V4L2 OUTPUT writer for Linux `v4l2loopback` devices."""

    def __init__(self, device_path: str, width: int = 1280, height: int = 720):
        import fcntl

        self.device_path = device_path
        self.width = width - (width & 1)
        self.height = height - (height & 1)
        self.pix_fmt = _V4L2_PIX_FMT_YUYV
        self._fd: int | None = None

        fd = os.open(device_path, os.O_RDWR)
        try:
            fmt_size, pix_off, vidioc_s_fmt = _v4l2_format_abi()
            # Try YUYV first (universal across Discord/Zoom/Meet/Chrome/Firefox/OBS), then YU12 fallback
            last_err: Exception | None = None
            for pix_fmt, bpl, img_sz in (
                (_V4L2_PIX_FMT_YUYV, self.width * 2, self.width * self.height * 2),
                (_V4L2_PIX_FMT_YUV420, self.width, self.width * self.height * 3 // 2),
            ):
                buf = bytearray(fmt_size)
                struct.pack_into("<I", buf, 0, _V4L2_BUF_TYPE_VIDEO_OUTPUT)
                struct.pack_into(
                    "<IIIIIII",
                    buf,
                    pix_off,
                    self.width,
                    self.height,
                    pix_fmt,
                    _V4L2_FIELD_NONE,
                    bpl,
                    img_sz,
                    _V4L2_COLORSPACE_SRGB,
                )
                try:
                    fcntl.ioctl(fd, vidioc_s_fmt, buf, True)
                    act_w, act_h, act_fmt = struct.unpack_from("<III", buf, pix_off)
                    if act_fmt in (_V4L2_PIX_FMT_YUYV, _V4L2_PIX_FMT_YUV420):
                        self.width = act_w or self.width
                        self.height = act_h or self.height
                        self.pix_fmt = act_fmt
                        last_err = None
                        break
                except OSError as e:
                    last_err = e
            if last_err is not None:
                raise last_err
            self._fd = fd
        except Exception:
            os.close(fd)
            raise

    @property
    def format_name(self) -> str:
        return "YUYV" if self.pix_fmt == _V4L2_PIX_FMT_YUYV else "YU12"

    def write_bgr(self, frame_bgr: np.ndarray) -> None:
        if self._fd is None:
            return
        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            frame_bgr = fit_contain_rgb(frame_bgr, self.width, self.height)
        payload = (
            encode_bgr_to_yuyv(frame_bgr)
            if self.pix_fmt == _V4L2_PIX_FMT_YUYV
            else encode_bgr_to_yu12(frame_bgr)
        )
        os.write(self._fd, payload)

    def close(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None


def valid_output_size(width: int, height: int) -> bool:
    return (320 <= width <= 3840 and 240 <= height <= 3840
            and width * height <= 3840 * 2160 and not (width % 2 or height % 2))


def obs_output_size(root: Path | None = None) -> tuple[int, int] | None:
    """Read the selected OBS profile, without opening OBS or guessing a profile."""
    if root is None:
        if platform.system() == "Windows" and os.getenv("APPDATA"):
            root = Path(os.environ["APPDATA"]) / "obs-studio"
        elif platform.system() == "Darwin":
            root = Path.home() / "Library/Application Support/obs-studio"
        else:
            return None

    def read(path):
        ini = configparser.ConfigParser(interpolation=None, strict=False, allow_no_value=True)
        with path.open(encoding="utf-8-sig") as stream:
            ini.read_file(stream)
        return ini

    try:
        for filename in ("user.ini", "global.ini"):
            if (root / filename).is_file():
                profile = read(root / filename).get("Basic", "ProfileDir", fallback="")
                if profile:
                    break
        else:
            return None
        if profile in (".", "..") or any(c in profile for c in "/\\:"):
            return None
        video = read(root / "basic" / "profiles" / profile / "basic.ini")["Video"]
        size = int(video["OutputCX"]), int(video["OutputCY"])
        return size if valid_output_size(*size) else None
    except (OSError, ValueError, TypeError, KeyError, configparser.Error):
        return None


class PyVirtualCamWriter:
    """Cross-platform optional `pyvirtualcam` writer (Windows OBS/Unity Capture, macOS OBS Virtual Camera)."""

    def __init__(self, width: int = 1280, height: int = 720, fps: int = 30, device: str | None = None,
                 *, backend: str | None = None):
        import pyvirtualcam

        self.width = width
        self.height = height
        kwargs: dict[str, Any] = {"width": width, "height": height, "fps": fps, "fmt": pyvirtualcam.PixelFormat.BGR}
        if device:
            kwargs["device"] = device
        if backend:
            kwargs["backend"] = backend
        self._cam = pyvirtualcam.Camera(**kwargs)
        self.device_path = str(getattr(self._cam, "device", device or "Virtual Camera"))

    @property
    def format_name(self) -> str:
        return "BGR"

    def write_bgr(self, frame_bgr: np.ndarray) -> None:
        if self._cam is None:
            return
        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            frame_bgr = fit_contain_rgb(frame_bgr, self.width, self.height)
        self._cam.send(frame_bgr)

    def close(self) -> None:
        if self._cam is not None:
            try:
                self._cam.close()
            except Exception:
                pass
            self._cam = None


class VirtualCameraManager:
    """Manages cross-platform Virtual Camera output with non-blocking async composition & writing."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        mode: str = "auto",
        show_debug: bool = False,
        flip_output: bool = False,
        preferred_device: str = "",
        busy_indices_provider: Callable[[], set[int]] | None = None,
    ):
        self.width = width - (width & 1)
        self.height = height - (height & 1)
        self.fps = fps
        self._default_size = self.width, self.height
        self._output_size: tuple[int, int] | None = None
        self.mode = mode if mode in VCAM_MODES else "auto"
        self.show_debug = show_debug
        self.flip_output = bool(flip_output)
        self.blur_sides = True
        self.preferred_device = preferred_device.strip()
        self._busy_indices_provider = busy_indices_provider

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._writer: LinuxV4L2LoopbackWriter | PyVirtualCamWriter | None = None
        self._backend: str = ""
        self._active_device: str = ""
        self._active_name: str = ""
        self._active_index: int | None = None
        self._last_error: str = ""

        self._pending_job: Callable[[], np.ndarray] | None = None
        self._worker_running = False
        self._worker_thread: threading.Thread | None = None
        self._frame_times: deque[float] = deque(maxlen=25)

        self._install_lock = threading.Lock()
        self._install_state: str = "idle"  # "idle" | "running" | "done" | "error"
        self._install_msg: str = ""
        self._distro_plan: dict[str, Any] = (
            detect_v4l2loopback_install_plan()
            if platform.system() == "Linux"
            else {"name": platform.system(), "supported": False}
        )

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._writer is not None and self._worker_running

    @property
    def active_index(self) -> int | None:
        with self._lock:
            return self._active_index if self._writer is not None else None

    def set_mode(self, mode: str) -> str:
        if mode in VCAM_MODES:
            self.mode = mode
        return self.mode

    def set_show_debug(self, enabled: bool) -> bool:
        self.show_debug = bool(enabled)
        return self.show_debug

    def set_blur_sides(self, enabled: bool) -> bool:
        self.blur_sides = bool(enabled)
        return self.blur_sides

    def set_flip_output(self, enabled: bool) -> bool:
        self.flip_output = bool(enabled)
        return self.flip_output

    def output_fps(self) -> float:
        with self._lock:
            if len(self._frame_times) < 2:
                return 0.0
            dt = self._frame_times[-1] - self._frame_times[0]
            return (len(self._frame_times) - 1) / dt if dt > 1e-3 else 0.0

    def _busy_indices(self) -> set[int]:
        if self._busy_indices_provider is None:
            return set()
        try:
            return set(self._busy_indices_provider())
        except Exception:
            return set()

    def set_output_size(self, size: tuple[int, int] | None) -> bool:
        with self._lock:
            if self._writer is not None or (size and not valid_output_size(*size)):
                return False
            self._output_size = size
            return True

    def _obs_size(self, device: str):
        if self._output_size or (device and device.casefold() != "obs virtual camera"):
            return None
        return obs_output_size()

    def status(self) -> dict[str, Any]:
        sys_name = platform.system()
        is_linux = sys_name == "Linux"
        pyvc = has_pyvirtualcam()
        busy = self._busy_indices()

        with self._lock:
            running = self._writer is not None and self._worker_running
            act_dev = self._active_device if running else ""
            act_name = self._active_name if running else ""
            act_idx = self._active_index if running else None
            backend = self._backend if running else ("v4l2loopback" if is_linux else ("pyvirtualcam" if pyvc else "none"))
            last_err = self._last_error

        if running and act_idx is not None:
            busy.discard(act_idx)

        devices = list_linux_loopback_outputs(exclude_indices=busy) if is_linux else []
        has_mod = bool(devices) or (_has_linux_loopback_module() if is_linux else False)
        needs_install = is_linux and (not has_mod)
        needs_modprobe = is_linux and (not bool(devices)) and (not running)
        ready = (is_linux and (bool(devices) or running)) or ((not is_linux) and pyvc)

        hints: list[str] = []
        if is_linux:
            if needs_install:
                cmd = self._distro_plan.get("display_install_cmd")
                if cmd:
                    hints.append(tr("Install v4l2loopback ({}): {}", self._distro_plan["name"], cmd))
                else:
                    hints.append(tr("Install v4l2loopback-dkms manually for your Linux distribution."))
            if needs_modprobe:
                hints.append(tr("Load virtual camera: sudo {}", _MODPROBE_LOOPBACK_CMD))
            elif devices or running:
                lbl = act_name or (devices[0]["name"] if devices else VCAM_DEFAULT_LABEL)
                hints.append(tr("Select '{}' as your camera in Discord, Zoom, Google Meet or OBS.", lbl))
                hints.append(tr("Meet/Zoom/Discord mirror your own preview by default; other people see readable text."))
        elif sys_name == "Windows":
            if not pyvc:
                hints.append(tr("Install pyvirtualcam and OBS Studio (includes OBS Virtual Camera): pip install pyvirtualcam"))
            else:
                hints.append(tr("Install OBS Studio (includes OBS Virtual Camera) and select 'OBS Virtual Camera' in Discord, Zoom or Meet."))
                hints.append(tr("Meet/Zoom/Discord mirror your own preview by default; other people see readable text."))
        elif sys_name == "Darwin":
            if not pyvc:
                hints.append(tr("Install pyvirtualcam and OBS Studio (macOS Virtual Camera): pip install pyvirtualcam"))
            else:
                hints.append(tr("Install OBS Studio, start OBS Virtual Camera once to register macOS permission, then select 'OBS Virtual Camera' in Discord, Zoom or Meet."))
                hints.append(tr("Meet/Zoom/Discord mirror your own preview by default; other people see readable text."))
        else:
            if not pyvc:
                hints.append(tr("Install pyvirtualcam and OBS Virtual Camera: pip install pyvirtualcam"))
            else:
                hints.append(tr("Start Virtual Camera and select OBS Virtual Camera in Discord, Zoom or Google Meet."))

        width, height = (self.width, self.height) if running else (
            self._output_size or self._obs_size(self.preferred_device) or self._default_size
        )
        with self._install_lock:
            inst_state = self._install_state
            inst_msg = self._install_msg

        return {
            "os": sys_name,
            "is_linux": is_linux,
            "backend": backend,
            "has_pyvirtualcam": pyvc,
            "has_loopback_mod": has_mod,
            "needs_install": needs_install,
            "needs_modprobe": needs_modprobe,
            "ready": ready,
            "running": running,
            "device": act_dev,
            "device_name": act_name or (devices[0]["name"] if devices else VCAM_DEFAULT_LABEL),
            "device_index": act_idx,
            "width": width,
            "height": height,
            "output_auto": self._output_size is None,
            "fps": round(self.output_fps(), 1) if running else 0.0,
            "mode": self.mode,
            "show_debug": self.show_debug,
            "flip_output": self.flip_output,
            "blur_sides": self.blur_sides,
            "available_devices": devices,
            "installing": inst_state == "running",
            "install_state": inst_state,
            "install_message": inst_msg,
            "error": last_err,
            "distro": {
                "name": self._distro_plan.get("name", sys_name),
                "pkg_manager": self._distro_plan.get("pkg_manager", ""),
                "supported": bool(self._distro_plan.get("supported")),
            },
            "hints": hints,
        }

    def setup_linux_loopback(self, auto_start: bool = True) -> tuple[bool, str]:
        """Install `v4l2loopback` (if needed) and load `/dev/video10,11` on Linux via pkexec/terminal."""
        if platform.system() != "Linux":
            return False, tr("Automatic v4l2loopback setup requires Linux.")

        with self._install_lock:
            if self._install_state == "running":
                return True, self._install_msg or tr("Setting up virtual camera...")

        st = self.status()
        steps: list[str] = []
        if st["needs_install"]:
            root_inst = self._distro_plan.get("root_install_cmd")
            if not root_inst:
                return False, tr("Could not detect the package manager for {}. Install v4l2loopback manually.", self._distro_plan.get("name", "Linux"))
            steps.append(root_inst)
        if st["needs_modprobe"] or st["needs_install"]:
            steps.append(_MODPROBE_LOOPBACK_CMD)

        if not steps:
            if auto_start:
                return self.start()
            return True, tr("Virtual camera device is ready!")

        root_cmd = " && ".join(steps)
        action_lbl = (
            tr("Installing v4l2loopback for {} ({})", self._distro_plan["name"], self._distro_plan["pkg_manager"])
            if st["needs_install"]
            else tr("Loading the v4l2loopback virtual camera module")
        )

        with self._install_lock:
            self._install_state = "running"
            self._install_msg = tr("{} — enter your administrator password if prompted...", action_lbl)

        def _worker():
            def _on_term(term_name: str):
                with self._install_lock:
                    self._install_msg = tr("Enter your sudo password in the terminal window ({}).", term_name)

            ok, err_detail = run_privileged_linux_command(
                root_cmd=root_cmd,
                banner_title="Meme Booth: Virtual Camera setup",
                script_prefix="meme_vcam_setup_",
                pending_err_msg=tr("Setup did not complete. Check the terminal window."),
                manual_fallback_msg=tr("No Polkit dialog or terminal available. Run manually: sudo {}", _MODPROBE_LOOPBACK_CMD),
                on_terminal_prompt=_on_term,
            )

            post = self.status()
            if ok or (not post["needs_install"] and not post["needs_modprobe"]):
                final_msg = tr("Virtual camera ready!")
                if auto_start:
                    _, final_msg = self.start()
                with self._install_lock:
                    self._install_state = "done"
                    self._install_msg = final_msg
            else:
                tail = err_detail.splitlines()[-1] if err_detail else tr("Virtual camera setup failed")
                with self._install_lock:
                    self._install_state = "error"
                    self._install_msg = tail[:180]

        threading.Thread(target=_worker, daemon=True).start()
        return True, tr("{}...", action_lbl)

    def start(self, device: str | None = None) -> tuple[bool, str]:
        """Start streaming frames to the Virtual Camera device."""
        if self.is_running:
            return True, tr("Virtual camera is already streaming on {}", self._active_name or self._active_device)

        sys_name = platform.system()
        target_dev = (device or self.preferred_device or "").strip()
        writer: LinuxV4L2LoopbackWriter | PyVirtualCamWriter | None = None
        backend = ""
        dev_path = ""
        dev_name = VCAM_DEFAULT_LABEL
        dev_idx: int | None = None

        if sys_name == "Linux":
            busy = self._busy_indices()
            avail = list_linux_loopback_outputs(exclude_indices=busy)
            chosen: dict[str, Any] | None = None
            if target_dev:
                chosen = next((d for d in avail if d["path"] == target_dev or str(d["index"]) == target_dev), None)
                if chosen is None and Path(target_dev).exists():
                    chosen = {"path": target_dev, "name": target_dev, "index": int(target_dev.replace("/dev/video", "")) if target_dev.startswith("/dev/video") and target_dev[10:].isdigit() else None}
            elif avail:
                chosen = avail[0]

            if chosen is not None:
                try:
                    writer = LinuxV4L2LoopbackWriter(chosen["path"], width=self.width, height=self.height)
                    backend = f"v4l2loopback ({writer.format_name})"
                    dev_path = chosen["path"]
                    dev_name = chosen["name"]
                    dev_idx = chosen.get("index")
                except PermissionError:
                    msg = tr("Permission denied opening {}. Add your user to the 'video' group or check device permissions.", chosen["path"])
                    with self._lock:
                        self._last_error = msg
                    return False, msg
                except OSError as e:
                    msg = tr("Could not open virtual camera {}: {}", chosen["path"], e.strerror or e)
                    with self._lock:
                        self._last_error = msg
                    return False, msg
            elif has_pyvirtualcam():
                try:
                    writer = PyVirtualCamWriter(width=self.width, height=self.height, fps=self.fps, device=target_dev or None)
                    backend = "pyvirtualcam"
                    dev_path = writer.device_path
                    dev_name = writer.device_path
                except Exception as e:
                    msg = tr("Could not open virtual camera: {}", e)
                    with self._lock:
                        self._last_error = msg
                    return False, msg
            else:
                st = self.status()
                if st["needs_install"]:
                    msg = tr("v4l2loopback is not installed. Click Install v4l2loopback or run: {}", self._distro_plan.get("display_install_cmd") or "v4l2loopback-dkms")
                else:
                    msg = tr("v4l2loopback is not loaded. Click Load virtual camera or run: sudo {}", _MODPROBE_LOOPBACK_CMD)
                with self._lock:
                    self._last_error = msg
                return False, msg
        else:
            if not has_pyvirtualcam():
                msg = tr("Virtual camera on {} requires pyvirtualcam and OBS Virtual Camera (pip install pyvirtualcam).", sys_name)
                with self._lock:
                    self._last_error = msg
                return False, msg
            obs_size = self._obs_size(target_dev)
            if obs_size:
                try:
                    writer = PyVirtualCamWriter(*obs_size, fps=self.fps, device=target_dev or None, backend="obs")
                except Exception:
                    # OBS may be unavailable or busy. Keep Unity Capture at its default size.
                    print("[warn] OBS output unavailable. Retrying with default virtual camera settings.")
            try:
                if writer is None:
                    size = self._output_size or self._default_size
                    writer = PyVirtualCamWriter(*size, fps=self.fps, device=target_dev or None)
                backend = "pyvirtualcam"
                dev_path = writer.device_path
                dev_name = writer.device_path
            except Exception as e:
                msg = tr("Could not open virtual camera (make sure OBS Virtual Camera is installed): {}", e)
                with self._lock:
                    self._last_error = msg
                return False, msg

        with self._cond:
            self.width, self.height = writer.width, writer.height
            self._writer = writer
            self._backend = backend
            self._active_device = dev_path
            self._active_name = dev_name
            self._active_index = dev_idx
            self._last_error = ""
            self._frame_times.clear()
            self._pending_job = None
            self._worker_running = True
            self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
            self._worker_thread.start()

        print(f"Virtual camera started: {dev_name} ({dev_path}) [{backend}] {self.width}x{self.height}")
        return True, tr("Virtual camera started: {} ({})", dev_name, dev_path)

    def submit_render(self, render_fn: Callable[[], np.ndarray]) -> None:
        """Queue a 1-slot latest-frame render+write job without ever blocking the capture thread."""
        with self._cond:
            if not self._worker_running or self._writer is None:
                return
            self._pending_job = render_fn
            self._cond.notify()

    def submit_frame(self, frame_bgr: np.ndarray) -> None:
        """Queue an already-composed BGR frame without blocking."""
        self.submit_render(lambda f=frame_bgr: f)

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while self._worker_running and self._pending_job is None:
                    self._cond.wait(timeout=0.25)
                if not self._worker_running:
                    return
                job = self._pending_job
                self._pending_job = None
                writer = self._writer
            if job is None or writer is None:
                continue
            try:
                frame = job()
                if frame is not None:
                    writer.write_bgr(frame)
                    with self._lock:
                        self._frame_times.append(time.monotonic())
            except OSError as e:
                with self._lock:
                    self._last_error = str(e)
            except Exception as e:
                with self._lock:
                    self._last_error = str(e)

    def stop(self) -> None:
        thread: threading.Thread | None = None
        writer: LinuxV4L2LoopbackWriter | PyVirtualCamWriter | None = None
        with self._cond:
            self._worker_running = False
            self._pending_job = None
            thread = self._worker_thread
            self._worker_thread = None
            self._cond.notify_all()
        if thread is not None:
            thread.join(timeout=2.0)
        with self._lock:
            writer = self._writer
            self._writer = None
            self._active_device = ""
            self._active_name = ""
            self._active_index = None
            self._frame_times.clear()
        if writer is not None:
            writer.close()
