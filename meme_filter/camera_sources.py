"""Unified Camera Source Manager for Meme Booth:
- Local Webcams (cross-platform; uses zero-disruption Linux V4L2 VIDIOC_QUERYCAP to filter metadata nodes)
- Mode A: Network IP / MJPEG / RTSP Phone Camera URLs (IP Webcam, DroidCam, OBS, etc.)
- Mode B: Direct Phone Browser Camera (`/phone` + QR Code + local self-signed HTTPS via openssl)
- Mode C: Android 12+ -> Linux USB Virtual Webcam via `scrcpy --video-source=camera --v4l2-sink`
"""

from __future__ import annotations

import json
import os
import platform
import secrets
import shlex
import shutil
import socket
import ssl
import struct
import subprocess
import tempfile
import threading
import time
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from meme_filter.i18n import browser_script, tr
from meme_filter.qr_svg import qr_svg

# Linux V4L2 ioctl constants
_VIDIOC_QUERYCAP = 0x80685600
_VIDIOC_S_CTRL = 0xC008561C
_V4L2_CID_EXPOSURE_AUTO_PRIORITY = 0x009A0903
_V4L2_CAP_VIDEO_CAPTURE = 0x00000001
_V4L2_CAP_DEVICE_CAPS = 0x80000000


def get_lan_ip() -> str:
    """Detect the host's primary LAN IPv4 address for phone QR connection."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(0.5)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    return "127.0.0.1"


def _linux_query_v4l2_caps(dev_path: str) -> tuple[bool, str, str]:
    """Query V4L2 capture capability without interrupting an active stream.
    Returns (is_video_capture, driver_name, card_name).
    """
    try:
        import fcntl

        fd = os.open(dev_path, os.O_RDONLY | os.O_NONBLOCK)
        try:
            buf = bytearray(104)  # struct v4l2_capability is 104 bytes
            fcntl.ioctl(fd, _VIDIOC_QUERYCAP, buf, True)
            driver = buf[0:16].split(b"\x00", 1)[0].decode("utf-8", errors="ignore").strip()
            card = buf[16:48].split(b"\x00", 1)[0].decode("utf-8", errors="ignore").strip()
            caps, dev_caps = struct.unpack_from("<II", buf, 84)
            eff_caps = dev_caps if (caps & _V4L2_CAP_DEVICE_CAPS) else caps
            return bool(eff_caps & _V4L2_CAP_VIDEO_CAPTURE), driver, card
        finally:
            os.close(fd)
    except Exception:
        return False, "", ""


def list_local_cameras(
    active_index: int | None = None,
    max_probe: int = 6,
    exclude_indices: set[int] | None = None,
    include_meme_booth_virtual: bool = False,
) -> list[dict[str, Any]]:
    """List usable local video capture devices without disturbing the active webcam."""
    system = platform.system()
    excluded = exclude_indices or set()
    devices: list[dict[str, Any]] = []

    if system == "Linux":
        sys_v4l = Path("/sys/class/video4linux")
        if sys_v4l.exists():
            entries = sorted(
                (p for p in sys_v4l.iterdir() if p.name.startswith("video") and p.name[5:].isdigit()),
                key=lambda p: int(p.name[5:]),
            )
            for p in entries:
                idx = int(p.name[5:])
                if idx in excluded:
                    continue
                dev_path = f"/dev/{p.name}"
                is_cap, driver, card = _linux_query_v4l2_caps(dev_path)
                if not is_cap:
                    continue
                sys_name = ""
                try:
                    sys_name = (p / "name").read_text(encoding="utf-8", errors="ignore").strip()
                except OSError:
                    pass
                label = card or sys_name or f"Camera {idx}"
                is_virtual = driver.lower() in ("v4l2 loopback", "v4l2loopback") or "loopback" in driver.lower()
                if is_virtual and (not include_meme_booth_virtual) and "meme booth" in label.lower():
                    continue
                devices.append(
                    {
                        "id": f"local:{idx}",
                        "index": idx,
                        "path": dev_path,
                        "name": label,
                        "driver": driver,
                        "virtual": is_virtual,
                    }
                )
        if not devices and active_index is not None:
            devices.append(
                {
                    "id": f"local:{active_index}",
                    "index": active_index,
                    "path": f"/dev/video{active_index}",
                    "name": f"Camera {active_index}",
                    "driver": "",
                    "virtual": False,
                }
            )
        return devices

    # Windows / macOS: keep active_index without reopening it, probe remaining indices lightly
    backend = cv2.CAP_DSHOW if system == "Windows" else (cv2.CAP_AVFOUNDATION if system == "Darwin" else cv2.CAP_ANY)
    for idx in range(max_probe):
        if active_index is not None and idx == active_index:
            devices.append(
                {
                    "id": f"local:{idx}",
                    "index": idx,
                    "path": str(idx),
                    "name": f"Camera {idx}",
                    "driver": system,
                    "virtual": False,
                }
            )
            continue
        cap = cv2.VideoCapture(idx, backend)
        if cap.isOpened():
            devices.append(
                {
                    "id": f"local:{idx}",
                    "index": idx,
                    "path": str(idx),
                    "name": f"Camera {idx}",
                    "driver": system,
                    "virtual": False,
                }
            )
            cap.release()
    return devices


def _linux_unlock_30fps(cam_index: int) -> None:
    """Disable V4L2 `exposure_dynamic_framerate` (Auto-Exposure Priority) so laptop UVC webcams
    don't throttle from 30 FPS down to 15 FPS in indoor room lighting.
    """
    dev_path = f"/dev/video{cam_index}"
    try:
        import fcntl

        fd = os.open(dev_path, os.O_RDWR | os.O_NONBLOCK)
        try:
            ctrl = bytearray(struct.pack("<Ii", _V4L2_CID_EXPOSURE_AUTO_PRIORITY, 0))
            fcntl.ioctl(fd, _VIDIOC_S_CTRL, ctrl, True)
            return
        finally:
            os.close(fd)
    except Exception:
        pass
    v4l2_ctl = shutil.which("v4l2-ctl")
    if v4l2_ctl:
        try:
            subprocess.run(
                [v4l2_ctl, "-d", dev_path, "-c", "exposure_dynamic_framerate=0"],
                capture_output=True,
                timeout=2,
            )
        except Exception:
            pass


def open_local_camera(cam_index: int, width: int, height: int) -> cv2.VideoCapture:
    """Open a local webcam index with MJPG + target WxH @ 30 FPS (unlocking 30 FPS on Linux UVC)."""
    system = platform.system()
    preferred_backend = None
    if system == "Linux":
        preferred_backend = cv2.CAP_V4L2
    elif system == "Windows":
        preferred_backend = cv2.CAP_DSHOW
    elif system == "Darwin":
        preferred_backend = cv2.CAP_AVFOUNDATION

    cap = cv2.VideoCapture(cam_index, preferred_backend) if preferred_backend is not None else cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError(
            tr("Could not open camera #{}. Check permissions or select a different camera.", cam_index)
        )
    if system in ("Linux", "Windows"):
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    # V4L2 requires >=2 mmap buffers (double-buffering) so USB DMA fills buffer B while OpenCV
    # decodes buffer A; BUFFERSIZE=1 starves uvcvideo and halves 30 FPS straight down to 15 FPS!
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 2 if system == "Linux" else 1)
    if system == "Linux":
        _linux_unlock_30fps(cam_index)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Webcam #{cam_index} ready: {actual_w}x{actual_h} @ {actual_fps:.0f} FPS (requested {width}x{height})")
    return cap


def open_url_camera(url: str) -> cv2.VideoCapture:
    """Mode A: Open an HTTP MJPEG / RTSP network stream (IP Webcam, DroidCam, OBS, etc.)."""
    clean_url = url.strip()
    if not clean_url.startswith(("http://", "https://", "rtsp://")):
        raise RuntimeError(tr("The camera URL must start with http://, https:// or rtsp://"))
    # Limit FFmpeg open timeout to 6s so unreachable URLs fail fast
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000")
    cap = cv2.VideoCapture(clean_url)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(tr("Could not connect to camera stream: {}", clean_url))
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        raise RuntimeError(tr("Connected but could not read a frame from {}", clean_url))
    print(f"IP camera ready ({frame.shape[1]}x{frame.shape[0]}): {clean_url}")
    return cap


def ensure_self_signed_cert(cert_dir: Path, lan_ip: str) -> tuple[Path, Path] | None:
    """Auto-generate a local self-signed TLS cert with SAN=IP:<lan_ip> and serverAuth EKU via `openssl`."""
    openssl = shutil.which("openssl")
    if not openssl:
        return None
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path = cert_dir / "meme_booth_cert.pem"
    key_path = cert_dir / "meme_booth_key.pem"
    meta_path = cert_dir / "cert_ip.txt"

    san_parts = [f"IP:{lan_ip}"]
    if lan_ip != "127.0.0.1":
        san_parts.append("IP:127.0.0.1")
    san_parts.append("DNS:localhost")
    san = ",".join(san_parts)
    stamp = f"v2:{san}"

    if cert_path.exists() and key_path.exists() and meta_path.exists():
        if meta_path.read_text(encoding="utf-8", errors="ignore").strip() == stamp:
            return cert_path, key_path

    cmd = [
        openssl,
        "req",
        "-x509",
        "-newkey",
        "rsa:2048",
        "-sha256",
        "-days",
        "365",
        "-nodes",
        "-keyout",
        str(key_path),
        "-out",
        str(cert_path),
        "-subj",
        f"/CN={lan_ip}",
        "-addext",
        "basicConstraints=critical,CA:FALSE",
        "-addext",
        "keyUsage=critical,digitalSignature,keyEncipherment",
        "-addext",
        "extendedKeyUsage=serverAuth",
        "-addext",
        f"subjectAltName={san}",
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=15)
        meta_path.write_text(stamp, encoding="utf-8")
        return cert_path, key_path
    except Exception:
        return None


class _TLSThreadingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer that runs TLS handshakes inside worker threads (never on accept()).

    Prevents mobile browsers' speculative TCP preconnects or self-signed cert warning aborts
    from blocking `accept()`, and cleanly redirects plain HTTP requests to HTTPS.
    """

    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 32

    def __init__(
        self,
        server_address,
        RequestHandlerClass,
        ssl_context: ssl.SSLContext | None = None,
        redirect_url: str = "",
        on_peer_seen: Callable[[str], None] | None = None,
    ):
        self.ssl_context = ssl_context
        self.redirect_url = redirect_url
        self.on_peer_seen = on_peer_seen
        super().__init__(server_address, RequestHandlerClass)

    def process_request_thread(self, request: socket.socket, client_address):
        peer_ip = client_address[0] if client_address else ""
        if self.on_peer_seen and peer_ip:
            try:
                self.on_peer_seen(peer_ip)
            except Exception:
                pass

        if self.ssl_context is not None:
            try:
                request.settimeout(8.0)
                first = request.recv(1, socket.MSG_PEEK)
                if not first:
                    self.shutdown_request(request)
                    return
                # Plain HTTP hit on HTTPS port (TLS ClientHello always starts with 0x16)
                if first != b"\x16":
                    # Drain the incoming HTTP request before closing so Linux sends a clean
                    # TCP FIN instead of RST (which causes ERR_CONNECTION_RESET on mobile browsers).
                    try:
                        request.settimeout(0.2)
                        drained = b""
                        while len(drained) < 16_384 and b"\r\n\r\n" not in drained:
                            chunk = request.recv(4096)
                            if not chunk:
                                break
                            drained += chunk
                    except OSError:
                        pass
                    loc = self.redirect_url or "/phone"
                    body = (
                        tr("<html><body>Redirecting to <a href='{}'>{}</a>...</body></html>", loc, loc)
                    ).encode("utf-8")
                    resp = (
                        b"HTTP/1.1 302 Found\r\n"
                        + f"Location: {loc}\r\n".encode("ascii", errors="ignore")
                        + b"Content-Type: text/html; charset=utf-8\r\n"
                        + f"Content-Length: {len(body)}\r\n".encode("ascii")
                        + b"Connection: close\r\n\r\n"
                        + body
                    )
                    try:
                        request.sendall(resp)
                    except OSError:
                        pass
                    self.shutdown_request(request)
                    return

                tls_sock = self.ssl_context.wrap_socket(request, server_side=True)
                tls_sock.settimeout(20.0)
                request = tls_sock
            except (ssl.SSLError, TimeoutError, OSError):
                # Normal when mobile browser pauses/aborts on first self-signed cert warning
                self.shutdown_request(request)
                return
        else:
            try:
                request.settimeout(20.0)
            except OSError:
                pass

        try:
            self.finish_request(request, client_address)
        except (ssl.SSLError, TimeoutError, BrokenPipeError, ConnectionResetError, OSError):
            pass
        except Exception:
            self.handle_error(request, client_address)
        finally:
            self.shutdown_request(request)


class PhoneCameraServer:
    """Mode B: Dedicated LAN HTTPS server (`0.0.0.0:8766`) so any iPhone/Android browser
    can stream its camera to Meme Booth via `/phone` + QR code without installing an app.
    """

    STREAM_TIMEOUT = 2.5

    def __init__(
        self,
        port: int = 8766,
        base_dir: Path | str | None = None,
        status_provider: Callable[[], dict[str, Any]] | None = None,
        control_handler: Callable[[str, str], dict[str, Any]] | None = None,
        bind_host: str = "0.0.0.0",
    ):
        self.bind_host = bind_host
        self.port = port
        self.base_dir = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent.parent
        self.phone_html_path = self.base_dir / "web" / "phone.html"
        self.cert_dir = self.base_dir / "certs"
        self._status_provider = status_provider
        self._control_handler = control_handler

        # Orientation controls can read facing while holding the session lock.
        self._lock = threading.RLock()
        self._frame_cond = threading.Condition(self._lock)
        self._latest_bgr: np.ndarray | None = None
        self._latest_facing: str = "user"
        self._last_frame_ts: float = 0.0
        self._stream_id = ""
        self._expires_at = 0.0
        self._last_seq: int = 0
        self._frame_times: deque[float] = deque(maxlen=20)

        self._server: _TLSThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.lan_ip: str = get_lan_ip()
        self.use_https: bool = False
        self.url: str = ""
        self.qr_markup: str = ""
        self._seen_peers: set[str] = set()

    @property
    def running(self) -> bool:
        return self._server is not None

    def _active_stream_locked(self) -> str:
        if self._stream_id and time.monotonic() >= self._expires_at:
            self._clear_stream_locked()
        return self._stream_id

    def _clear_stream_locked(self):
        self._stream_id = ""
        self._expires_at = 0.0
        self._last_seq = 0
        self._latest_bgr = None
        self._latest_facing = "user"
        self._last_frame_ts = 0.0
        self._frame_times.clear()
        self._frame_cond.notify_all()

    def disconnect(self):
        """Revoke the current stream without changing the QR code."""
        with self._frame_cond:
            self._clear_stream_locked()

    def start(self) -> dict[str, Any]:
        if self._server is not None:
            return self.info()

        self.lan_ip = get_lan_ip()
        certs = ensure_self_signed_cert(self.cert_dir, self.lan_ip)
        parent = self

        class PhoneHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def _send(self, code: int, data: bytes, ctype: str):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if path in ("/", "/phone"):
                    if parent.phone_html_path.exists():
                        self._send(HTTPStatus.OK, parent.phone_html_path.read_bytes(), "text/html; charset=utf-8")
                    else:
                        self._send(HTTPStatus.NOT_FOUND, b"phone.html missing", "text/plain")
                    return
                if path == "/i18n.js":
                    self._send(HTTPStatus.OK, browser_script(parent.phone_html_path.parent), "application/javascript; charset=utf-8")
                    return
                if path == "/favicon.ico":
                    self.send_response(HTTPStatus.NO_CONTENT)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if path == "/phone/ping":
                    self._send(HTTPStatus.OK, b'{"ok":true}', "application/json; charset=utf-8")
                    return
                if path == "/phone/status":
                    st = parent._status_provider() if parent._status_provider else {}
                    with parent._lock:
                        st = {**st, "stream_active": bool(parent._active_stream_locked())}
                    self._send(
                        HTTPStatus.OK,
                        json.dumps(st, ensure_ascii=False).encode("utf-8"),
                        "application/json; charset=utf-8",
                    )
                    return
                self._send(HTTPStatus.NOT_FOUND, b"Not Found", "text/plain")

            def _conflict(self):
                self._send(HTTPStatus.CONFLICT, b'{"ok":false}', "application/json")

            def do_POST(self):
                path = self.path.split("?", 1)[0]
                stream_id = self.headers.get("X-Stream-Id", "")
                if path in ("/phone/start", "/phone/stop"):
                    if self.headers.get("Content-Length", "0") != "0":
                        self.send_error(HTTPStatus.BAD_REQUEST)
                        return
                    with parent._frame_cond:
                        active = parent._active_stream_locked()
                        if path == "/phone/start" and not active and self.server is parent._server:
                            parent._stream_id = secrets.token_urlsafe(24)
                            parent._expires_at = time.monotonic() + parent.STREAM_TIMEOUT
                            result = {"stream_id": parent._stream_id}
                        elif path == "/phone/stop" and active and stream_id == active:
                            parent._clear_stream_locked()
                            result = {"ok": True}
                        else:
                            result = None
                    if result is None:
                        self._conflict()
                    else:
                        self._send(HTTPStatus.OK, json.dumps(result).encode(), "application/json")
                    return
                if path == "/phone/control":
                    length = int(self.headers.get("Content-Length", "0"))
                    if length <= 0 or length > 16_384:
                        self._send(HTTPStatus.BAD_REQUEST, b'{"error":"invalid payload"}', "application/json; charset=utf-8")
                        return
                    raw = self.rfile.read(length)
                    try:
                        payload = json.loads(raw.decode("utf-8"))
                        with parent._lock:
                            if not stream_id or stream_id != parent._active_stream_locked():
                                resp = None
                            elif parent._control_handler is None:
                                resp = {"error": "Phone controls unavailable"}
                            else:
                                resp = parent._control_handler(
                                    str(payload.get("key", "")),
                                    str(payload.get("value", "")),
                                )
                        if resp is None:
                            self._conflict()
                            return
                    except Exception as e:
                        resp = {"error": str(e)}
                    self._send(
                        HTTPStatus.OK,
                        json.dumps(resp, ensure_ascii=False).encode("utf-8"),
                        "application/json; charset=utf-8",
                    )
                    return
                if path != "/phone/frame":
                    self._send(HTTPStatus.NOT_FOUND, b"Not Found", "text/plain")
                    return
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 6_000_000:
                    self._send(HTTPStatus.BAD_REQUEST, b'{"error":"invalid frame size"}', "application/json")
                    return
                raw = self.rfile.read(length)
                with parent._lock:
                    authorized = stream_id and stream_id == parent._active_stream_locked()
                if not authorized:
                    self._conflict()
                    return
                arr = np.frombuffer(raw, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    self._send(HTTPStatus.BAD_REQUEST, b'{"error":"invalid jpeg"}', "application/json")
                    return
                facing_hdr = (self.headers.get("X-Camera-Facing") or "user").strip().lower()
                facing = "environment" if facing_hdr in ("environment", "back", "rear") else "user"
                try:
                    seq = int(self.headers.get("X-Frame-Seq") or "0")
                except ValueError:
                    seq = 0

                with parent._frame_cond:
                    # A disconnect or handoff can occur during JPEG decoding.
                    authorized = stream_id == parent._active_stream_locked()
                    if authorized and seq > parent._last_seq:
                        now = time.monotonic()
                        parent._latest_bgr = bgr
                        parent._latest_facing = facing
                        parent._last_frame_ts = now
                        parent._expires_at = now + parent.STREAM_TIMEOUT
                        parent._last_seq = seq
                        parent._frame_times.append(now)
                        parent._frame_cond.notify_all()
                if not authorized:
                    self._conflict()
                    return

                st = parent._status_provider() if parent._status_provider else {}
                resp = {
                    "ok": True,
                    "w": bgr.shape[1],
                    "h": bgr.shape[0],
                    "active_meme_id": st.get("active_meme_id"),
                    "active_meme_name": st.get("active_meme_name", ""),
                    "countdown": st.get("countdown"),
                    "photo_saved": st.get("photo_saved"),
                    "reason": st.get("reason", ""),
                    "rotation": st.get("rotation", 0),
                    "mirror": st.get("mirror"),
                    "flip_v": st.get("flip_v", False),
                }
                self._send(
                    HTTPStatus.OK,
                    json.dumps(resp, ensure_ascii=False).encode("utf-8"),
                    "application/json; charset=utf-8",
                )

        ssl_ctx: ssl.SSLContext | None = None
        if certs is not None:
            ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ssl_ctx.load_cert_chain(certfile=str(certs[0]), keyfile=str(certs[1]))
            ssl_ctx.options |= ssl.OP_NO_TICKET
            try:
                ssl_ctx.set_alpn_protocols(["http/1.1"])
            except NotImplementedError:
                pass
            self.use_https = True
        else:
            self.use_https = False

        def on_peer(ip: str):
            if ip not in parent._seen_peers and ip != "127.0.0.1":
                parent._seen_peers.add(ip)
                print(f"[PhoneCam] Phone connected from {ip}")

        srv = _TLSThreadingHTTPServer(
            (self.bind_host, self.port),
            PhoneHandler,
            ssl_context=ssl_ctx,
            on_peer_seen=on_peer,
        )
        self.port = srv.server_address[1]
        scheme = "https" if self.use_https else "http"
        self.url = f"{scheme}://{self.lan_ip}:{self.port}/phone"
        srv.redirect_url = self.url
        try:
            self.qr_markup = qr_svg(self.url)
        except Exception:
            self.qr_markup = ""

        self._server = srv
        self._thread = threading.Thread(target=srv.serve_forever, daemon=True)
        self._thread.start()
        print(f"Phone camera server ({scheme.upper()}) listening at {self.url}")
        return self.info()

    def stop(self):
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
        self.disconnect()

    @property
    def facing(self) -> str:
        with self._lock:
            return self._latest_facing

    def wait_for_frame(self, last_ts: float, timeout: float = 0.05) -> tuple[np.ndarray | None, float, str]:
        """Event-driven wait for a newer phone frame (eliminates polling sleep latency)."""
        with self._frame_cond:
            if self._last_frame_ts == last_ts:
                self._frame_cond.wait(timeout=timeout)
            now = time.monotonic()
            if self._latest_bgr is None or (now - self._last_frame_ts) > self.STREAM_TIMEOUT:
                return None, self._last_frame_ts, self._latest_facing
            if self._last_frame_ts == last_ts:
                return None, last_ts, self._latest_facing
            return self._latest_bgr.copy(), self._last_frame_ts, self._latest_facing

    def get_latest_frame(self, max_age_sec: float = STREAM_TIMEOUT) -> np.ndarray | None:
        now = time.monotonic()
        with self._lock:
            if self._latest_bgr is None or (now - self._last_frame_ts) > max_age_sec:
                return None
            return self._latest_bgr.copy()

    def is_connected(self, max_age_sec: float = STREAM_TIMEOUT) -> bool:
        with self._lock:
            return self._latest_bgr is not None and (time.monotonic() - self._last_frame_ts) <= max_age_sec

    def phone_fps(self) -> float:
        with self._lock:
            if len(self._frame_times) < 2:
                return 0.0
            dt = self._frame_times[-1] - self._frame_times[0]
            return (len(self._frame_times) - 1) / dt if dt > 1e-3 else 0.0

    def info(self) -> dict[str, Any]:
        with self._lock:
            active = bool(self._active_stream_locked())
        return {
            "stream_active": active,
            "running": self.running,
            "https": self.use_https,
            "url": self.url,
            "lan_ip": self.lan_ip,
            "port": self.port,
            "connected": self.is_connected(),
            "phone_fps": round(self.phone_fps(), 1),
            "qr_svg": self.qr_markup,
        }


_MODPROBE_LOOPBACK_CMD = (
    'modprobe v4l2loopback devices=2 video_nr=10,11 '
    'card_label="Android USB Cam,Meme Booth Cam" exclusive_caps=1,1'
)

# Official Genymobile/scrcpy static Linux x86_64 installer (needed on Ubuntu 22.04/24.04, Debian 12 & RHEL
# where repo scrcpy is missing or <2.5 and lacks `--video-source=camera` or `--no-window`).
MIN_SCRCPY_VERSION: tuple[int, int] = (2, 5)
_SCRCPY_PREBUILT_INSTALL_CMD = (
    "python3 -c \""
    "import json,os,shutil,tarfile,tempfile,urllib.request;"
    "rel=json.loads(urllib.request.urlopen('https://api.github.com/repos/Genymobile/scrcpy/releases/latest',timeout=20).read());"
    "a=next(x for x in rel['assets'] if 'linux-x86_64' in x['name'] and x['name'].endswith('.tar.gz'));"
    "d=tempfile.mkdtemp();"
    "p=os.path.join(d,a['name']);"
    "urllib.request.urlretrieve(a['browser_download_url'],p);"
    "tarfile.open(p,'r:gz').extractall(d);"
    "src=next(os.path.join(d,x) for x in os.listdir(d) if x.startswith('scrcpy-linux'));"
    "dst='/usr/local/lib/scrcpy';"
    "shutil.rmtree(dst,ignore_errors=True);"
    "shutil.copytree(src,dst);"
    "os.path.exists('/usr/local/bin/scrcpy') and os.remove('/usr/local/bin/scrcpy');"
    "os.symlink(os.path.join(dst,'scrcpy'),'/usr/local/bin/scrcpy');"
    "shutil.rmtree(d,ignore_errors=True)"
    "\""
)


def _parse_os_release(text: str) -> dict[str, str]:
    data: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        data[k.strip()] = v.strip().strip('"').strip("'")
    return data


def _parse_scrcpy_version(output: str) -> tuple[int, int] | None:
    """Parse `scrcpy X.Y[.Z]` from `scrcpy --version` output."""
    for line in output.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0].lower() == "scrcpy":
            nums = parts[1].lstrip("v").split(".")
            try:
                return int(nums[0]), int(nums[1]) if len(nums) > 1 else 0
            except ValueError:
                return None
    return None


def detect_linux_distro_plan(
    os_release_text: str | None = None,
    which_fn: Callable[[str], str | None] | None = None,
    kernel_release: str | None = None,
    headers_exist: bool | None = None,
    arch: str | None = None,
) -> dict[str, Any]:
    """Detect the active Linux distribution & package manager and build the exact Mode C install plan
    for `scrcpy >= 2.5`, `adb`, and `v4l2loopback` (handling Arch/Manjaro/CachyOS, Ubuntu/Debian
    outdated apt scrcpy, Fedora RPM Fusion + COPR, RHEL/Rocky/Alma EPEL + RPM Fusion, openSUSE, Void, Alpine).
    """
    which = which_fn or shutil.which
    if os_release_text is None:
        osr_path = Path("/etc/os-release")
        try:
            os_release_text = osr_path.read_text(encoding="utf-8", errors="ignore") if osr_path.exists() else ""
        except OSError:
            os_release_text = ""

    info = _parse_os_release(os_release_text)
    distro_id = info.get("ID", "").lower()
    id_like = info.get("ID_LIKE", "").lower().split()
    tokens = {distro_id, *id_like}
    pretty_name = info.get("PRETTY_NAME") or info.get("NAME") or "Linux"
    _CLEAN_DISTRO_NAMES = {
        "cachyos": "CachyOS",
        "arch": "Arch Linux",
        "endeavouros": "EndeavourOS",
        "manjaro": "Manjaro",
        "garuda": "Garuda",
        "ubuntu": "Ubuntu",
        "debian": "Debian",
        "linuxmint": "Linux Mint",
        "pop": "Pop!_OS",
        "elementary": "elementary OS",
        "kali": "Kali Linux",
        "zorin": "Zorin OS",
        "fedora": "Fedora",
        "nobara": "Nobara",
        "rhel": "RHEL",
        "centos": "CentOS",
        "rocky": "Rocky Linux",
        "almalinux": "AlmaLinux",
        "ol": "Oracle Linux",
        "opensuse-tumbleweed": "openSUSE",
        "opensuse-leap": "openSUSE",
        "opensuse": "openSUSE",
        "void": "Void Linux",
        "alpine": "Alpine",
    }
    short_name = _CLEAN_DISTRO_NAMES.get(distro_id)
    if not short_name:
        raw_nm = (info.get("NAME") or pretty_name).split(" (")[0].strip()
        short_name = raw_nm if len(raw_nm) <= 16 else (distro_id.title() or "Linux")

    kver = kernel_release if kernel_release is not None else platform.release()
    machine = (arch if arch is not None else platform.machine()).lower()
    is_x86_64 = machine in ("x86_64", "amd64")
    if headers_exist is None:
        headers_exist = Path(f"/lib/modules/{kver}/build").exists() if kver else True

    def _arch_headers_pkg(kv: str) -> str:
        low = kv.lower()
        if "manjaro" in low:
            # Manjaro uses versioned headers packages like `linux612-headers` for `6.12.x-MANJARO`
            parts = kv.split(".")
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                return f"linux{parts[0]}{parts[1]}-headers"
        for flavor in ("cachyos", "zen", "lts", "hardened", "xanmod"):
            if flavor in low:
                return f"linux-{flavor}-headers"
        return "linux-headers"

    family = "unknown"
    pkg_mgr = ""
    pkgs: list[str] = []
    root_cmd = ""
    display_cmd = ""

    if (tokens & {"arch", "cachyos", "endeavouros", "manjaro", "garuda", "artix", "steamos"}) or which("pacman"):
        family = "arch"
        pkg_mgr = "pacman"
        pkgs = ["scrcpy", "android-tools", "v4l2loopback-dkms"]
        if not headers_exist:
            pkgs.append(_arch_headers_pkg(kver))
        pkg_str = " ".join(pkgs)
        root_cmd = f"pacman -S --needed --noconfirm {pkg_str}"
        display_cmd = f"sudo pacman -S --needed {pkg_str}"
    elif (tokens & {"ubuntu", "debian", "linuxmint", "pop", "elementary", "kali", "raspbian", "zorin"}) or which("apt-get"):
        family = "debian"
        pkg_mgr = "apt-get"
        # Ubuntu 22.04/24.04 & Debian 12 ship outdated scrcpy (<2.5) in apt without `--video-source=camera` / `--no-window`!
        # Install adb + v4l2loopback via apt, and fetch official prebuilt scrcpy (>=2.5) on x86_64.
        pkgs = ["adb", "v4l2loopback-dkms", "v4l2loopback-utils"]
        if not headers_exist and kver:
            pkgs.append(f"linux-headers-{kver}")
        if not is_x86_64:
            pkgs.insert(0, "scrcpy")
        pkg_str = " ".join(pkgs)
        apt_part = (
            f"DEBIAN_FRONTEND=noninteractive apt-get update && "
            f"DEBIAN_FRONTEND=noninteractive apt-get install -y {pkg_str}"
        )
        if is_x86_64:
            root_cmd = f"{apt_part} && {_SCRCPY_PREBUILT_INSTALL_CMD}"
            display_cmd = f"sudo apt update && sudo apt install -y {pkg_str} (+ latest scrcpy from GitHub)"
        else:
            root_cmd = apt_part
            display_cmd = f"sudo apt update && sudo apt install -y {pkg_str}"
    elif (distro_id in {"fedora", "nobara"}) or ("fedora" in tokens and not (tokens & {"rhel", "centos", "rocky", "almalinux", "ol"})):
        family = "fedora"
        pkg_mgr = "dnf"
        # Base Fedora repos do not include `v4l2loopback` (RPM Fusion Free) or `scrcpy` (COPR zeno/scrcpy)
        pkgs = ["android-tools", "scrcpy", "akmod-v4l2loopback", "v4l2loopback"]
        if not headers_exist:
            pkgs.append("kernel-devel")
        pkg_str = " ".join(pkgs)
        rpmfusion = (
            "dnf install -y "
            "https://mirrors.rpmfusion.org/free/fedora/rpmfusion-free-release-$(rpm -E %fedora).noarch.rpm || true"
        )
        copr = "dnf copr enable -y zeno/scrcpy"
        akmod_build = "(command -v akmods >/dev/null 2>&1 && akmods --force || true)"
        root_cmd = f"({rpmfusion}) && {copr} && dnf install -y {pkg_str} && {akmod_build}"
        display_cmd = f"sudo dnf copr enable -y zeno/scrcpy && sudo dnf install -y {pkg_str} (including RPM Fusion Free)"
    elif (tokens & {"rhel", "centos", "rocky", "almalinux", "ol"}) or which("dnf"):
        family = "rhel"
        pkg_mgr = "dnf"
        # RHEL / Rocky / AlmaLinux need EPEL + RPM Fusion Free EL for v4l2loopback, plus prebuilt scrcpy
        pkgs = ["android-tools", "akmod-v4l2loopback", "v4l2loopback"]
        if not headers_exist:
            pkgs.append("kernel-devel")
        pkg_str = " ".join(pkgs)
        epel_rpmf = (
            "dnf install -y epel-release && "
            "(dnf install -y https://mirrors.rpmfusion.org/free/el/rpmfusion-free-release-$(rpm -E %rhel).noarch.rpm || true)"
        )
        akmod_build = "(command -v akmods >/dev/null 2>&1 && akmods --force || true)"
        if is_x86_64:
            root_cmd = f"{epel_rpmf} && dnf install -y {pkg_str} && {akmod_build} && {_SCRCPY_PREBUILT_INSTALL_CMD}"
            display_cmd = f"sudo dnf install -y epel-release + RPM Fusion EL + {pkg_str} (+ latest scrcpy)"
        else:
            root_cmd = f"{epel_rpmf} && dnf install -y {pkg_str} && {akmod_build}"
            display_cmd = f"sudo dnf install -y epel-release + RPM Fusion EL + {pkg_str}"
    elif (tokens & {"opensuse", "opensuse-tumbleweed", "opensuse-leap", "suse", "sles"}) or which("zypper"):
        family = "suse"
        pkg_mgr = "zypper"
        pkgs = ["scrcpy", "android-tools", "v4l2loopback-kmp-default"]
        pkg_str = " ".join(pkgs)
        root_cmd = f"zypper --non-interactive install {pkg_str}"
        display_cmd = f"sudo zypper install -y {pkg_str}"
    elif ("void" in tokens) or which("xbps-install"):
        family = "void"
        pkg_mgr = "xbps-install"
        pkgs = ["scrcpy", "android-tools", "v4l2loopback"]
        pkg_str = " ".join(pkgs)
        root_cmd = f"xbps-install -Sy {pkg_str}"
        display_cmd = f"sudo xbps-install -Sy {pkg_str}"
    elif ("alpine" in tokens) or which("apk"):
        family = "alpine"
        pkg_mgr = "apk"
        pkgs = ["scrcpy", "android-tools", "v4l2loopback"]
        pkg_str = " ".join(pkgs)
        root_cmd = f"apk add {pkg_str}"
        display_cmd = f"sudo apk add {pkg_str}"

    return {
        "id": distro_id or "linux",
        "name": short_name,
        "pretty_name": pretty_name,
        "family": family,
        "pkg_manager": pkg_mgr,
        "packages": pkgs,
        "root_install_cmd": root_cmd,
        "display_install_cmd": display_cmd,
        "supported": bool(root_cmd),
    }


def detect_v4l2loopback_install_plan(
    os_release_text: str | None = None,
    which_fn: Callable[[str], str | None] | None = None,
    kernel_release: str | None = None,
    headers_exist: bool | None = None,
) -> dict[str, Any]:
    """Detect active Linux distro & build the minimal package install command for `v4l2loopback` only
    (used by Virtual Camera output without forcing scrcpy/adb installation).
    """
    base = detect_linux_distro_plan(
        os_release_text=os_release_text,
        which_fn=which_fn,
        kernel_release=kernel_release,
        headers_exist=headers_exist,
    )
    family = base["family"]
    keep_pkgs = [p for p in base["packages"] if "loopback" in p or "header" in p or "kernel-devel" in p]
    pkg_str = " ".join(keep_pkgs)
    root_cmd = ""
    display_cmd = ""
    if family == "arch" and keep_pkgs:
        root_cmd = f"pacman -S --needed --noconfirm {pkg_str}"
        display_cmd = f"sudo pacman -S --needed {pkg_str}"
    elif family == "debian" and keep_pkgs:
        root_cmd = (
            f"DEBIAN_FRONTEND=noninteractive apt-get update && "
            f"DEBIAN_FRONTEND=noninteractive apt-get install -y {pkg_str}"
        )
        display_cmd = f"sudo apt update && sudo apt install -y {pkg_str}"
    elif family == "fedora" and keep_pkgs:
        rpmfusion = (
            "dnf install -y "
            "https://mirrors.rpmfusion.org/free/fedora/rpmfusion-free-release-$(rpm -E %fedora).noarch.rpm || true"
        )
        akmod_build = "(command -v akmods >/dev/null 2>&1 && akmods --force || true)"
        root_cmd = f"({rpmfusion}) && dnf install -y {pkg_str} && {akmod_build}"
        display_cmd = f"sudo dnf install -y {pkg_str} (including RPM Fusion Free)"
    elif family == "rhel" and keep_pkgs:
        epel_rpmf = (
            "dnf install -y epel-release && "
            "(dnf install -y https://mirrors.rpmfusion.org/free/el/rpmfusion-free-release-$(rpm -E %rhel).noarch.rpm || true)"
        )
        akmod_build = "(command -v akmods >/dev/null 2>&1 && akmods --force || true)"
        root_cmd = f"{epel_rpmf} && dnf install -y {pkg_str} && {akmod_build}"
        display_cmd = f"sudo dnf install -y epel-release + RPM Fusion EL + {pkg_str}"
    elif family == "suse" and keep_pkgs:
        root_cmd = f"zypper --non-interactive install {pkg_str}"
        display_cmd = f"sudo zypper install -y {pkg_str}"
    elif family == "void" and keep_pkgs:
        root_cmd = f"xbps-install -Sy {pkg_str}"
        display_cmd = f"sudo xbps-install -Sy {pkg_str}"
    elif family == "alpine" and keep_pkgs:
        root_cmd = f"apk add {pkg_str}"
        display_cmd = f"sudo apk add {pkg_str}"

    return {
        **base,
        "packages": keep_pkgs,
        "root_install_cmd": root_cmd,
        "display_install_cmd": display_cmd,
        "supported": bool(root_cmd),
    }


def _find_terminal_launcher(script_path: str) -> list[str] | None:
    """Find an installed desktop terminal emulator to run interactive `sudo` as fallback if pkexec has no agent."""
    candidates: list[tuple[str, list[str]]] = [
        ("kitty", ["--title", "Meme Booth — Android USB camera setup", "bash", script_path]),
        ("alacritty", ["-t", "Meme Booth — Android USB camera setup", "-e", "bash", script_path]),
        ("konsole", ["-e", "bash", script_path]),
        ("foot", ["-T", "Meme Booth — Android USB camera setup", "bash", script_path]),
        ("ghostty", ["-e", "bash", script_path]),
        ("wezterm", ["start", "--", "bash", script_path]),
        ("gnome-terminal", ["--wait", "--", "bash", script_path]),
        ("xfce4-terminal", ["-e", f"bash {shlex.quote(script_path)}"]),
        ("xterm", ["-T", "Meme Booth — Android USB camera setup", "-e", "bash", script_path]),
    ]
    for bin_name, args in candidates:
        exe = shutil.which(bin_name)
        if exe:
            return [exe, *args]
    return None


def run_privileged_linux_command(
    root_cmd: str,
    banner_title: str,
    script_prefix: str,
    pending_err_msg: str,
    manual_fallback_msg: str,
    on_terminal_prompt: Callable[[str], None] | None = None,
) -> tuple[bool, str]:
    """Run a root shell command on Linux via euid==0, passwordless sudo, pkexec, or desktop terminal."""
    ok = False
    err_detail = ""
    cancelled = False
    try:
        is_root = hasattr(os, "geteuid") and os.geteuid() == 0
        if is_root:
            r = subprocess.run(["sh", "-c", root_cmd], capture_output=True, text=True, timeout=600)
            ok = r.returncode == 0
            err_detail = (r.stderr or r.stdout or "").strip()
        elif shutil.which("sudo") and subprocess.run(["sudo", "-n", "true"], capture_output=True, timeout=3).returncode == 0:
            r = subprocess.run(["sudo", "-n", "sh", "-c", root_cmd], capture_output=True, text=True, timeout=600)
            ok = r.returncode == 0
            err_detail = (r.stderr or r.stdout or "").strip()
        else:
            tried_pkexec_no_agent = False
            if shutil.which("pkexec"):
                r = subprocess.run(["pkexec", "sh", "-c", root_cmd], capture_output=True, text=True, timeout=600)
                if r.returncode == 0:
                    ok = True
                elif r.returncode == 126:
                    cancelled = True
                    err_detail = tr("Administrator authentication canceled.")
                else:
                    combined = (r.stderr or r.stdout or "").strip()
                    if r.returncode == 127 or "authentication agent" in combined.lower() or "no authorization" in combined.lower():
                        tried_pkexec_no_agent = True
                    else:
                        err_detail = combined

            if not ok and not cancelled and (tried_pkexec_no_agent or not shutil.which("pkexec")):
                with tempfile.NamedTemporaryFile("w", suffix=".sh", prefix=script_prefix, delete=False) as tf:
                    tf.write("#!/usr/bin/env bash\n")
                    tf.write(f'echo "=== {banner_title} ==="\n')
                    tf.write(f"sudo sh -c {shlex.quote(root_cmd)}\n")
                    tf.write("rc=$?\n")
                    tf.write('if [ "$rc" -eq 0 ]; then echo "[OK] Done! Closing in 2 seconds..."; sleep 2; ')
                    tf.write('else echo "[ERROR] Exit code $rc. Press Enter to close..."; read -r _; fi\n')
                    tf.write("exit $rc\n")
                    tmp_script = tf.name
                os.chmod(tmp_script, 0o700)
                term_cmd = _find_terminal_launcher(tmp_script)
                if term_cmd:
                    if on_terminal_prompt is not None:
                        on_terminal_prompt(Path(term_cmd[0]).name)
                    try:
                        r2 = subprocess.run(term_cmd, timeout=600)
                        ok = r2.returncode == 0
                        if not ok:
                            err_detail = pending_err_msg
                    finally:
                        try:
                            os.unlink(tmp_script)
                        except OSError:
                            pass
                else:
                    try:
                        os.unlink(tmp_script)
                    except OSError:
                        pass
                    err_detail = manual_fallback_msg
    except subprocess.TimeoutExpired:
        err_detail = tr("Installation timed out.")
    except Exception as e:
        err_detail = str(e)
    return ok, err_detail


class AndroidUsbCamManager:
    """Mode C (Android 12+ -> Linux): Auto-detect distro, install scrcpy/adb/v4l2loopback,
    and manage `scrcpy --video-source=camera --v4l2-sink=/dev/videoX`.
    """

    def __init__(self):
        self._proc: subprocess.Popen | None = None
        self._process_lock = threading.Lock()
        self._device_lock = threading.Lock()
        self._serials: dict[str, str] = {}
        self._active_device_id = ""
        self._active_sink: str | None = None
        self._active_index: int | None = None
        self._install_lock = threading.Lock()
        self._install_thread: threading.Thread | None = None
        self._install_state: str = "idle"  # "idle" | "running" | "done" | "error"
        self._install_msg: str = ""
        self._distro_plan: dict[str, Any] = (
            detect_linux_distro_plan() if platform.system() == "Linux" else {"name": platform.system(), "supported": False}
        )

    def _find_scrcpy(self) -> tuple[str | None, tuple[int, int] | None]:
        """Prefer /usr/local/bin/scrcpy (prebuilt >=2.5) over potentially outdated system apt scrcpy."""
        candidates = ["/usr/local/bin/scrcpy"]
        sys_bin = shutil.which("scrcpy")
        if sys_bin and sys_bin not in candidates:
            candidates.append(sys_bin)
        best_path: str | None = None
        best_ver: tuple[int, int] | None = None
        for path in candidates:
            if not path or not Path(path).exists():
                continue
            try:
                res = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=3)
                ver = _parse_scrcpy_version((res.stdout or "") + "\n" + (res.stderr or ""))
            except Exception:
                ver = None
            if ver is not None and ver >= MIN_SCRCPY_VERSION:
                return path, ver
            if best_path is None:
                best_path, best_ver = path, ver
        return best_path, best_ver

    def _has_loopback_module(self) -> bool:
        if platform.system() != "Linux":
            return False
        modinfo = shutil.which("modinfo") or ("/usr/sbin/modinfo" if Path("/usr/sbin/modinfo").exists() else None)
        if not modinfo:
            return False
        try:
            res = subprocess.run([modinfo, "v4l2loopback"], capture_output=True, timeout=3)
            return res.returncode == 0
        except Exception:
            return False

    def _find_loopback_sinks(self) -> list[dict[str, Any]]:
        if platform.system() != "Linux":
            return []
        sinks: list[dict[str, Any]] = []
        sys_v4l = Path("/sys/class/video4linux")
        if not sys_v4l.exists():
            return sinks
        for p in sorted(sys_v4l.iterdir(), key=lambda x: x.name):
            if not (p.name.startswith("video") and p.name[5:].isdigit()):
                continue
            dev_path = f"/dev/{p.name}"
            _, driver, card = _linux_query_v4l2_caps(dev_path)
            if "loopback" in driver.lower():
                label = card or p.name
                # Never steal Meme Booth Virtual Cam output sink when another sink exists
                sinks.append({"index": int(p.name[5:]), "path": dev_path, "name": label})
        sinks.sort(key=lambda s: (1 if "meme booth" in s["name"].lower() else 0, s["index"]))
        return sinks

    def _adb_devices(self) -> list[dict[str, str]]:
        """Keep serials private and selection IDs stable across ADB list reordering."""
        adb = shutil.which("adb")
        if not adb:
            return []
        try:
            res = subprocess.run([adb, "devices", "-l"], capture_output=True, text=True, timeout=4, check=True)
        except (OSError, subprocess.SubprocessError):
            return []
        devices = []
        with self._device_lock:
            for line in res.stdout.splitlines():
                parts = line.split()
                if len(parts) < 2 or parts[1] != "device":
                    continue
                serial = parts[0]
                if ":" in serial or serial.startswith("emulator-") or "._adb-tls-connect." in serial:
                    continue
                model = next((v[6:] for v in parts[2:] if v.startswith("model:")), "")
                if not model or serial in model:
                    model = "Android"
                key = self._serials.setdefault(serial, str(len(self._serials) + 1))
                devices.append({"id": key, "name": model.replace("_", " ")})
        return sorted(devices, key=lambda device: int(device["id"]))

    def is_running(self) -> bool:
        proc = self._proc
        return proc is not None and proc.poll() is None

    @property
    def active_index(self) -> int | None:
        return self._active_index if self.is_running() else None

    def disconnected(self, index: int) -> bool:
        """Poll scrcpy without running ADB or waiting on a camera switch."""
        if not self._process_lock.acquire(blocking=False):
            return False
        try:
            return self.active_index != index
        finally:
            self._process_lock.release()

    def is_installing(self) -> bool:
        with self._install_lock:
            return self._install_state == "running"

    def status(self) -> dict[str, Any]:
        is_linux = platform.system() == "Linux"
        plan = self._distro_plan
        has_adb = bool(shutil.which("adb")) if is_linux else False
        scrcpy_bin, scrcpy_ver = self._find_scrcpy() if is_linux else (None, None)
        scrcpy_too_old = bool(scrcpy_bin and scrcpy_ver is not None and scrcpy_ver < MIN_SCRCPY_VERSION)
        has_scrcpy = bool(scrcpy_bin) and not scrcpy_too_old
        sinks = self._find_loopback_sinks() if is_linux else []
        has_loopback_mod = bool(sinks) or (self._has_loopback_module() if is_linux else False)
        adb_devs = self._adb_devices() if has_adb else []

        needs_install = is_linux and (not has_adb or not has_scrcpy or not has_loopback_mod)
        needs_modprobe = is_linux and (not bool(sinks))
        ready = is_linux and has_adb and has_scrcpy and bool(sinks) and bool(adb_devs)

        missing_hints: list[str] = []
        if not is_linux:
            missing_hints.append(tr("USB mode with scrcpy is available only on Linux."))
        else:
            if scrcpy_too_old and scrcpy_ver is not None:
                missing_hints.append(
                    tr("scrcpy v{}.{} is too old for camera support (requires 2.5+). Click Install packages to upgrade.", scrcpy_ver[0], scrcpy_ver[1])
                )
            if needs_install:
                if plan.get("display_install_cmd"):
                    missing_hints.append(tr("Install packages ({}): {}", plan['name'], plan['display_install_cmd']))
                else:
                    missing_hints.append(tr("Install manually: scrcpy (>=2.5), android-tools/adb, v4l2loopback-dkms"))
            if needs_modprobe:
                missing_hints.append(tr("Load virtual camera: sudo {}", _MODPROBE_LOOPBACK_CMD))
            if has_adb and not adb_devs:
                missing_hints.append(tr("Enable USB debugging on Android 12+ and connect a USB cable."))

        with self._install_lock:
            inst_state = self._install_state
            inst_msg = self._install_msg

        return {
            "supported_os": is_linux,
            "distro": {
                "name": plan.get("name", platform.system()),
                "family": plan.get("family", "unknown"),
                "pkg_manager": plan.get("pkg_manager", ""),
                "display_install_cmd": plan.get("display_install_cmd", ""),
                "supported": bool(plan.get("supported")),
            },
            "has_adb": has_adb,
            "has_scrcpy": has_scrcpy,
            "has_loopback_mod": has_loopback_mod,
            "needs_install": needs_install,
            "needs_modprobe": needs_modprobe,
            "sinks": sinks,
            "adb_devices": adb_devs,
            "ready": ready,
            "running": self.is_running(),
            "installing": inst_state == "running",
            "install_state": inst_state,
            "install_message": inst_msg,
            "active_sink": self._active_sink if self.is_running() else None,
            "active_index": self.active_index,
            "active_device_id": self._active_device_id if self.is_running() else "",
            "hints": missing_hints,
        }

    def install_dependencies(
        self,
        auto_start_facing: str | None = None,
        size: str = "1280x720",
        on_started: Callable[[int], None] | None = None,
        device_id: str = "",
    ) -> tuple[bool, str]:
        """Auto-detect Linux distro, install missing packages & load v4l2loopback asynchronously."""
        st = self.status()
        if not st["supported_os"]:
            return False, tr("Automatic USB camera setup requires Linux.")

        with self._install_lock:
            if self._install_state == "running":
                return True, self._install_msg or tr("Installing USB camera dependencies...")

        plan = self._distro_plan
        steps: list[str] = []
        if st["needs_install"]:
            if not plan.get("root_install_cmd"):
                return (
                    False,
                    tr("Could not detect the package manager for {}. Install scrcpy, adb and v4l2loopback manually.", plan.get('name', 'Linux')),
                )
            steps.append(plan["root_install_cmd"])
        if st["needs_modprobe"] or st["needs_install"]:
            steps.append(_MODPROBE_LOOPBACK_CMD)

        if not steps:
            if auto_start_facing:
                ok_s, msg_s, s_idx = self.start(facing=auto_start_facing, size=size, device_id=device_id)
                if ok_s and s_idx is not None and on_started:
                    on_started(s_idx)
                return ok_s, msg_s
            return True, tr("scrcpy, adb and v4l2loopback are ready!")

        root_cmd = " && ".join(steps)
        action_lbl = (
            tr("Installing dependencies for {} ({})", plan['name'], plan['pkg_manager'])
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
                banner_title="Meme Booth: Android USB camera setup",
                script_prefix="meme_usb_install_",
                pending_err_msg=tr("Installation still pending. Check the terminal window."),
                manual_fallback_msg=tr(
                    "No Polkit dialog or terminal available. Run manually: {}",
                    plan.get("display_install_cmd", root_cmd),
                ),
                on_terminal_prompt=_on_term,
            )

            # Re-verify actual availability after command finishes
            post = self.status()
            if ok or (not post["needs_install"] and not post["needs_modprobe"]):
                final_msg = tr("Ready on {} (adb, scrcpy and virtual camera /dev/video10)!", plan['name'])
                if auto_start_facing:
                    if post["adb_devices"]:
                        ok_s, msg_s, s_idx = self.start(facing=auto_start_facing, size=size, device_id=device_id)
                        final_msg = msg_s
                        if ok_s and s_idx is not None and on_started:
                            on_started(s_idx)
                    else:
                        final_msg = tr("Virtual camera ready on {}! Connect an Android device with USB debugging enabled and click Start USB camera.", plan['name'])
                with self._install_lock:
                    self._install_state = "done"
                    self._install_msg = final_msg
            else:
                tail = err_detail.splitlines()[-1] if err_detail else tr("Installation failed")
                with self._install_lock:
                    self._install_state = "error"
                    self._install_msg = tail[:180]

        self._install_thread = threading.Thread(target=_worker, daemon=True)
        self._install_thread.start()
        return True, tr("{}...", action_lbl)

    def start(self, facing: str = "front", size: str = "1280x720", device_id: str = "") -> tuple[bool, str, int | None]:
        with self._process_lock:
            return self._start(facing, size, device_id)

    def _start(self, facing: str, size: str, device_id: str) -> tuple[bool, str, int | None]:
        st = self.status()
        if not st["supported_os"]:
            return False, tr("Option C (scrcpy over USB) requires Linux."), None
        if st["needs_install"]:
            cmd_hint = st["distro"].get("display_install_cmd") or "scrcpy + adb + v4l2loopback"
            return False, tr("Missing packages ({}). Click Install packages or run: {}", st['distro']['name'], cmd_hint), None
        if st["needs_modprobe"]:
            return False, tr("v4l2loopback is not loaded. Click Load virtual camera or run: sudo {}", _MODPROBE_LOOPBACK_CMD), None
        if not st["adb_devices"]:
            return False, tr("No Android phone detected. Enable USB debugging and approve the connection on your phone."), None

        devices = st["adb_devices"]
        if not device_id:
            if len(devices) != 1:
                return False, tr("Choose an Android phone before starting the USB camera."), None
            device_id = devices[0]["id"]
        if not any(device["id"] == device_id for device in devices):
            return False, tr("Selected phone disconnected. Choose another phone."), None
        with self._device_lock:
            serial = next(key for key, value in self._serials.items() if value == device_id)

        self._stop()
        sink = st["sinks"][0]
        sink_path = sink["path"]
        sink_idx = int(sink["index"])
        face_arg = "back" if facing == "back" else "front"

        scrcpy_bin, _ = self._find_scrcpy()
        cmd = [
            scrcpy_bin or shutil.which("scrcpy") or "scrcpy",
            f"--serial={serial}",
            "--video-source=camera",
            f"--camera-facing={face_arg}",
            f"--camera-size={size}",
            "--no-audio",
            "--no-playback",
            "--no-window",
            f"--v4l2-sink={sink_path}",
        ]
        try:
            self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            time.sleep(1.2)
            if self._proc.poll() is not None:
                err = (self._proc.stderr.read() if self._proc.stderr else "").strip().splitlines()
                msg = err[-1] if err else tr("scrcpy exited unexpectedly")
                with self._device_lock:
                    for known_serial in self._serials:
                        msg = msg.replace(known_serial, "Android")
                self._proc = None
                return False, tr("Could not start the scrcpy camera: {}", msg), None
            self._active_device_id = device_id
            self._active_sink = sink_path
            self._active_index = sink_idx
            return True, tr("Android USB camera ({}) connected via {}", face_arg, sink_path), sink_idx
        except Exception as e:
            self._proc = None
            return False, tr("Failed to start scrcpy: {}", e), None

    def stop(self):
        with self._process_lock:
            self._stop()

    def _stop(self):
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
            self._active_device_id = ""
            self._active_sink = None
            self._active_index = None
