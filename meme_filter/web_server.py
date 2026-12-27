"""Multi-Pack Web Studio HTTP Server: serves HD /cam.mjpg, SSE /events, /api/packs, /api/catalog, and pack assets."""

from __future__ import annotations

import json
import mimetypes
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from meme_filter.i18n import browser_script
from meme_filter.updates import check_for_updates
from meme_filter.pack_engine import list_packs, load_pack


mimetypes.add_type("image/webp", ".webp")
mimetypes.add_type("video/mp4", ".mp4")
mimetypes.add_type("video/webm", ".webm")
mimetypes.add_type("audio/mpeg", ".mp3")
mimetypes.add_type("audio/wav", ".wav")
mimetypes.add_type("audio/ogg", ".ogg")


class WebStreamServer:
    """Serves Multi-Pack Meme Booth Web Studio UI + clean HD MJPEG camera + 20Hz SSE state stream."""

    def __init__(
        self,
        host: str,
        port: int,
        control_handler: Callable[[str, str], dict],
        base_dir: Path | str | None = None,
        catalog: list[dict] | None = None,
        cameras_provider: Callable[[], dict[str, Any]] | None = None,
        packs_provider: Callable[[], list[dict[str, Any]]] | None = None,
        virtual_cam_provider: Callable[[], dict[str, Any]] | None = None,
    ):
        self.host = host
        self.port = port
        self._control_handler = control_handler
        self._cameras_provider = cameras_provider
        self._packs_provider = packs_provider
        self._virtual_cam_provider = virtual_cam_provider
        self.base_dir = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent.parent
        self.web_dir = self.base_dir / "web"
        self.packs_dir = (self.base_dir / "packs").resolve()
        self.memes_dir = (self.base_dir / "memes").resolve()
        self.snapshots_dir = (self.base_dir / "snapshots").resolve()
        self.catalog = catalog or []

        self._lock = threading.Lock()
        self._frame_cond = threading.Condition(self._lock)
        self._frame_seq: int = 0
        self._latest_cam_jpg: bytes | None = None
        self._latest_cam_bgr: np.ndarray | None = None
        self._latest_quality: int = 82
        self._mjpeg_clients: int = 0
        self._latest_state_json: str = "{}"
        self._running = False
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def set_catalog(self, catalog: list[dict]):
        with self._lock:
            self.catalog = list(catalog)

    def update_cam_frame(self, bgr_frame: np.ndarray, quality: int = 82):
        with self._lock:
            need_encode = self._mjpeg_clients > 0 or self._latest_cam_jpg is None
            if not need_encode:
                self._latest_cam_bgr = bgr_frame
                self._latest_quality = quality
                return
        ok, buf = cv2.imencode(".jpg", bgr_frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            raw = buf.tobytes()
            with self._frame_cond:
                self._latest_cam_jpg = raw
                self._latest_cam_bgr = None
                self._frame_seq += 1
                self._frame_cond.notify_all()

    def update_state(self, state_dict: dict[str, Any]):
        payload = json.dumps(state_dict, ensure_ascii=False)
        with self._lock:
            self._latest_state_json = payload

    def start(self):
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def _send_bytes(
                self,
                data: bytes,
                content_type: str,
                cache: str = "no-cache",
                head_only: bool = False,
                etag: str | None = None,
            ):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", cache)
                if etag:
                    self.send_header("ETag", etag)
                self.end_headers()
                if not head_only:
                    self.wfile.write(data)

            def _serve_file_under(self, root_dir: Path, rel_path: str, head_only: bool = False) -> bool:
                try:
                    target = (root_dir / rel_path).resolve()
                    target.relative_to(root_dir)
                except (ValueError, OSError):
                    return False
                if target.is_file():
                    st = target.stat()
                    etag = f'W/"{st.st_mtime_ns:x}-{st.st_size:x}"'
                    if self.headers.get("If-None-Match") == etag:
                        self.send_response(HTTPStatus.NOT_MODIFIED)
                        self.send_header("ETag", etag)
                        self.send_header("Cache-Control", "no-cache")
                        self.end_headers()
                        return True
                    mime, _ = mimetypes.guess_type(str(target))
                    self._send_bytes(
                        target.read_bytes(),
                        mime or "image/jpeg",
                        cache="no-cache",
                        head_only=head_only,
                        etag=etag,
                    )
                    return True
                return False

            def do_HEAD(self):
                parsed = urlparse(self.path)
                path = parsed.path
                if path.startswith("/packs/"):
                    rel = path[len("/packs/") :]
                    if ("/assets/" in rel or "/sfx/" in rel) and self._serve_file_under(parent.packs_dir, rel, head_only=True):
                        return
                self.send_error(HTTPStatus.NOT_FOUND)

            def do_GET(self):
                parsed = urlparse(self.path)
                path = parsed.path

                if path in ("/", "/index.html"):
                    self._send_bytes((parent.web_dir / "index.html").read_bytes(), "text/html; charset=utf-8")
                    return
                if path == "/styles.css":
                    self._send_bytes((parent.web_dir / "styles.css").read_bytes(), "text/css; charset=utf-8")
                    return
                if path == "/i18n.js":
                    self._send_bytes(browser_script(parent.web_dir), "application/javascript; charset=utf-8")
                    return
                if path == "/sfx.js":
                    sfx_path = parent.web_dir / "sfx.js"
                    if sfx_path.is_file():
                        self._send_bytes(sfx_path.read_bytes(), "application/javascript; charset=utf-8")
                        return
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                if path == "/app.js":
                    self._send_bytes((parent.web_dir / "app.js").read_bytes(), "application/javascript; charset=utf-8")
                    return
                if path == "/api/update-check":
                    data = json.dumps(check_for_updates()).encode("utf-8")
                    self._send_bytes(data, "application/json; charset=utf-8", cache="no-store")
                    return
                if path == "/api/packs":
                    packs = parent._packs_provider() if parent._packs_provider else list_packs(parent.base_dir)
                    data = json.dumps(packs, ensure_ascii=False).encode("utf-8")
                    self._send_bytes(data, "application/json; charset=utf-8")
                    return
                if path == "/api/catalog":
                    qs = parse_qs(parsed.query)
                    if "pack" in qs and qs["pack"]:
                        try:
                            cat = load_pack(qs["pack"][0], parent.base_dir).memes
                        except Exception:
                            cat = []
                    else:
                        with parent._lock:
                            cat = list(parent.catalog)
                    data = json.dumps(cat, ensure_ascii=False).encode("utf-8")
                    self._send_bytes(data, "application/json; charset=utf-8")
                    return
                if path == "/api/state":
                    with parent._lock:
                        data = parent._latest_state_json.encode("utf-8")
                    self._send_bytes(data, "application/json; charset=utf-8")
                    return
                if path == "/api/cameras":
                    cam_info = parent._cameras_provider() if parent._cameras_provider else {"local": []}
                    data = json.dumps(cam_info, ensure_ascii=False).encode("utf-8")
                    self._send_bytes(data, "application/json; charset=utf-8")
                    return
                if path == "/api/virtual_cam":
                    vc_info = parent._virtual_cam_provider() if parent._virtual_cam_provider else {"running": False, "ready": False}
                    data = json.dumps(vc_info, ensure_ascii=False).encode("utf-8")
                    self._send_bytes(data, "application/json; charset=utf-8")
                    return

                # Pack assets & optional custom soundboard clips: /packs/<pack_id>/(assets|sfx)/<filename>
                if path.startswith("/packs/"):
                    rel = path[len("/packs/") :]
                    if ("/assets/" in rel or "/sfx/" in rel) and self._serve_file_under(parent.packs_dir, rel):
                        return
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return

                # Generated snapshots & 4-cut photo strips: /snapshots/<filename>
                if path.startswith("/snapshots/"):
                    fname = path[len("/snapshots/") :]
                    if "/" not in fname and "\\" not in fname and Path(fname).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                        try:
                            target = (parent.snapshots_dir / fname).resolve()
                            target.relative_to(parent.snapshots_dir)
                        except (ValueError, OSError):
                            target = None
                        if target is not None and target.is_file():
                            mime, _ = mimetypes.guess_type(str(target))
                            self._send_bytes(target.read_bytes(), mime or "image/png", cache="no-cache")
                            return
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return

                # Backward-compatible asset routes
                if path.startswith("/memes/"):
                    fname = path[len("/memes/") :]
                    if self._serve_file_under(parent.packs_dir / "classic" / "assets", fname) or self._serve_file_under(parent.memes_dir, fname):
                        return
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                if path.startswith("/monkeys/"):
                    fname = path[len("/monkeys/") :]
                    if self._serve_file_under(parent.packs_dir / "thinking_monkey" / "assets", fname):
                        return
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return

                # Real-time Server-Sent Events (20Hz telemetry & active meme updates)
                if path == "/events":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    try:
                        while parent._running:
                            with parent._lock:
                                payload = parent._latest_state_json
                            msg = f"data: {payload}\n\n".encode("utf-8")
                            self.wfile.write(msg)
                            self.wfile.flush()
                            time.sleep(0.05)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                    return

                # Crisp HD raw webcam MJPEG stream (event-driven wake-up: zero sleep cap, full 30-60 FPS!)
                if path in ("/cam.mjpg", "/stream.mjpg"):
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Age", "0")
                    self.send_header("Cache-Control", "no-cache, private")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                    self.end_headers()
                    last_seq = -1
                    sent_count = 0
                    with parent._lock:
                        parent._mjpeg_clients += 1
                        pending_bgr = parent._latest_cam_bgr
                        pending_q = parent._latest_quality
                        parent._latest_cam_bgr = None
                    if pending_bgr is not None:
                        ok, buf = cv2.imencode(".jpg", pending_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), pending_q])
                        if ok:
                            with parent._frame_cond:
                                parent._latest_cam_jpg = buf.tobytes()
                                parent._frame_seq += 1
                                parent._frame_cond.notify_all()
                    try:
                        # Leading boundary; trailing `\r\n--FRAME\r\n` closes each MIME part cleanly.
                        self.wfile.write(b"--FRAME\r\n")
                        while parent._running:
                            with parent._frame_cond:
                                if parent._frame_seq == last_seq:
                                    parent._frame_cond.wait(timeout=0.15 if sent_count == 1 else 0.5)
                                if not parent._running:
                                    break
                                if parent._latest_cam_jpg is None:
                                    continue
                                if parent._frame_seq == last_seq and sent_count != 1:
                                    continue
                                jpg = parent._latest_cam_jpg
                                last_seq = parent._frame_seq
                            self.wfile.write(b"Content-Type: image/jpeg\r\n")
                            self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                            self.wfile.write(jpg)
                            self.wfile.write(b"\r\n--FRAME\r\n")
                            self.wfile.flush()
                            sent_count += 1
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                    finally:
                        with parent._lock:
                            parent._mjpeg_clients = max(0, parent._mjpeg_clients - 1)
                    return

                self.send_error(HTTPStatus.NOT_FOUND)

            def _valid_control_source(self) -> bool:
                # Compare against the socket, not just a caller-supplied Host header.
                local, port = self.connection.getsockname()[:2]
                names = {local, parent.host.lower()} - {""}
                if local == "127.0.0.1":
                    names.add("localhost")
                hosts = {f"{name}:{port}" for name in names}
                if port == 80:
                    hosts.update(names)
                host = self.headers.get("Host", "").lower()
                if len(self.headers.get_all("Host", [])) != 1 or host not in hosts:
                    return False
                origins = self.headers.get_all("Origin", [])
                sites = self.headers.get_all("Sec-Fetch-Site", [])
                if sites and sites != ["same-origin"]:
                    return False
                # Non-browser JSON clients may omit both browser headers.
                if not origins:
                    return not sites
                return len(origins) == 1 and origins[0].lower() == f"http://{host}"

            def do_POST(self):
                if self.path != "/control":
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                if not self._valid_control_source():
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return
                if (len(self.headers.get_all("Content-Type", [])) != 1
                        or self.headers.get_content_type() != "application/json"):
                    self.send_error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
                    return
                lengths = self.headers.get_all("Content-Length", [])
                if ("Transfer-Encoding" in self.headers or len(lengths) != 1
                        or not lengths[0].isascii() or not lengths[0].isdigit()):
                    self.send_error(HTTPStatus.BAD_REQUEST)
                    return
                if len(lengths[0]) > 5 or int(lengths[0]) > 65536:
                    self.send_error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                    return
                length = int(lengths[0])
                raw = self.rfile.read(length)
                try:
                    payload = json.loads(raw.decode("utf-8"))
                    if not isinstance(payload, dict) or not isinstance(payload.get("key"), str):
                        raise ValueError("Invalid control")
                except (ValueError, RecursionError):
                    self.send_error(HTTPStatus.BAD_REQUEST)
                    return
                try:
                    resp = parent._control_handler(payload["key"], str(payload.get("value", "")))
                except Exception as e:
                    resp = {"error": str(e)}
                out = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                self._send_bytes(out, "application/json; charset=utf-8")

        self._running = True
        srv = ThreadingHTTPServer((self.host, self.port), Handler)
        srv.daemon_threads = True
        self._server = srv
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        with self._frame_cond:
            self._frame_cond.notify_all()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
