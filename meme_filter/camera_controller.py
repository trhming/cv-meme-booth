"""Camera ownership and source changes on the capture thread."""

import time

import cv2

from meme_filter.camera_sources import open_local_camera, open_url_camera
from meme_filter.i18n import tr


class CameraController:
    def __init__(self, cap: cv2.VideoCapture):
        self.cap: cv2.VideoCapture | None = cap
        self.managed_usb_index: int | None = None

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.managed_usb_index = None

    def switch(self, source: str, state: dict, usb_index: int | None) -> str:
        """Keep the current stream and metadata until the replacement opens."""
        index = None
        managed = None
        is_usb = False
        if source == "phone_web":
            candidate = None
            label = tr("Phone · Web QR")
            message = tr("Switched to phone camera. Scan the QR code and start streaming on your phone.")
        elif source.startswith("local:") and source[6:].isascii() and source[6:].isdigit():
            index = int(source[6:])
            entry = next((c for c in state["local_cameras"] if c["id"] == source), None)
            managed = index if index == usb_index else None
            is_usb = managed is not None or bool(entry and "android usb" in entry.get("name", "").lower())
            label = "Android USB" if is_usb else f"Cam {index}"
            message = tr("Switched to {}", entry["name"] if entry else label)
            # Many drivers allow only one handle per physical camera.
            if index == state["local_index"] and self.cap is not None:
                candidate = self.cap
            else:
                candidate = open_local_camera(index, *state["local_res"])
        elif source.startswith("url:"):
            url = source[4:]
            label = "IP Camera"
            message = tr("Connected to IP camera: {}", url)
            candidate = open_url_camera(url)
        else:
            raise ValueError(source)

        previous = self.cap
        self.cap = candidate
        self.managed_usb_index = managed
        state.update(source_id=source, source_label=label, local_index=index, is_android_usb=is_usb)
        if previous is not None and previous is not candidate:
            try:
                previous.release()
            except cv2.error:
                # The replacement is already active.
                pass
        return message

    def read(self, android_usb):
        cap = self.cap
        if cap is None:
            return None
        if self.managed_usb_index is not None and cap.getBackendName() == "V4L2":
            # Avoid blocking on a loopback reader after its producer exits.
            try:
                ready, _ = cv2.VideoCapture.waitAny([cap], 100_000_000)
                if not ready:
                    return None
                ok, frame = cap.retrieve()
            except cv2.error:
                if android_usb.disconnected(self.managed_usb_index):
                    return None
                ok, frame = cap.read()
        else:
            ok, frame = cap.read()
        return frame if ok else None

    def change_resolution(self, index: int, requested: tuple[int, int], fallback: tuple[int, int]):
        """Reopen the same local device, reverting to its prior size on failure."""
        self.cap.release()
        self.cap = None
        time.sleep(0.06)
        try:
            self.cap = open_local_camera(index, *requested)
        except (RuntimeError, cv2.error):
            self.cap = open_local_camera(index, *fallback)
            size = fallback
            changed = False
        else:
            ok, frame = self.cap.read()
            if ok and frame is not None:
                return frame.shape[1], frame.shape[0], True
            size = requested
            changed = True
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or size[0]
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or size[1]
        return width, height, changed
