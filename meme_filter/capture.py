"""Pose hold timing and snapshot storage."""

import math
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from meme_filter.detector import DetectionResult
from meme_filter.i18n import tr
from meme_filter.photobooth_strip import StripShot, compose_four_cut_strip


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


class SnapshotStore:
    def __init__(self, directory: Path, state: dict, renderer, set_toast):
        self.directory = directory
        self.state = state
        self.renderer = renderer
        self.set_toast = set_toast

    def _write(self, path: Path, image: np.ndarray, params: list[int]) -> bool:
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            return cv2.imwrite(str(path), image, params)
        except (OSError, cv2.error):
            return False

    def save_photo_strip(self, shots: list[StripShot]) -> str:
        strip_bgr = compose_four_cut_strip(
            shots=shots,
            pack_name=self.renderer.pack.name,
            brand_name=self.renderer.pack.brand_name,
            font_mgr=self.renderer.fonts,
        )
        fname = self.directory / f"strip_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        saved = self._write(fname, strip_bgr, [])
        if saved:
            url = f"/snapshots/{fname.name}"
            self.state["latest_strip_url"] = url
            self.state["latest_strip_name"] = fname.name
            self.set_toast(tr("4-cut photo strip saved: snapshots/{}", fname.name), 4.5)
            return url
        self.set_toast(tr("Could not save the 4-cut strip to snapshots/"), 4.0)
        return ""

    def save_snapshot(self, image: np.ndarray):
        fname = self.directory / f"meme_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
        saved = self._write(fname, image, [cv2.IMWRITE_JPEG_QUALITY, 94])
        self.state["photo_saved"] = saved
        self.state["photo_notice_until"] = time.monotonic() + 1.5
        self.set_toast(tr("Snapshot saved: snapshots/{}", fname.name) if saved else tr("Could not save the photo to snapshots/"))
