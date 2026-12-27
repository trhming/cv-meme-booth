"""Latest-frame inference worker and detection rate control."""

import threading
import time

import numpy as np

from meme_filter.detector import DetectionResult, FrameSignals, MemeDetector
from meme_filter.i18n import tr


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
        # A pack switch resets the worker while holding this same lock.
        self.det_lock = threading.RLock()
        self._generation = 0
        self._pending: tuple[np.ndarray, float, int] | None = None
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
            self._pending = (frame_bgr, now, self._generation)
            self._cond.notify()

    def latest(self) -> tuple[DetectionResult, int, np.ndarray | None, float]:
        with self._lock:
            return self._latest_result, self._result_seq, self._result_frame, self._result_time

    def reset(self, pack_id: str | None = None) -> None:
        # Always take det_lock before _lock when both are needed.
        with self.det_lock:
            self.detector.reset_temporal_state()
            with self._lock:
                self._generation += 1
                self._pending = None
                self._latest_result = DetectionResult(
                    active_meme_id=None,
                    raw_meme_id=None,
                    confidence=0.0,
                    reason=tr("Waiting for a pose..."),
                    signals=FrameSignals(),
                    pack_id=pack_id or self.detector.pack_id,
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
            self._process(*item)

    def _process(self, frame_bgr: np.ndarray, ts: float, generation: int) -> None:
        with self.det_lock:
            # Reset may have run after dequeue. Never feed stale frames to the smoother.
            if generation != self._generation:
                return
            try:
                res = self.detector.process_frame(frame_bgr, now=ts)
            except Exception:
                return
            # Publish before releasing det_lock so reset cannot be overwritten.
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
