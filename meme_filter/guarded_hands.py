"""CPU palm detection with a verified AMD NPU landmark model and CPU retries."""
from __future__ import annotations

import logging

from meme_filter import npu

log = logging.getLogger(__name__)


class CpuHands:
    def __init__(self, models):
        import onnxruntime as ort
        from meme_filter.onnx_utils import make_onnx_session_options

        self.sessions = {
            name: ort.InferenceSession(str(npu.model_path(models, name)),
                                       sess_options=make_onnx_session_options(1),
                                       providers=["CPUExecutionProvider"])
            for name in npu.LANDMARK_GROUPS["hand"]
        }

    def run(self, name, outputs, feed):
        return self.sessions[name].run(outputs, feed)


class SharedHandWorker:
    """Keep CPU work outside the NPU lock. Each worker has a single IPC buffer."""

    def __init__(self, backend, worker):
        self.backend = backend
        self.worker = worker

    def run(self, name, outputs, feed):
        with self.backend._npu_lock:
            if self.backend._npu_worker is not self.worker or self.backend.requested != "cpu":
                raise RuntimeError("Hand backend changed")
            return self.worker.run(npu.TUNED_HAND, outputs, feed)


class GuardedHands:
    """Route uncertain hand predictions to the fallback engine on the identical crop."""

    def __init__(self, fallback, accelerator):
        import numpy as np

        self.low, self.high = map(float, np.float32([.50, .60]))
        self.left, self.right = map(float, np.float32([.425, .575]))
        self.last_prediction = None
        self.fallback = fallback
        self.accelerator = accelerator
        self.calls = self.retries = self.failures = 0

    def run(self, name, outputs, feed):
        if name == "hand_landmarks_detector.onnx" and self.accelerator is not None:
            self.calls += 1
            try:
                prediction = self.accelerator.run(name, outputs, feed)
                if prediction[0].shape != (65,):
                    raise ValueError("Invalid hand output shape")
                presence, side = map(float, prediction[0][63:65])
                if not (0 <= presence <= 1 and 0 <= side <= 1):
                    raise ValueError("Invalid hand probabilities")
                self.last_prediction = prediction[0]
                if presence < self.low or (presence > self.high and not self.left <= side <= self.right):
                    return prediction
                self.retries += 1
            except Exception as exc:
                log.warning("NPU hand inference failed. Retrying on the base engine: %s", exc)
                self.accelerator = None
                self.failures += 1
        return self.fallback.run(name, outputs, feed)
