"""CPU detectors with verified AMD NPU hand and pose landmarks and CPU retries."""
from __future__ import annotations

import logging
import os

from meme_filter import npu

log = logging.getLogger(__name__)


class CpuLandmarks:

    def __init__(self, models):
        import onnxruntime as ort
        from meme_filter.onnx_utils import make_onnx_session_options

        self.sessions = {
            name: ort.InferenceSession(str(npu.model_path(models, name)),
                                       sess_options=make_onnx_session_options(1),
                                       providers=["CPUExecutionProvider"])
            for name in npu.LANDMARK_GROUPS[self.group]
        }

    def run(self, name, outputs, feed):
        return self.sessions[name].run(outputs, feed)


class CpuHands(CpuLandmarks):
    group = "hand"
    PALM = "hand_detector.onnx"

    def __init__(self, models):
        super().__init__(models)
        self.palm_request = None
        if os.environ.get("MEME_BOOTH_OPENVINO_PALM") == "0":
            return
        try:
            import openvino as ov

            model = ov.Core().compile_model(str(npu.model_path(models, self.PALM)), "CPU", {
                "INFERENCE_PRECISION_HINT": "f32",
                "INFERENCE_NUM_THREADS": 1,
                "NUM_STREAMS": 1,
                "ENABLE_CPU_PINNING": False,
            })
            self._palm_shape = tuple(self.sessions[self.PALM].get_outputs()[0].shape)
            self.palm_request = model.create_infer_request()
            log.info("Palm detection uses OpenVINO CPU FP32")
        except Exception as exc:
            log.warning("OpenVINO palm setup unavailable. Using ONNX Runtime: %s", exc)

    def run(self, name, outputs, feed):
        if name == self.PALM and self.palm_request is not None:
            import numpy as np

            try:
                result = self.palm_request.infer([feed["input"]], share_inputs=True)[0]
                if (result.shape != self._palm_shape or result.dtype != np.float32
                        or not np.isfinite(result).all()):
                    raise ValueError("Invalid OpenVINO palm output")
                return [result]
            except Exception as exc:
                # Keep the tracker and NPU landmarks alive, retry this exact frame once.
                self.palm_request = None
                log.warning("Palm detection switched to ONNX Runtime: %s", exc)
        return super().run(name, outputs, feed)


class SharedLandmarkWorker:
    """Keep CPU work outside the NPU lock. Each worker has a single IPC buffer."""

    def __init__(self, backend, worker, model=npu.TUNED_HAND):
        self.model = model
        self.backend = backend
        self.worker = worker

    def run(self, name, outputs, feed):
        with self.backend._npu_lock:
            if self.backend._npu_worker is not self.worker or self.backend.requested != "cpu":
                raise RuntimeError("Landmark backend changed")
            if self.model == npu.TUNED_POSE:
                return self.worker.run(self.model, outputs, feed, compact_pose=True)
            return self.worker.run(self.model, outputs, feed)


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


class CpuPose(CpuLandmarks):
    group = "pose"


class GuardedPose:
    """Run the pose detector on CPU and retry uncertain landmarks on the same crop."""

    def __init__(self, fallback, accelerator):
        import numpy as np

        from meme_filter.gpu_landmarks import POSE_COMPACT_SIZE, POSE_FULL_SIZE

        # Qualification compares full tensors. Only the live worker refines before IPC.
        self.output_size = POSE_COMPACT_SIZE if isinstance(accelerator, SharedLandmarkWorker) else POSE_FULL_SIZE
        self.low, self.high = map(float, np.float32([.30, .70]))
        self.fallback = fallback
        self.accelerator = accelerator
        self.last_prediction = None
        self.calls = self.retries = self.failures = 0

    def run(self, name, outputs, feed):
        import numpy as np

        if name == "pose_landmarks_detector.onnx" and self.accelerator is not None:
            self.calls += 1
            try:
                prediction = self.accelerator.run(name, outputs, feed)
                raw, = prediction
                if raw.shape != (self.output_size,) or not np.isfinite(raw).all():
                    raise ValueError("Invalid pose output")
                presence = float(raw[195])
                if not 0 <= presence <= 1:
                    raise ValueError("Invalid pose probability")
                self.last_prediction = raw
                # Extreme depth can drift even with very high pose confidence.
                # The first 33 landmarks store z in units of the 256px input crop.
                extreme_depth = np.max(np.abs(raw[2:165:5])) >= 0.75 * 256
                if not extreme_depth and not self.low <= presence <= self.high:
                    return prediction
                self.retries += 1
            except Exception as exc:
                log.warning("NPU pose inference failed. Retrying on CPU: %s", exc)
                self.accelerator = None
                self.failures += 1
        return self.fallback.run(name, outputs, feed)
