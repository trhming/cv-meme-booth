"""Offline, isolated CPU and latency measurements. No camera or output device."""
import argparse
import tempfile
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from meme_filter.detector import DetectionResult, FrameSignals, MemeDetector
from meme_filter.renderer import MemeRenderer
from meme_filter.web_server import WebStreamServer


def measure(label, operation, seconds):
    for _ in range(3):
        operation()
    samples = []
    start_cpu = time.process_time()
    end = time.perf_counter() + seconds
    while True:
        start = time.perf_counter()
        operation()
        stop = time.perf_counter()
        samples.append((stop - start) * 1000)
        if stop >= end and len(samples) >= 10:
            break
    cpu = (time.process_time() - start_cpu) * 1000 / len(samples)
    median, tail = np.percentile(samples, [50, 95])
    print(f"{label:24} {len(samples):7} {median:9.3f} {tail:9.3f} {cpu:10.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=0.6, help="Minimum seconds per stage")
    parser.add_argument("--opencv-threads", type=int, default=1, help="OpenCV threads (default: 1, 0 = library default)")
    args = parser.parse_args()
    if args.opencv_threads < 0:
        parser.error("--opencv-threads must be non-negative")
    if args.opencv_threads:
        cv2.setNumThreads(args.opencv_threads)
    print(f"OpenCV threads: {cv2.getNumThreads()}")
    if not np.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be positive and finite")

    frame = np.random.default_rng(42).integers(256, size=(720, 1280, 3), dtype=np.uint8)
    frame.flags.writeable = False
    renderer = MemeRenderer()
    active = next(k for k in renderer.images if not renderer.is_animated(k))
    result = DetectionResult(active, active, 1.0, "", FrameSignals())
    print(f"Synthetic 1280x720 BGR, static meme {active}, isolated stages, milliseconds per call")
    print(f"{'Stage':24} {'Calls':>7} {'p50':>9} {'p95':>9} {'CPU mean':>10}")

    def bench(label, operation):
        measure(label, operation, args.seconds)

    bench("Frame copy", frame.copy)
    for layout in ("overlay", "split", "takeover"):
        bench("VCam " + layout, lambda: renderer.render_virtual_cam(frame, result, layout, unmirror_cam=True))
    bench("Desktop split", lambda: renderer.render(frame, result, "split"))
    web = WebStreamServer("127.0.0.1", 0, lambda *_: {})
    web._mjpeg_clients = 1
    bench("Web JPEG", lambda: web.update_cam_frame(frame))

    with tempfile.TemporaryDirectory() as folder:
        detector = MemeDetector(profile_path=Path(folder) / "profile.json", backend="cpu")
        try:
            def prepare():
                small = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
                return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))

            bench("MediaPipe input", prepare)
            image = prepare()
            for name in ("face", "hand", "pose"):
                model = getattr(detector, name + "_landmarker")
                tick = 0

                def detect():
                    nonlocal tick
                    tick += 1
                    model.detect_for_video(image, tick * 1000 // 15)

                bench("MediaPipe " + name, detect)

            obj = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
            bench("YOLO incl. processing", lambda: detector.cup_detector.detect_objects(obj))
            fx = detector.face_expr_analyzer
            sessions = detector.backend._cpu_sessions
            for label, session in (
                ("YOLO", sessions[detector.cup_detector.model_path.name]),
                ("HaGRID", detector.hand_gesture_clf.session),
                ("EmotiEffLib", sessions.get(fx._emo_name)),
                ("AU encoder", sessions.get(fx._encoder_name)),
                ("AU intensity", fx._au_int),
                ("AU presence", fx._au_pre),
                ("Tongue", sessions.get(fx._tongue_name)),
            ):
                if session is None:
                    print(f"{label}: unavailable")
                    continue
                inp = session.get_inputs()[0]
                shape = [n if isinstance(n, int) and n > 0 else 1 for n in inp.shape]
                feed = {inp.name: np.zeros(shape, np.float32)}
                bench(label + " ONNX", lambda: session.run(None, feed))
        finally:
            detector.close()


if __name__ == "__main__":
    main()
