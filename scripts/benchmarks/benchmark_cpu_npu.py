"""Offline Windows benchmark of CPU, the NPU overlay and guarded hand and pose offload."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
WORK = ROOT / ".venv" / "landmark-trials"


def frame_for(name):
    import cv2
    image = cv2.imread(str(ROOT / "packs/classic/assets" / name))
    if image is None:
        raise FileNotFoundError(name)
    h, w = image.shape[:2]
    scale = min(1280/w, 720/h)
    image = cv2.resize(image, (round(w*scale), round(h*scale)))
    h, w = image.shape[:2]
    x, y = (1280-w)//2, (720-h)//2
    return cv2.copyMakeBorder(image, y, 720-h-y, x, 1280-w-x, cv2.BORDER_CONSTANT)


def attach_trial(det, candidate):
    from meme_filter.gpu_landmarks import LandmarkPipeline
    from meme_filter import npu
    from meme_filter.guarded_hands import CpuHands, GuardedHands

    backend = det.backend
    name = "hand_landmarks_detector.onnx"
    source = npu.model_path(det.models_dir, name)
    report = json.loads((WORK / (candidate.stem + ".guard.json")).read_text())
    if (report["sha256"] != hashlib.sha256(candidate.read_bytes()).hexdigest()
            or any(r["mismatches"] for r in report["validation"].values())):
        raise ValueError("Run guard on this candidate before benchmarking")
    worker = backend._npu_worker
    info = worker.inspect_model(source, timeout=180, trial=candidate)
    if info["provider"] != npu.VITIS or info["rejection"]:
        raise RuntimeError(f"Worker rejected trial: {info}")

    adapter = GuardedHands(CpuHands(det.models_dir), worker)
    backend._npu_pipeline = LandmarkPipeline(adapter, det.models_dir, ("hand",))
    return adapter


def cpu_time(*workers):
    seconds = time.process_time()
    for worker in workers:
        if worker is None:
            continue
        times = [ctypes.c_ulonglong() for _ in range(4)]
        handle = ctypes.c_void_p(int(worker._process._handle))
        if not ctypes.windll.kernel32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
            raise ctypes.WinError()
        seconds += (times[2].value + times[3].value) * 1e-7
    return seconds


def drain(det):
    for future in (det._bg_cup_fut, det._bg_fx_fut, det._bg_fx_p2_fut):
        if future is not None:
            future.result(timeout=10)


def run(args, profile):
    import numpy as np
    from meme_filter.detector import MemeDetector

    from contextlib import ExitStack
    from unittest.mock import patch
    from meme_filter import npu

    # Compare the original overlay without removing the installed model.
    baseline = args.mode in ("overlay", "hands")
    with ExitStack() as stack:
        if baseline:
            stack.enter_context(patch("meme_filter.onnx_utils.tuned_hand_ready", return_value=False))
        if args.mode != "pose":
            stack.enter_context(patch("meme_filter.onnx_utils.tuned_pose_ready", return_value=False))
        det = MemeDetector(profile_path=profile, backend="cpu", npu=args.mode != "cpu", pack_id="classic")
    try:
        backend = det.backend
        worker = backend._npu_worker
        aux_worker = backend._aux_worker
        expected = {"libreface_au_encoder.onnx", "yolo11n.onnx"} if args.mode != "cpu" else set()
        if args.mode != "cpu" and npu.LENS in backend.npu_models:
            expected.add(npu.LENS)
        if args.mode in ("parallel", "pose"):
            expected.add(npu.TUNED_HAND)
        pose = None
        if args.mode == "pose":
            expected.add(npu.TUNED_POSE)
        if set(backend._npu_inputs) != expected or backend.active != "cpu":
            raise RuntimeError(f"Unexpected routing: {backend._npu_inputs}")
        if args.mode == "pose":
            pose = backend.parallel_pose.worker
        adapter = attach_trial(det, args.candidate) if args.mode == "hands" else None
        if args.mode in ("parallel", "pose"):
            adapter = backend.parallel_hands.worker
        counts = Counter()
        original = backend.run

        def counted(name, outputs, feed):
            counts[name] += 1
            return original(name, outputs, feed)

        backend.run = counted
        cases = [(fps, scene) for fps in (30, 15) for scene in ("the_rock_eyebrow.png", "roll_safe.jpg")]
        if args.uncapped:
            cases = [(0, scene) for scene in ("the_rock_eyebrow.png", "roll_safe.jpg", "absolute_cinema.jpg", "wakanda_forever.jpg")]
        rows = []
        for fps, scene in (reversed(cases) if args.reverse else cases):
            frame = frame_for(scene)
            det.reset_temporal_state()
            for _ in range(15):
                det.process_frame(frame)
                time.sleep(.01)
            drain(det)
            counts.clear()
            if adapter:
                adapter.calls = adapter.retries = 0
            if pose:
                pose.calls = pose.retries = 0
            poses = 0
            labels = Counter()
            hands = Counter()
            latencies = []
            faces = 0
            n = args.seconds * (fps or 30)
            start_cpu = cpu_time(worker, aux_worker)
            start = time.perf_counter()
            for i in range(n):
                delay = start + i/fps - time.perf_counter() if fps else 0
                if delay > 0:
                    time.sleep(delay)
                t = time.perf_counter()
                out = det.process_frame(frame)
                latencies.append((time.perf_counter()-t)*1000)
                hands[str(len(out.signals.hands))] += 1
                labels[str(out.raw_meme_id)] += 1
                poses += int(out.signals.pose is not None)
                faces += int(out.signals.face is not None)
            drain(det)
            if fps:
                time.sleep(max(0, start + n/fps - time.perf_counter()))
            elapsed = time.perf_counter()-start
            consumed = cpu_time(worker, aux_worker)-start_cpu
            if (backend._npu_worker is not worker or set(backend._npu_inputs) != expected
                    or backend._aux_worker is not aux_worker or (pose and pose.failures)
                    or (adapter and (adapter.failures or (args.mode == "hands" and not backend._npu_pipeline)))):
                raise RuntimeError("Backend changed while benchmarking")
            row = dict(mode=args.mode, opencv_threads=args.opencv_threads,
                       separate_yolo="yolo11n.onnx" in backend._aux_models, fps=fps, scene=scene, frames=n, actual_fps=n/elapsed,
                       cpu_ms=1000*consumed/n, cpu_pct=100*consumed/elapsed/os.cpu_count(),
                       p50_ms=float(np.median(latencies)), p95_ms=float(np.percentile(latencies,95)),
                       hands=hands, faces=faces, poses=poses, labels=labels, models=dict(counts),
                       npu_pose=pose.calls if pose else 0, pose_retries=pose.retries if pose else 0,
                       npu_hands=adapter.calls if adapter else 0, retries=adapter.retries if adapter else 0)
            rows.append(row)
            print(json.dumps(row), flush=True)
        return rows
    finally:
        det.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cpu", "overlay", "hands", "parallel", "pose"))
    parser.add_argument("--opencv-threads", type=int, default=1, help="OpenCV threads (default: 1, 0 = library default)")
    parser.add_argument("--uncapped", action="store_true", help="Run 30 frames per second of requested work without pacing")
    parser.add_argument("--seconds", type=int, default=3)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("This benchmark requires Windows")
    if args.seconds < 1 or (args.mode == "hands" and not args.candidate):
        parser.error("Use a positive duration and supply --candidate for hands")
    if args.opencv_threads < 0:
        parser.error("--opencv-threads must be non-negative")
    if args.opencv_threads:
        import cv2
        cv2.setNumThreads(args.opencv_threads)
    WORK.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        rows = run(args, Path(tmp)/"profile.json")
    path = WORK / ("integrated-" + args.mode + ("-uncapped" if args.uncapped else "") + ("-reverse" if args.reverse else "") + ".json")
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
