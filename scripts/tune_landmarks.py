"""Offline AdaRound trials and explicit installation of locally verified landmark models."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meme_filter import npu
from meme_filter.guarded_hands import CpuHands, CpuPose, GuardedHands, GuardedPose

WORK = ROOT / ".venv" / "landmark-trials"


def samples(source, validation):
    import numpy as np
    import onnxruntime as ort

    inp = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"]).get_inputs()[0]
    feeds = npu._samples(source, inp.name, inp.shape, validation=validation)
    return np.stack([feed[inp.name] for feed in feeds])


def augment(samples):
    import cv2
    import numpy as np

    rng = np.random.default_rng(42)
    extra = []
    for sample in samples:
        h, w = sample.shape[1:3]
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-12, 12), rng.uniform(.9, 1.1))
        matrix[:, 2] += rng.uniform(-5, 5, 2)
        crop = cv2.warpAffine(sample[0], matrix, (w, h))
        extra.append(np.clip(crop * float(rng.uniform(.8, 1.2)), 0, 1)[None])
    return np.concatenate((samples, np.stack(extra)))


def stress(samples):
    import cv2
    import numpy as np

    variants = [np.clip(samples * scale, 0, 1) for scale in (.9, 1.1)]
    for dx, dy in ((3, 0), (-3, 0), (0, 3), (0, -3)):
        transform = np.float32([[1, 0, dx], [0, 1, dy]])
        variants.append(np.stack([
            cv2.warpAffine(v[0], transform, (v.shape[2], v.shape[1]))[None] for v in samples
        ]))
    return np.concatenate(variants)


def train(source, args):
    # Keep Quark's older ONNX Runtime in this training process only.
    sys.path[:0] = [str(path.resolve()) for path in args.quark_dir]
    import torch
    import numpy as np
    import onnx
    import quark.onnx as q
    from quark.onnx.quantization.config.config import Config
    from quark.onnx.quantization.config.custom_config import A16W8_ADAROUND_CONFIG

    torch.set_num_threads(2)
    data = np.load(WORK / (source.stem + "-train.npy"))
    data = np.concatenate((data, np.flip(data, axis=3)))
    if not args.no_augment:
        data = augment(data)

    model = onnx.load(str(source))
    if model.opset_import[0].version == 12:
        model = onnx.version_converter.convert_version(model, 13)
    weights = {t.name: t.dims for t in model.graph.initializer}
    for i, node in enumerate(model.graph.node):
        if not node.name:
            node.name = f"{node.op_type}_{i}"
        # ONNX infers these dimensions, but Quark 0.10 skips tuning without them.
        if node.op_type == "Conv" and not any(a.name == "kernel_shape" for a in node.attribute):
            shape = list(weights[node.input[1]][2:])
            node.attribute.append(onnx.helper.make_attribute("kernel_shape", shape))

    class Reader(q.CalibrationDataReader):
        def __init__(self):
            self.rewind()

        def rewind(self):
            self.iterator = iter(data)

        def get_next(self):
            sample = next(self.iterator, None)
            return None if sample is None else {model.graph.input[0].name: sample}

        def __len__(self):
            return len(data)

    config = copy.deepcopy(A16W8_ADAROUND_CONFIG)
    config.per_channel = True
    config.quant_format = q.QuantFormat.QDQ
    config.activation_type = q.QuantType.QUInt16
    config.extra_options["ActivationSymmetric"] = False
    config.extra_options["FastFinetune"]["NumIterations"] = args.iterations
    config.op_types_to_quantize = ["Conv", "Clip", "Add", "Pad", "Relu"]
    if args.cut is not None:
        if not 0 < args.cut < len(model.graph.node):
            raise ValueError("Cut must be inside the exported graph")
        config.nodes_to_exclude = [node.name for node in model.graph.node[args.cut:]]
    suffix = "flip" if args.no_augment else "aug"
    if args.cut:
        suffix += f"-cut{args.cut}"
    target = WORK / f"{source.stem}.{suffix}-{args.iterations}.onnx"
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        original = Path(tmp) / "source.onnx"
        candidate = Path(tmp) / "trial.onnx"
        onnx.save(model, str(original))
        cwd = Path.cwd()
        os.chdir(tmp)
        try:
            q.ModelQuantizer(Config(config)).quantize_model(str(original), str(candidate), Reader())
        finally:
            os.chdir(cwd)
        onnx.checker.check_model(str(candidate))
        candidate.replace(target)
    print(f"Saved {target} using {len(data)} calibration samples")


def evaluate(source, candidate):
    npu.prepare_runtime()
    import onnxruntime as ort
    from meme_filter.onnx_utils import make_onnx_session_options

    base = samples(source, True)
    cpu = ort.InferenceSession(str(source), sess_options=make_onnx_session_options(2),
                               providers=["CPUExecutionProvider"])
    opts = make_onnx_session_options(2)
    cache = npu._safe_npu_dir(npu.CACHE)
    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    provider, providers = npu.configure(ort, opts, cache, npu.trial_key(candidate))
    if provider != npu.VITIS:
        raise RuntimeError("This trial requires AMD Vitis AI")
    key = cpu.get_inputs()[0].name
    feeds = [{key: x} for x in base]
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        opts.enable_profiling = True
        opts.profile_file_prefix = str(Path(tmp) / "profile")
        session = ort.InferenceSession(str(candidate), sess_options=opts, providers=providers)
        session.disable_fallback()
        session.run(None, feeds[0])
        events = json.loads(Path(session.end_profiling()).read_text(encoding="utf-8"))

    report = {"model": source.name, "sha256": digest, "provider": provider,
              "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "cpu_nodes": sum(e.get("cat") == "Node" and e.get("args", {}).get("provider") == "CPUExecutionProvider"
                               for e in events)}
    hand = source.name.startswith("hand_")
    target = .03 if hand else .05
    for split, batch in (("original", base), ("stress", stress(base))):
        errors, similarities, mismatches = [], [], []
        for i, value in enumerate(batch):
            feed = {key: value}
            actual, = session.run(None, feed)
            reference, = cpu.run(None, feed)
            nodes, error, cosine = npu.check_results(events, provider, actual, reference,
                                                     quantized=True, measure_only=True)
            errors.append(error)
            similarities.append(cosine)
            reason = npu._landmark_mismatch(source.name, actual, reference)
            if reason:
                index = 64 if "Handedness" in reason else (63 if hand else 195)
                mismatches.append({"sample": i + 1, "reason": reason,
                                   "cpu": float(reference[index]), "trial": float(actual[index])})
        report["provider_nodes"] = nodes
        report[split] = {"samples": len(batch), "max_error": max(errors),
                         "min_cosine": min(similarities), "mismatches": mismatches,
                         "passes": not mismatches and max(errors) < target and min(similarities) >= .99}
    cpu_ms, trial_ms = npu._benchmark(cpu, session, None, feeds)
    report.update(cpu_median_p95_ms=cpu_ms, trial_median_p95_ms=trial_ms,
                  passes=report["original"]["passes"] and report["stress"]["passes"] and trial_ms[0] < cpu_ms[0])
    result = json.dumps(report, indent=2)
    (WORK / (candidate.stem + ".json")).write_text(result, encoding="utf-8")
    print(result)


def landmark_cases(crops):
    import cv2
    import numpy as np

    size = crops.shape[2]
    center = (size / 2, size / 2)
    yield "original", crops
    yield "stress", stress(crops)
    for angle in (-9, -6, -3, 3, 6, 9):
        transform = cv2.getRotationMatrix2D(center, angle, 1.)
        yield "rotation", (cv2.warpAffine(x[0], transform, (size, size))[None] for x in crops)
    def variations(seed):
        rng = np.random.default_rng(seed)
        for crop in crops:
            for _ in range(100):
                transform = cv2.getRotationMatrix2D(center, rng.uniform(-15, 15), rng.uniform(.9, 1.1))
                transform[:, 2] += rng.uniform(-6, 6, 2)
                image = cv2.warpAffine(crop[0], transform, (size, size))
                yield np.clip(image * float(rng.uniform(.8, 1.2)), 0, 1)[None]

    for label, seed in (("extended", 58302), ("new", 91831), ("holdout", 37429)):
        yield label, variations(seed)


def check_guard(source, worker):
    import numpy as np
    import onnxruntime as ort
    from meme_filter.onnx_utils import make_onnx_session_options

    cpu = ort.InferenceSession(str(source), sess_options=make_onnx_session_options(2),
                               providers=["CPUExecutionProvider"])
    report = {}
    scores = slice(195, 196) if source.name.startswith("pose_") else slice(63, 65)
    for label, cases in landmark_cases(samples(source, True)):
        row = report.setdefault(label, dict(samples=0, retries=0, raw_mismatches=0, mismatches=0,
                                            max_error=0., min_cosine=1., errors=[]))
        for crop in cases:
            feed = {"input": crop}
            reference, = cpu.run(None, feed)
            previous = worker.retries
            actual, = worker.run(source.name, None, feed)
            if worker.failures:
                raise RuntimeError("NPU failed during validation")
            row["samples"] += 1
            row["retries"] += worker.retries - previous
            raw = worker.last_prediction
            row["raw_mismatches"] += int(bool(npu._landmark_mismatch(source.name, raw, reference)))
            reason = npu._landmark_mismatch(source.name, actual, reference)
            if reason:
                row["mismatches"] += 1
                row["errors"].append(dict(sample=row["samples"], reason=reason, retried=previous != worker.retries,
                                          npu=raw[scores].tolist(), cpu=reference[scores].tolist(),
                                          final=actual[scores].tolist()))
            error = np.linalg.norm(actual - reference) / max(np.linalg.norm(reference), 1e-6)
            cosine = np.dot(actual, reference) / max(np.linalg.norm(actual) * np.linalg.norm(reference), 1e-6)
            row["max_error"] = max(row["max_error"], float(error))
            row["min_cosine"] = min(row["min_cosine"], float(cosine))
    return report


def benchmark_split(source, candidate, *, guarded=False):
    """Compare DirectML with per-model routing through two real workers on Windows."""
    from contextlib import ExitStack
    import ctypes
    import time

    import cv2
    import numpy as np
    from meme_filter.directml import DirectMLWorker
    from meme_filter.gpu_landmarks import LandmarkPipeline

    if sys.platform != "win32":
        raise RuntimeError("Split benchmark requires DirectML and AMD Vitis AI on Windows")
    if guarded and source.name != "hand_landmarks_detector.onnx":
        raise ValueError("Guarded inference is only available for hands")
    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    if not guarded:
        report = json.loads((WORK / (candidate.stem + ".json")).read_text(encoding="utf-8"))
        if (not report["passes"] or report["sha256"] != digest or report["model"] != source.name
                or report.get("source_sha256") != hashlib.sha256(source.read_bytes()).hexdigest()):
            raise ValueError("Run check first. Only passing candidates can be benchmarked.")
    kind = source.name.split("_")[0]
    detector = source.with_name(kind + "_detector.onnx")
    frames = []
    for name in npu.VALIDATION:
        image = cv2.imread(str(ROOT / "packs" / "classic" / "assets" / name))
        if image is None:
            raise FileNotFoundError(name)
        h, w = image.shape[:2]
        if w > 480:
            image = cv2.resize(image, (480, max(1, int(480 * h / w))), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    with ExitStack() as stack:
        gpu = DirectMLWorker()
        stack.callback(gpu.close)
        accelerator = DirectMLWorker(npu=True)
        stack.callback(accelerator.close)
        gpu.load(detector)
        gpu.load(source)
        info = accelerator.inspect_model(source, timeout=180, trial=candidate)
        if info["provider"] != npu.VITIS or info["rejection"]:
            raise RuntimeError(f"Worker rejected trial: {info}")

        class Split:
            def run(self, name, outputs, feed):
                if name == source.name:
                    return accelerator.run(name, outputs, feed)
                return gpu.run(name, outputs, feed)

        def cpu_time():
            total = time.process_time()
            for worker in (gpu, accelerator):
                times = [ctypes.c_ulonglong() for _ in range(4)]
                handle = ctypes.c_void_p(int(worker._process._handle))
                if not ctypes.windll.kernel32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
                    raise ctypes.WinError()
                total += (times[2].value + times[3].value) * 1e-7
            return total

        split = GuardedHands(gpu, accelerator) if guarded else Split()
        trackers = [LandmarkPipeline(worker, ROOT / "models", (kind,)) for worker in (gpu, split)]
        latency = [[], []]
        cpu = [[], []]
        decisions = [[], []]
        for block in range(7):
            if guarded and block == 1:
                split.calls = split.retries = 0
            for mode in (block % 2, 1 - block % 2):
                start = cpu_time()
                for rgb in frames:
                    trackers[mode].last = None
                    for i in range(10):
                        t = time.perf_counter()
                        result = trackers[mode].detect(rgb, 1, i / 30)[list(npu.LANDMARK_GROUPS).index(kind)]
                        if block:
                            latency[mode].append((time.perf_counter() - t) * 1000)
                            decisions[mode].append(sorted(x[1] for x in result) if kind == "hand" else len(result))
                if block:
                    cpu[mode].append((cpu_time() - start) * 1000 / (10 * len(frames)))
        result = {
            "frames_per_mode": len(latency[0]),
            "positive_frames_gpu": sum(map(bool, decisions[0])),
            "mismatches": sum(a != b for a, b in zip(*decisions)),
            "sha256": digest,
        }
        for i, label in enumerate(("gpu", "split")):
            result[label] = {"median_p95_ms": np.percentile(latency[i], [50, 95]).tolist(),
                             "mean_cpu_ms": float(np.mean(cpu[i]))}
        if guarded:
            if split.failures:
                raise RuntimeError("NPU failed during the pipeline benchmark")
            result.update(landmark_calls=split.calls, retries=split.retries,
                          presence_window=[.50, .60], handedness_window=[.425, .575])
            result["validation"] = check_guard(source, split)
        text = json.dumps(result, indent=2)
        suffix = ".guard.json" if guarded else ".split.json"
        (WORK / (candidate.stem + suffix)).write_text(text, encoding="utf-8")
        print(text)


def install_tuned(source, candidate, group):
    """Validate the complete CPU retry route in isolation before making it available."""
    import shutil
    from meme_filter.directml import DirectMLWorker, landmarks_ready

    models = source.parent.parent
    pose = group == "pose"
    if sys.platform != "win32" or not landmarks_ready(models, group):
        raise RuntimeError("Requires Windows and current exported landmark models")
    target = models / (npu.TUNED_POSE if pose else npu.TUNED_HAND)
    if target.exists() and target.read_bytes() != candidate.read_bytes():
        raise FileExistsError("A different landmark candidate is already installed")
    with tempfile.TemporaryDirectory(dir=models) as folder:
        staged = target
        if not target.exists():
            staged = Path(folder) / target.name
            shutil.copy2(candidate, staged)
        worker = DirectMLWorker(npu=True)
        try:
            info = worker.inspect_model(source, timeout=180, trial=staged)
            if info["provider"] != npu.VITIS or info["rejection"]:
                raise RuntimeError(f"Landmark candidate rejected: {info}")
            adapter = GuardedPose(CpuPose(models), worker) if pose else GuardedHands(CpuHands(models), worker)
            validation = check_guard(source, adapter)
        finally:
            worker.close()
        for label, row in validation.items():
            if row["mismatches"] or row["max_error"] > .10 or row["min_cosine"] < .99:
                raise ValueError(f"CPU retry validation failed for {label}: {row}")
        signature = {name: hashlib.sha256(npu.model_path(models, name).read_bytes()).hexdigest()
                     for name in npu.LANDMARK_GROUPS[group]}
        signature[target.name] = hashlib.sha256(staged.read_bytes()).hexdigest()
        report = dict(version=1, signature=signature, fingerprint=npu.fingerprint(staged),
                      cache_key=info["cache_key"], validation=validation)
        staged_report = Path(folder) / target.with_suffix(".json").name
        staged_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if staged != target:
            staged.replace(target)
        staged_report.replace(target.with_suffix(".json"))
        print(f"Qualified {target.name} on {sum(r['samples'] for r in validation.values())} crops")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train", "check", "split", "guard", "install-hand", "install-pose"))
    parser.add_argument("group", choices=("hand", "pose"))
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--cut", type=int, help="Keep nodes from this zero-based index onward in FP32")
    parser.add_argument("--no-augment", action="store_true", help="Only mirror the calibration set")
    parser.add_argument("--quark-dir", type=Path, action="append", default=[],
                        help="Optional isolated training package directory, repeatable")
    parser.add_argument("--candidate", type=Path, help="Trial ONNX file for evaluation or local installation")
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    source = npu.model_path(ROOT / "models", args.group + "_landmarks_detector.onnx")
    if args.action == "prepare":
        import numpy as np
        data = samples(source, False)
        np.save(WORK / (source.stem + "-train.npy"), data)
        print(f"Saved {len(data)} training crops")
    elif args.action == "train":
        if args.iterations < 1:
            parser.error("--iterations must be positive")
        train(source, args)
    else:
        if not args.candidate or not args.candidate.is_file():
            parser.error("An existing --candidate is required")
        if args.action.startswith("install-"):
            if args.action != "install-" + args.group:
                parser.error("Installation group mismatch")
            install_tuned(source, args.candidate.resolve(), args.group)
        elif args.action == "check":
            evaluate(source, args.candidate.resolve())
        else:
            benchmark_split(source, args.candidate.resolve(), guarded=args.action == "guard")


if __name__ == "__main__":
    main()
