# Benchmarks and model training

[Tiếng Việt](benchmarking.vi.md) · [README](../README.md)

Run the commands from the repository root after setup. The tests below use bundled images and leave the camera closed.

See [accelerator setup](acceleration.md) before running the DirectML and NPU experiments.

## Measure individual CPU stages

After setup, run `.venv/bin/python -m scripts.benchmarks.benchmark_cpu` (Windows: `.venv\Scripts\python.exe -m scripts.benchmarks.benchmark_cpu`) and repeat with `--opencv-threads 4`. This offline benchmark always uses the CPU backend with synthetic 720p input, a bundled static meme and a temporary profile. It opens no camera or output device. Compare median and p95 elapsed milliseconds and mean process CPU milliseconds per call across runs on the same hardware. Stages run separately. MediaPipe sees noise with timestamps spaced at 15 FPS, and individual ONNX sessions use zero tensors. The results exclude device I/O and do not estimate live CPU percentages.

## Compare CPU and CPU + NPU on Windows

[benchmark_cpu_npu.py](../scripts/benchmarks/benchmark_cpu_npu.py) replays two static 720p fixtures at 15 and 30 target FPS on Windows, using temporary profiles. Run `.venv\Scripts\python.exe scripts\benchmarks\benchmark_cpu_npu.py cpu` and repeat with `overlay` for a setup with LibreFace AU encoder and YOLO11n qualified for the NPU. To compare hand pipelines, use `hands --candidate "%TRIAL%"` after a passing guard report, or `parallel` with the locally installed model. Both run palm detection and uncertain predictions on CPU. The parallel variant runs hand tracking alongside face and pose. Add `--reverse` to reverse scene order or `--seconds 4` to change the default three seconds per case. JSON files in `.venv/landmark-trials/` include actual FPS and CPU time for detection plus the NPU worker. CPU percentage is normalized by logical processor count and excludes capture, rendering and streaming.

When Face Lens qualifies, the NPU modes count the worker shared with YOLO11n only once. Only open-mouth scenes exercise that model.

Compare `parallel` (hands alongside the qualified core models) with `pose` (also uses locally qualified Tail 194). Add `--uncapped` to both runs for four static scenes without frame pacing. Each scene uses 15 warm-up frames followed by 30 × `--seconds` measured frames. Compare total frames divided by total elapsed time. Check `npu_pose`, `pose_retries`, `poses` and `labels` for routing and detection differences.

For `hands`, set `TRIAL` and run `guard` as described below. Each run replaces the report for the same mode and scene order.

## Offline landmark experiments (AMD, Windows)

For developers with exported landmarks and working Vitis AI and DirectML runtimes, [tune_landmarks.py](../scripts/tune_landmarks.py) runs AdaRound on bundled crops. Replace `<quark-packages>` with an isolated package directory containing AMD Quark 0.10, CPU PyTorch, ONNX 1.17, ONNX Runtime 1.22.1 and their dependencies. Repeat `--quark-dir` for additional directories in import order. Keep these packages separate from the booth runtime.

```bat
.venv\Scripts\python.exe scripts\tune_landmarks.py prepare hand
.venv\Scripts\python.exe scripts\tune_landmarks.py train hand --iterations 100 --cut 24 --quark-dir "<quark-packages>"
set "TRIAL=.venv\landmark-trials\hand_landmarks_detector.aug-cut24-100.onnx"
.venv\Scripts\python.exe scripts\tune_landmarks.py check hand --candidate "%TRIAL%"
.venv\Scripts\python.exe scripts\tune_landmarks.py split hand --candidate "%TRIAL%"
```

Use `hand` or `pose`. The example keeps nodes from index 24 onward in FP32. Omit `--cut` to tune the full set of supported layers. The default limit is 100 iterations per layer. `check` compares against CPU on separate crops and brightness/translation variants. `split` requires a passing report and compares DirectML against DirectML detection plus Vitis AI landmarks at simulated 30 FPS. Trial models and JSON results stay under `.venv/landmark-trials/`. These commands leave the booth's model selection unchanged.

To benchmark hand predictions with a GPU retry, run `.venv\Scripts\python.exe scripts\tune_landmarks.py guard hand --candidate "%TRIAL%"` in the same Command Prompt. This offline experiment uses an independently verified NPU worker and repeats the same crop on DirectML when hand presence is 0.50–0.60 or a detected hand's left/right score is 0.425–0.575. It compares the combined route with DirectML, records disagreements with CPU on augmented crops in `.venv/landmark-trials/*.guard.json`, and never enables a model in the booth.

## Train HaGRIDv2

The booth includes the gesture classifier. To retrain it, replace `<annotations.zip>` with the path to the HaGRIDv2 annotations archive. This example saves a separate trial model to preserve the bundled weights.

```sh
uv run --with torch --with onnx python scripts/training/train_hagridv2_landmarks.py --annotations-zip "<annotations.zip>" --output .venv/hagridv2-trial.onnx
```
