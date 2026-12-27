# GPU and NPU acceleration

[Tiếng Việt](acceleration.vi.md) · [README](../README.md)

Run the commands from the repository root after setup. The tests below use bundled images and leave the camera closed.

## DirectML on Windows

Web Booth and the App window check Direct3D 12 support on the default adapter in a separate process. The GPU buttons stay disabled during discovery and if the check fails. Selecting **Hybrid** or **Full GPU** installs DirectML under `.venv` separately from the CPU runtime. Full GPU also prepares tracking models. The booth keeps processing frames during setup, switches when ready and falls back to CPU on failure. If setup fails, check your network connection and GPU driver before retrying.

You can also run `run.bat --backend directml` to install and launch Hybrid. To set up and test without opening a camera, run these commands in Command Prompt.

```bat
run.bat --setup-only --backend directml
.venv\Scripts\python.exe tests\test_detector.py --directml
```

The first command checks the runtime. The second requires an active DirectML backend for the bundled photos and then stops the test worker to verify CPU recovery. The following options override the saved choice for one launch:

- `--backend cpu` (initial default) runs all inference on CPU.
- `--backend directml` selects **Hybrid** and requests GPU acceleration for YOLO11n, EmotiEffLib, the LibreFace encoder and the mouth-gated tongue detector. MediaPipe, HaGRIDv2 and both small LibreFace heads stay on CPU. Some model operations can also run on CPU.
- `--backend full-gpu` adds GPU inference for face, hand and pose detection, their landmarks and face blendshapes. This experimental mode uses a custom tracker. Results on moving subjects can differ from MediaPipe. Cropping, smoothing, small classifiers including HaGRIDv2, camera I/O and rendering still use CPU. Full GPU releases the CPU landmark models after its first successful frame.
- `--backend auto` uses Hybrid if DirectML is installed on Windows, otherwise CPU.
- Add `--npu` or `--no-npu` to override the checkbox for one launch. For example, `run.bat --backend full-gpu --npu` keeps Full GPU for the remaining models. The legacy `--backend npu` selects CPU with NPU enabled.

Selecting **Full GPU** in the booth starts setup without a restart. You can also use the commands below to prepare and test it without opening a camera. Setup installs the optional conversion tools under `.venv` and exports seven ONNX networks locally from the existing `.task` files. Run setup again after replacing the bundles.

```bat
run.bat --setup-only --backend full-gpu
.venv\Scripts\python.exe tests\test_detector.py --full-gpu
```

## NPU backend support

LibreFace and EmotiEffLib can run in parallel when one uses the NPU and the other uses the CPU or DirectML. The speedup depends on the hardware.

CPU mode with AMD Vitis AI uses at most two NPU workers. The main worker runs LibreFace and tracking. When Face Lens qualifies or a tuned hand or pose tracker loads, a second worker handles qualified YOLO11n and Face Lens sessions. These models share a buffer and run one at a time. If that worker cannot start, YOLO11n can use the main worker and Face Lens stays on CPU.

On AMD Windows, after installing the converter, run `.venv\Scripts\python.exe -m meme_filter.npu --models face_lens_student.onnx` to recheck Face Lens alone. Setup builds both parts in the local cache. The CPU runs the FP32 tail. A model error moves just that model to CPU. If the auxiliary worker exits, both models fall back to CPU while the main worker stays active.

| Operating system | Hardware | Provider |
| --- | --- | --- |
| Windows | AMD Ryzen AI | `VitisAIExecutionProvider` (Windows ML) |
| Windows | Intel Core Ultra | `OpenVINOExecutionProvider` (Windows ML or installed runtime) |
| Windows | Snapdragon X | `QNNExecutionProvider` (Windows ML or installed runtime) |
| Linux | Intel Core Ultra | `OpenVINOExecutionProvider` |
| Linux | AMD Ryzen AI | `VitisAIExecutionProvider` |
| macOS | Apple Silicon | `CoreMLExecutionProvider` (CPU and Neural Engine) |

To qualify models on your NPU and test without opening a camera, run:

```bash
# Windows Command Prompt
run.bat --setup-only --npu
.venv\Scripts\python.exe tests\test_detector.py --npu

# Linux / macOS
python3 run.py --setup-only --npu
.venv/bin/python tests/test_detector.py --npu
```

Setup checks the core ONNX models in isolated workers. Add `--include-landmarks` to export and test three independent groups. Face uses detection, landmarks and blendshapes. Hand and Pose each use detection and landmarks. A group moves to the NPU only if every model in it passes. Other groups keep their current processor. An empty detection is a valid result, while an inference failure retries the frame using the base mode. Setup uses separate calibration and validation photos. The report in `profiles/npu-v1.json` records the largest relative output difference, median latency and P95 latency over 20 timed runs per engine. These are model timings and exclude transfer to the worker. Repeat setup after changing drivers, runtimes or models. A compatible provider and driver are required. On Apple Silicon, Core ML can schedule work on the CPU or Neural Engine.

To recheck individual exported groups without rechecking core models, use the project Python environment. For example, run `python -m meme_filter.npu --include-landmarks --models hand_detector.onnx hand_landmarks_detector.onnx`. The report keeps rejected benchmarks with their reasons. Relative output errors describe model tensors, not a percentage of missed gestures.

With AMD Vitis AI, CPU mode can offload parts of YOLO11n. Attention and box decoding stay on CPU. Hybrid and Full GPU keep YOLO on DirectML to avoid returning that work to CPU. The eligible model count can change with the base mode.

The NPU and GPU use separate processes, which can increase memory use. Moving a model to the NPU releases its CPU and DirectML sessions. If a session fails, the booth retries that input using the base mode. A worker crash or timeout affects all models on that worker. Uncheck the box to return models to that mode manually. If DirectML fails, CPU takes over the GPU work. The first frame after a switch can take longer while models reload. Performance depends on hardware and drivers.

## Hand and pose tracking on AMD

On AMD Windows, select **CPU** and check **Use NPU (experimental)** or run `run.bat --setup-only --npu`. Once a core model qualifies on Vitis AI, setup exports the required CPU networks from the downloaded MediaPipe bundles and independently checks the [hand model](../licenses/hand-landmarks.md) and [Pose Tail 194](../licenses/pose-landmarks.md) with CPU retries. No training tools are needed. Both models can run alongside LibreFace AU and YOLO11n if all four qualify.

The reports `models/hand_landmarks_tuned_v1.json` and `models/pose_landmarks_tail194_v1.json` are local to each machine. A failed check leaves the other qualified models available. For single-person video the CPU detects palms and people, and rechecks uncertain landmarks or extreme pose depth. A fully qualified tracker group takes priority. Missing or stale models and tracking failures fall back to MediaPipe. Hybrid, Full GPU, Automatic, still images and two-person detection keep their existing routes.

See [benchmarks and model tuning](benchmarking.md).
