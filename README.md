# Meme Booth — Real-time computer vision meme filter

**English** · [Tiếng Việt](README.vi.md)

Meme Booth matches your gestures, poses and facial expressions to memes in real time. Use a webcam or phone camera and switch between **Classic** (27 memes), **Thinking Monkey** (17 memes) and **Cat** (29 memes) while streaming. Frames are processed locally on the CPU by default. Windows users can [try GPU acceleration](#gpu-and-npu-acceleration). Actual FPS depends on the camera, resolution and hardware.

## Quick start

### Download and install

Already have Meme Booth? [Update an existing installation](#check-for-updates) to keep your photos and training samples.

1. Open [GitHub Releases](https://github.com/trhming/cv-meme-booth/releases). Find the release marked **Latest**, expand **Assets** and download **Source code (zip)**.
2. If no stable release is listed yet, [download the ZIP from `main`](https://github.com/trhming/cv-meme-booth/archive/refs/heads/main.zip). This is the development version and may include unreleased changes.
3. Extract the entire ZIP into a new folder. Open the folder containing `run.py` and start the launcher for your system.

| Operating system | How to start Meme Booth |
| --- | --- |
| Windows | Double-click `run.bat`. |
| macOS | Double-click `run.command`. |
| Linux | Open a terminal in the project folder and run `bash run.sh`. |

> If double-clicking `run.command` on macOS fails, open Terminal in the same folder and run `bash run.sh`.

The first launch needs an internet connection to install dependencies and download the detection models. Keep the terminal open while Web Booth starts in your browser. If the browser stays closed after startup, open [Web Booth on this computer](http://127.0.0.1:8765) at its default address.

To install and verify the files without opening the camera, run `run.bat --setup-only` in Command Prompt on Windows or `bash run.sh --setup-only` in Terminal on macOS or Linux.

### Take your first meme photo

1. **Check your camera.** If you see the wrong feed, click the camera name in the top bar and select another webcam. You can also switch between **English** and **Tiếng Việt** in the top bar.
2. **Calibrate when prompted.** Sit naturally with your hands down, click **Calibrate now (2s)** and stay still for two seconds.
3. **Try Peace Out.** Keep the default **Classic** pack selected. Hold up your index and middle fingers in a V where the camera can see them until the meme appears.
4. **Click Take photo.** Find your JPG in the project's `snapshots/` folder. For a hands-free shot, click **▾** next to **Take photo**, choose a delay and turn on **Auto capture**.

Want to try another pose? Click **Guide** to the left of **Options** to browse the current pack. Press **Esc** to close the guide and try the pose yourself.

Want to use memes on video calls? [Set up a virtual camera for Discord, Zoom or Google Meet](#virtual-camera).

![Web Studio in split view with automatic detection](docs/screenshots/web-booth.png)

## Check for updates

In Web Booth or the app window, select **Options → Check for updates**. The booth contacts GitHub only when you click the button to check for a newer stable release. It shows your installed version and links to the release page if an update is available. Drafts, prereleases and individual commits on `main` are excluded.

To update a ZIP installation, close Meme Booth, download **Source code (zip)** from the release page and extract it into a new folder. Copy `profiles/` and `snapshots/` from the old folder to keep your calibration, training samples and photos. If you use the phone camera, you can also copy `certs/` on the same computer. Launch the new copy as usual and keep the old folder until you have verified the new one works.

## Screenshots

Select an image to see it at full size. Camera names and FPS readings are examples. In **Guide**, choose **Preview** to see a meme or **Teach 2s** to record your pose. On the desktop, press **G** to open the guide and **K** to switch packs.

| Classic · Earlier 21-meme version | Thinking Monkey · 17 poses |
| :---: | :---: |
| [![Classic guide with 15 poses and 6 facial expressions](docs/screenshots/pose-guide-21.jpg)](docs/screenshots/pose-guide-21.jpg) | [![Thinking Monkey guide with gestures, cup and phone poses, and facial expressions](docs/screenshots/pose-guide-monkey.jpg)](docs/screenshots/pose-guide-monkey.jpg) |
| **Camera picker** | **Picture-in-picture with debug overlays** |
| [![Camera picker showing sample built-in and USB webcams](docs/screenshots/camera-picker.png)](docs/screenshots/camera-picker.png) | [![Hand, face and body landmarks for the hands-up pose](docs/screenshots/pip-debug.jpg)](docs/screenshots/pip-debug.jpg) |

### Try animated memes in Classic

| Peace Out | 6-7 Kid |
| :---: | :---: |
| ![Peace Out](packs/classic/assets/peace_out.gif) | ![6-7 Kid](packs/classic/assets/six_seven_kid.gif) |
| Make a V with your index and middle fingers. | Hold both palms up and alternate raising and lowering your hands. |

## Features

### Switch meme packs

Pick a pack in Web Booth or press **K** on the OpenCV desktop. Each pack has its own calibration and training data in `profiles/<pack>_profile.json`.

- **Classic** (`classic`) includes 21 gestures, poses and object interactions — Absolute Cinema, Shocked Black Guy, Trade Offer, Shaq Timeout, Gareth Bale Heart, Wakanda Forever, Khaby Lame, 6-7 Kid, Disappointed Cricket Fan, Thinking Monkey, Shushing, Roll Safe, Thumbs Up Cat, Thumbs Down Cat, Peace Out, Success Kid, Leo Pointing, Erm Actually, I'm Gonna Stop You Right There, One Does Not Simply and Hide the Pain Harold. The six expression memes are The Rock Eyebrow, Monkey Puppet, Surprised Pikachu, IShowSpeed Trying Not to Laugh, Megamind and Chill Guy.
- **Thinking Monkey** (`thinking_monkey`) features the Barbary macaque from Gibraltar. Hold up a cup or a phone, or try Absolute Cinema, Shy/Polite, Thinking, Shushing, Idea, Thumbs Up, Peace Out or Middle Finger. The seven expressions are Angry (also triggered by crossed arms), Shocked, Winking, Demonic, Tongue Out, Side-Eye and Trying Not to Laugh. Staring Monkey appears when no pose is active.
- **Cat** (`cat`) includes 29 memes. Hold up a cup or phone, try Rock On or Call Me, or wink at the camera. Zazu appears when no pose is active. The pack includes animated Spinning Cat and custom sound effects.
- **First use** — Sit naturally with your hands down and select **Options → Calibrate 2s** or press **B** on the desktop. The booth highlights the calibration control until you have a baseline.
- **Custom meme packs** — Drop a self-contained folder into `packs/<pack_id>/` following [Pack Spec v2](packs/PACK_SPEC.md). Packs can be pure JSON (using the built-in trigger library and optional YOLO COCO objects) or add an optional `rules.py` plugin — no edits to external files required.

### Detection and personal training

- MediaPipe tracks faces, hands (21 3D landmarks per hand) and body poses with Face Landmarker, Hand Landmarker and Pose Landmarker Full. The bundled HaGRIDv2 ResMLP ONNX model (about 338 KB) scores 33 hand gestures plus `no_gesture`.
- YOLO11n detects cups and phones in one pass. EmotiEffLib (`enet_b0_8_va_mtl.onnx`) and three LibreFace action unit models (encoder, intensity and presence) analyze facial expressions. The face-lens model (`face_lens_student.onnx`) runs in the background when the mouth opens to detect a protruding tongue.
- The ten models use MediaPipe and ONNX Runtime. Camera capture, `AsyncCVWorker`, background object and expression detection, and the event-driven `/cam.mjpg` stream keep the interface responsive. On Linux, the app requests 30 FPS and adjusts V4L2 buffering and dynamic exposure where supported.
- Select **Teach 2s** on a card to record your own gesture or expression. The personal classifier uses few-shot learning with a 512-dimensional facial action unit embedding.

### Cameras and layouts

- Switch between local webcams while streaming. On Linux the picker filters out V4L2 metadata devices. Choose a resolution from 360p to 1080p or enter a custom width and height.
- **Rotate and flip (`↺` / `↻` / `↔` / `↕`)** — Rotate the incoming feed by `0°`, `90°`, `180°` or `270°` and flip horizontally or vertically before detection, so phones and mounted cameras work in any portrait or landscape orientation. In Web Booth, use the second toolbar row between the detection modes and **Guide**. Click ↺ or ↻ to rotate 90° at a time. Click the angle to return to `0°` while keeping both flip settings. You can also adjust orientation on `/phone`, via `--rotate` / `--flip-v` / `--no-mirror`, or on Desktop with **O** (rotate 90°), **H** (flip horizontally) and **U** (flip vertically).
- **Option A** — Paste an HTTP, HTTPS or RTSP stream URL from IP Webcam, DroidCam or OBS.
- **Option B** — Scan the QR code on an iPhone or Android phone to open `/phone` over HTTPS. Web Booth generates the code using the computer's network address. Switch lenses and adjust resolution from the phone browser without installing an app. All three presets follow the camera orientation. For example, HD sends up to 1280×720 in landscape or 720×1280 in portrait. The phone shows the size sent to the PC, which can be smaller to preserve the camera's aspect ratio or avoid upscaling.
- The phone preview and Web Booth both show the full frame. In **Split**, a portrait feed gets a narrower camera panel beside the meme. On short landscape phone screens, the controls move beside the preview.
- **Option C** — Use Android 12+ as a USB webcam on Linux with scrcpy and v4l2loopback. The setup tool detects the Linux distribution and selects the appropriate packages. See the [Android USB script](scripts/android_usb_cam.sh) for supported distributions.
- **[Virtual camera](#virtual-camera)** — Send your camera feed and memes to a video call without showing booth controls. The feed targets 30 FPS at 1280×720. Actual FPS depends on hardware. Choose **Follow booth layout**, **Picture-in-picture**, **Full screen** or **Split**. On the desktop, press **V** to start or stop the feed.
- Web Booth opens at [http://127.0.0.1:8765](http://127.0.0.1:8765) by default. The browser, frameless app window and OpenCV desktop support **Split**, **Picture-in-picture** and **Full screen** layouts.

### Photo Booth Studio features

- **4-cut vertical photo strip (`4-cut strip` in Web Booth / `4` on Desktop)** — Runs a 4-shot 5-second countdown with shutter flash, composites a crisp `640×1920` Indie Zine vertical strip into `snapshots/strip_*.png`, and opens a one-click PNG download preview.
- **Animated memes (`.gif`, `.webp`, `.mp4`, `.webm`)** — Native `AnimatedMedia` decoding animates GIFs and looping videos cleanly across Web Booth, Desktop OpenCV, and Virtual Camera without breaking static-card caching.
- **Sound effects** — Click **SFX** in Web Booth to enable meme sounds, countdown ticks and the shutter sound. Sound is off by default. To replace a synthesized effect, add an MP3, WAV or OGG file at `packs/<pack>/sfx/<meme_id>.<ext>`. Use the pack folder name, the meme ID from its manifest and a lowercase extension.
- **2-person mode (`Options → 2 people` in Web Booth / `2` on Desktop / `--two-people`)** — The default is one person. When enabled, switches MediaPipe to 2 faces, 4 hands and 2 poses, assigns left/right people (`P1` / `P2`) independently, and renders simultaneous dual meme cards in Web Booth, Desktop, and Virtual Camera.

## Detailed instructions

### Virtual camera

Select your webcam or phone camera in Meme Booth. In Discord, Zoom or Google Meet, select the **virtual camera** so other people can see you and the meme. Skip this section if you only want to take photos.

#### First-time setup

| Operating system | Setup | Camera to select in the call |
| --- | --- | --- |
| Windows | Install [OBS Studio](https://obsproject.com/download). You can leave OBS closed while using Meme Booth. | **OBS Virtual Camera** |
| Windows without OBS | Download and extract [Unity Capture](https://github.com/schellingb/UnityCapture#installation). Open the `Install` folder and run `Install.bat`. | **Unity Video Capture** |
| macOS | Install [OBS Studio](https://obsproject.com/download). Open OBS, click **Start Virtual Camera**, grant permissions if prompted, then click **Stop Virtual Camera** and quit OBS. | **OBS Virtual Camera** |
| Linux | Open **Virtual cam** in Meme Booth. If you see **Install v4l2loopback** or **Load virtual camera**, click it and approve the administrator prompt. | Usually **Meme Booth Cam** |

On Windows and macOS, the launcher installs [pyvirtualcam](https://github.com/letmaik/pyvirtualcam#installation) to send video to an installed virtual camera. On Windows, choose just one setup method.

#### Using the camera on a call

1. Open Meme Booth and check that you can see your camera feed. Click **Virtual cam** in the top bar.
2. Under **Output layout**, choose **Split** to show yourself and the meme side by side or **Picture-in-picture** to put a small meme over your camera feed.
3. Click **Start virtual camera** unless you already see **Virtual cam · ON**. Keep Meme Booth running throughout the call.
4. In your calling app's video settings, select the camera from the table above. With the Classic pack selected, make a V sign to check that the meme appears in the call preview.
5. When you're done, open **Virtual cam** and click **Stop virtual camera**.

**Blur side bars** is on by default. For portrait video, the virtual camera fills the side bars with a dimmed, blurred copy of the live feed. The center stays sharp. Uncheck **Virtual cam → Blur side bars** during a call to restore black bars. This setting leaves landscape video and the meme card unchanged.

**Camera missing?** Reopen the calling app or reload the meeting page after starting the virtual camera. If you use OBS, check that it has stopped broadcasting to the virtual camera. On a Mac, see [OBS camera permissions](https://obsproject.com/kb/virtual-camera-troubleshooting).

**Text looks backwards?** Ask someone on the call whether they can read it before enabling **Flip output horizontally** (`--virtual-cam-flip`, off by default). Some apps mirror only your own preview.

On Linux, Meme Booth prefers `/dev/video11` for virtual camera output and uses `/dev/video10` for Android USB input by default. Device numbers can vary.

### Hands-free photos

Choose **2, 3, 5, 10 or 15 seconds** (default **3**). Changing the delay during a countdown restarts it. The 4-cut strip keeps its own 5-second timer.

- **Web Booth** — Click **▾** next to **Take photo**, select a delay and turn on **Auto capture**.
- **Desktop** — Press **Y** to cycle through the delays and **A** to toggle auto capture.

Once the booth recognizes your pose, hold it through the countdown. The booth saves one photo in `snapshots/`. Switch poses or relax until the pose unlocks, then pose again for another photo.

Auto capture starts off and pauses during previews, calibration and training. You can still use **Take photo** or press **S** to capture manually.

### Change the language

The interface starts in English by default. Use `--lang vi` to start in Vietnamese. Terminal output is always in English.

- **Web Booth and app window** — Choose **English** or **Tiếng Việt** next to the meme pack selector. The change applies to all tabs connected to the same running booth.
- **OpenCV desktop** — Press **L** to switch languages.
- **Phone camera** — The `/phone` page opens in the booth's current language. Its own selector changes the phone interface independently while streaming.

Switching languages preserves calibration and recorded samples.

### GPU and NPU acceleration

In Web Booth or the **App** window, open **Options → AI processor** and select **CPU**, **Hybrid**, **Full GPU** or **Automatic**. Check **Use NPU (experimental)** (**Use Core ML (experimental)** on Apple Silicon) to move eligible models to the accelerator. The checkbox is off by default. On a normal launch, the booth uses existing model results or checks for a compatible device and runtime in the background. This check does not benchmark models. If no compatible runtime or device is detected, the checkbox stays disabled.

The first time you check the box without existing results, the booth prepares any required AMD conversion package and tests the four core models in the background. The options panel shows progress. You can keep using the booth during setup. When a model qualifies and loads, the booth enables acceleration and remembers your choice separately from the base mode. If setup fails, the base mode stays active and you can check the box again to retry. The explicit `--npu` and `--setup-only --npu` commands still run setup before launch or without opening the booth, respectively.

If **Hybrid** is disabled on Windows, run `run.bat --backend directml` to install the optional runtime and launch the booth. The launcher keeps it in a separate directory under `.venv`. The CPU runtime stays installed. To set up and test without opening a camera, run these commands in Command Prompt:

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

To enable **Full GPU** and test it without a camera, run the commands below and restart the booth. Setup installs the optional conversion tools under `.venv` and exports seven ONNX networks locally from the existing `.task` files. Run setup again after replacing the bundles.

```bat
run.bat --setup-only --backend full-gpu
.venv\Scripts\python.exe tests\test_detector.py --full-gpu
```

#### NPU backend support

In Hybrid and Full GPU modes, the booth can run the LibreFace encoder and EmotiEffLib in parallel when one runs on the NPU and the other on DirectML. The speedup depends on the hardware.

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

#### Offline landmark experiments (AMD, Windows)

For developers with exported landmarks and working Vitis AI and DirectML runtimes, [tune_landmarks.py](scripts/tune_landmarks.py) runs AdaRound on bundled crops. Replace `<quark-packages>` with an isolated package directory containing AMD Quark 0.10, CPU PyTorch, ONNX 1.17, ONNX Runtime 1.22.1 and their dependencies. Repeat `--quark-dir` for additional directories in import order. Keep these packages separate from the booth runtime.

```bat
.venv\Scripts\python.exe scripts\tune_landmarks.py prepare hand
.venv\Scripts\python.exe scripts\tune_landmarks.py train hand --iterations 100 --cut 24 --quark-dir "<quark-packages>"
set "TRIAL=.venv\landmark-trials\hand_landmarks_detector.aug-cut24-100.onnx"
.venv\Scripts\python.exe scripts\tune_landmarks.py check hand --candidate "%TRIAL%"
.venv\Scripts\python.exe scripts\tune_landmarks.py split hand --candidate "%TRIAL%"
```

Use `hand` or `pose`. The example keeps nodes from index 24 onward in FP32. Omit `--cut` to tune the full set of supported layers. The default limit is 100 iterations per layer. `check` compares against CPU on separate crops and brightness/translation variants. `split` requires a passing report and compares DirectML against DirectML detection plus Vitis AI landmarks at simulated 30 FPS. Trial models and JSON results stay under `.venv/landmark-trials/`. These commands leave the booth's model selection unchanged.

To benchmark hand predictions with a GPU retry, run `.venv\Scripts\python.exe scripts\tune_landmarks.py guard hand --candidate "%TRIAL%"` in the same Command Prompt. This offline experiment uses an independently verified NPU worker and repeats the same crop on DirectML when hand presence is 0.50–0.60 or a detected hand's left/right score is 0.425–0.575. It compares the combined route with DirectML, records disagreements with CPU on augmented crops in `.venv/landmark-trials/*.guard.json`, and never enables a model in the booth.

**CPU + NPU hand tracking on AMD Windows PCs.** The repository includes the [tuned hand model](licenses/hand-landmarks.md). Select CPU and check **Use NPU (experimental)** or run `run.bat --setup-only --npu`. Once a core model qualifies on Vitis AI, setup exports two hand networks from the downloaded MediaPipe bundle and tests the tuned model and CPU retries locally. It saves the result in `models/hand_landmarks_tuned_v1.json`. You can get three active models if LibreFace AU, YOLO11n and hand landmarks all pass. If the hand test fails, the other eligible models remain available. No training tools are required.

Select CPU and check **Use NPU (experimental)**. In single-person video the CPU finds palms, the NPU predicts landmarks alongside face and pose processing, and CPU rechecks uncertain crops. An already qualified full hand group takes priority. Missing or stale files and tracking failures fall back to MediaPipe. Hybrid, Full GPU, Automatic, still images and two-person detection keep their existing routes.

[benchmark_cpu_npu.py](scripts/benchmark_cpu_npu.py) replays two static 720p fixtures at 15 and 30 target FPS on Windows, using temporary profiles. Run `.venv\Scripts\python.exe scripts\benchmark_cpu_npu.py cpu` and repeat with `overlay` for a setup where only LibreFace AU encoder and YOLO11n are qualified for the NPU. To compare hand pipelines, use `hands --candidate "%TRIAL%"` after a passing guard report, or `parallel` with the locally installed model. Both run palm detection and uncertain predictions on CPU. The parallel variant runs hand tracking alongside face and pose. Add `--reverse` to reverse scene order or `--seconds 4` to change the default three seconds per case. JSON files in `.venv/landmark-trials/` include actual FPS and CPU time for detection plus the NPU worker. CPU percentage is normalized by logical processor count and excludes capture, rendering and streaming.

### Adjust detection FPS

In **Web Booth** or the **App** window, open **Options → Detection FPS** and select **15**, **24**, **30**, or **Unlimited** (the default). On the **OpenCV desktop**, press **I** to cycle through the presets. Changes take effect immediately and are saved for the next launch.

![Options menu with 24 FPS selected and live CAM and AI rates below](docs/screenshots/options-en.png)

Try **15 FPS** to reduce CPU usage. If the booth misses quick gestures, try **24** or **30 FPS**. The limit applies only to detection. In **Options** or with Debug enabled, **CAM** shows the camera input rate and **AI** shows the actual detection rate.

To override the saved limit for one launch, use `python3 run.py --cv-fps 15` or `run.bat --cv-fps 15` on Windows. Use `--cv-fps 0` to run without a limit for that session.

### Reduce CPU usage

By default, live detection adjusts YOLO scans for cups, phones and other objects on CPU, Hybrid and Full GPU. With no face, pose or hand detected, YOLO pauses. With a face or pose but no hand or visible wrist, it scans up to twice a second. A hand or visible wrist from either person starts a scan as soon as the detector is free, then keeps the normal interval of five detection frames. A background sighting alone cannot trigger a held-object meme.

Use `--always-detect-objects` to keep the regular interval throughout a session. Debug overlays (including active Virtual Camera debug) and packs with custom Python rules already use the regular interval. These settings leave camera and virtual camera FPS unchanged.

For Virtual Camera or Desktop split view, try `python3 run.py --cv-fps 15 --opencv-threads 4` (Windows: `run.bat --cv-fps 15 --opencv-threads 4`). Fewer OpenCV threads can reduce CPU use at the cost of longer frame processing on some hardware. The default `--opencv-threads 0` keeps OpenCV's own setting.

After setup, run `.venv/bin/python -m scripts.benchmark_cpu` (Windows: `.venv\Scripts\python.exe -m scripts.benchmark_cpu`) and repeat with `--opencv-threads 4`. This offline benchmark always uses the CPU backend with synthetic 720p input, a bundled static meme and a temporary profile. It opens no camera or output device. Compare median and p95 elapsed milliseconds and mean process CPU milliseconds per call across runs on the same hardware. Stages run separately. MediaPipe sees noise with timestamps spaced at 15 FPS, and individual ONNX sessions use zero tensors. The results exclude device I/O and do not estimate live CPU percentages.

### Command-line options

Replace each placeholder, including the angle brackets, before running a command. Use your webcam index for `<CAMERA_INDEX>` (default `0`), the stream URL from your camera app for `<CAMERA_URL>`, and the Linux output device path for `<VCAM_DEVICE>`.

```bash
python3 run.py                                      # Open Web Booth with Classic
python3 run.py --lang vi                            # Start in Vietnamese
python3 run.py --pack thinking_monkey               # Start with Thinking Monkey
python3 run.py --pack cat                           # Start with Cat Pack (29+1)
python3 run.py --app                                # Open a frameless Chrome/Edge window
python3 run.py --desktop                            # Open the OpenCV desktop interface
python3 run.py --no-open                            # Start the server without opening a browser
python3 run.py --width 1920 --height 1080           # Request Full HD capture
python3 run.py --cv-fps 15                          # Limit detection to 15 FPS to reduce CPU usage
python3 run.py --opencv-threads 4                   # Try four OpenCV threads (default 0 keeps library settings)
python3 run.py --always-detect-objects              # Keep regular object scans even when the scene is empty
python3 run.py --camera "<CAMERA_INDEX>"            # Select a local camera by index
python3 run.py --camera-url "<CAMERA_URL>"          # Open an HTTP or RTSP stream
python3 run.py --rotate 90                          # Rotate camera clockwise (0, 90, 180 or 270)
python3 run.py --flip-v                             # Flip camera feed vertically
python3 run.py --no-mirror                          # Disable horizontal mirror flip
python3 run.py --phone-port 8766                    # Set the phone camera HTTPS port
python3 run.py --virtual-cam                        # Start Virtual Camera output immediately
python3 run.py --virtual-cam-mode overlay           # Virtual Camera layout (auto/overlay/takeover/split)
python3 run.py --virtual-cam-device "<VCAM_DEVICE>" # Choose the Linux v4l2loopback output
python3 run.py --virtual-cam-flip                   # Flip Virtual Camera output horizontally
python3 run.py --two-people                         # Start in simultaneous 2-person detection mode
python3 run.py --no-face-memes                      # Disable facial expression memes
python3 run.py --debug                              # Show landmarks, gestures, emotions, AUs and YOLO boxes
python3 run.py --setup-only                         # Install dependencies, download models and check images
```

### Phone camera tips

**Switch phones without changing the QR code**

Only one phone can stream and control rotation or flipping at a time. If a second phone tries to stream, it sees a busy message.

1. Tap **Stop streaming** on the first phone. Alternatively, open the camera picker on the PC, select **Phone · Web QR** and click **Disconnect phone**. This keeps the QR server running.
2. On the second phone, scan the same QR code or use the page you already opened. Tap **Stream camera to PC**.

If the first phone loses its connection, the booth releases the camera after 2.5 seconds without a new frame. Tap **Stream camera to PC** again to reconnect.

**Option B (QR code)** — Connect the phone and computer to the same Wi-Fi. If UFW blocks the connection, replace `<PHONE_IP>` with the phone's IP address on that network. If you changed `--phone-port`, replace `8766` with the port in the `/phone` address beside the QR code.

```bash
sudo ufw allow in from "<PHONE_IP>" to any port 8766 proto tcp
```

Check that the phone is opening the address displayed by your own booth. For its self-signed certificate, use **Advanced → Proceed** if prompted. Then tap **Stream camera to PC**.

**Option C (Android USB)** — Enable USB debugging on Android 12+, connect the cable and approve the connection on the phone. In **Camera source → URL & USB**, click **Install packages** if needed, then **Start USB camera**. With one phone, Meme Booth selects it automatically. With several, choose a model from the list before starting. The numbers distinguish phones with the same model name. Connecting another phone keeps the current feed. To switch, select a phone and click **Restart USB camera**. If the active phone disconnects, select another camera and start it.

The script also prompts you to choose a phone by number when several are connected.

```bash
./scripts/android_usb_cam.sh --install           # Install scrcpy >= 2.5, adb and v4l2loopback
./scripts/android_usb_cam.sh                     # Use the front camera with default settings
```

## Tests & CI

[GitHub Actions](.github/workflows/ci.yml) runs on pull requests and pushes to `main` or `feat/**` branches. The `fast-tests` job runs without downloading external models. Once it passes, `integration-tests` runs the full suite, including tests with real photos.

```bash
python3 run.py --setup-only
.venv/bin/python tests/test_detector.py --fast   # Fast unit/ONNX/HTTP suite
.venv/bin/python tests/test_detector.py          # Full suite including real photos (Linux/macOS)
.venv\Scripts\python.exe tests/test_detector.py  # Windows
```

## License & Credits

- **Source code** — Released under the [MIT License](LICENSE).
- **Meme images** — Images in `packs/` belong to their respective owners and are included for personal, educational and demonstration purposes.
- **Sound effects** — See [Sound credits](docs/audio-credits.md) for recordings and uploader names.
- **Tongue detection** — Setup downloads `student.onnx` from [face-lens by snakajima](https://huggingface.co/snakajima/face-lens), distributed under CC BY 4.0.
