# Meme Booth — Real-time computer vision meme filter

[Tiếng Việt](README.md) · **English**

Meme Booth matches your gestures, poses and facial expressions to memes in real time. Use a webcam or a phone camera and switch between **Classic** (21 memes) and **Thinking Monkey** (17 variations and a default Staring Monkey) while the camera is running. The instant photo booth interface runs locally and targets 30 FPS at Full HD on a CPU.

![Web Studio in split view with automatic detection](docs/screenshots/web-booth.png)

## Screenshots

### Classic guide with 15 hand, body and cup poses and 6 facial expressions

![Classic pose and expression guide](docs/screenshots/pose-guide-21.jpg)

### Camera picker and three ways to connect a phone

![Camera picker with automatic Android USB setup for Linux](docs/screenshots/camera-picker.png)

### Picture-in-picture with debug overlays

![Landmarks and telemetry from MediaPipe, YOLO11n, EmotiEffLib and LibreFace](docs/screenshots/pip-debug.jpg)

## Features

### Switch meme packs

Pick a pack in Web Booth or press **K** on the OpenCV desktop. Each pack has its own calibration and training data in `profiles/<pack>_profile.json`.

- **Classic** (`classic`) includes 15 gestures, poses and object interactions — Absolute Cinema, Shocked Black Guy, Trade Offer, Khaby Lame, 6-7 Kid, Disappointed Cricket Fan, Thinking Monkey, Shushing, Roll Safe, Thumbs Up Cat, Peace Out, Success Kid, Leo Pointing, One Does Not Simply and Hide the Pain Harold. The six expression memes are The Rock Eyebrow, Monkey Puppet, Surprised Pikachu, IShowSpeed Trying Not to Laugh, Megamind and Chill Guy.
- **Thinking Monkey** (`thinking_monkey`) features the Barbary macaque from Gibraltar. Hold up a cup or a phone, or try Absolute Cinema, Shy/Polite, Thinking, Shushing, Idea, Thumbs Up, Peace Out or Middle Finger. The seven expressions are Angry (also triggered by crossed arms), Shocked, Winking, Demonic, Tongue Out, Side-Eye and Trying Not to Laugh. Staring Monkey appears when no pose is active.
- **First use** — Sit naturally with your hands down and select **Calibrate 2s** or press **B** on the desktop. The booth highlights the calibration control until you have a baseline.

### Detection and personal training

- MediaPipe tracks faces, hands (21 3D landmarks per hand) and body poses with Face Landmarker, Hand Landmarker and Pose Landmarker Full. The bundled HaGRIDv2 ResMLP ONNX model (about 338 KB) scores 33 hand gestures plus `no_gesture`.
- YOLO11n detects cups and phones in one pass. EmotiEffLib (`enet_b0_8_va_mtl.onnx`) and three LibreFace action unit models (encoder, intensity and presence) analyze facial expressions. The face-lens model (`face_lens_student.onnx`) runs in the background when the mouth opens to detect a protruding tongue.
- The ten models use MediaPipe and ONNX Runtime. Camera capture, `AsyncCVWorker`, background object and expression detection, and the event-driven `/cam.mjpg` stream keep the interface responsive. On Linux, the app requests 30 FPS and adjusts V4L2 buffering and dynamic exposure where supported.
- Select **Teach 2s** on a card to record your own gesture or expression. The personal classifier uses few-shot learning with a 512-dimensional facial action unit embedding.

### Cameras and layouts

- Switch between local webcams while streaming. On Linux the picker filters out V4L2 metadata devices. Choose a resolution from 360p to 1080p or enter a custom width and height.
- **Option A** — Paste an HTTP, HTTPS or RTSP stream URL from IP Webcam, DroidCam or OBS.
- **Option B** — Scan the QR code on an iPhone or Android phone. The app generates a local HTTPS certificate and serves `https://<LAN-IP>:8766/phone`. Switch lenses and adjust resolution from the phone browser without installing an app.
- **Option C** — Use Android 12+ as a USB webcam on Linux with scrcpy and v4l2loopback. The setup tool detects Arch, CachyOS, Manjaro, EndeavourOS, Ubuntu, Debian, Mint, Pop!_OS, Fedora, Nobara, RHEL, Rocky, AlmaLinux, CentOS, openSUSE, Void and Alpine. Install packages and load the virtual camera from the picker or use [the Android USB script](scripts/android_usb_cam.sh).
- **Virtual Camera (Discord / Zoom / Google Meet / OBS)** — Broadcast a clean 16:9 HD feed (without app buttons or hotkey bars) in **Picture-in-picture**, **Full screen** or **Split** layout from a dedicated background thread at 30 FPS. Toggle from **Virtual cam** in the top bar or press **V** on the desktop.
  - **Linux:** Writes native YUYV/YU12 directly to `v4l2loopback` (`/dev/video11`, *Meme Booth Cam*, separate from `/dev/video10` used by Android USB) with zero extra Python packages and one-click distro setup.
  - **Windows / macOS:** Automatically installs `pyvirtualcam` during setup — install OBS Studio (includes OBS Virtual Camera) and select *OBS Virtual Camera* in Discord, Zoom or Meet.
  - Includes a **Flip output horizontally (`--virtual-cam-flip`)** option inside the **Virtual cam** popover (off by default so other call participants see readable meme text and your webcam mirrors naturally in self-preview).
- Web Booth opens at [http://127.0.0.1:8765](http://127.0.0.1:8765) by default. The browser, frameless app window and OpenCV desktop support **Split**, **Picture-in-picture** and **Full screen** layouts.

### Photo Booth Studio features

- **4-cut vertical photo strip (`4-cut strip` in Web Booth / `4` on Desktop)** — Runs a 4-shot 5-second countdown with shutter flash, composites a crisp `640×1920` Indie Zine vertical strip into `snapshots/strip_*.png`, and opens a one-click PNG download preview.
- **Animated memes (`.gif`, `.webp`, `.mp4`, `.webm`)** — Native `AnimatedMedia` decoding animates GIFs and looping videos cleanly across Web Booth, Desktop OpenCV, and Virtual Camera without breaking static-card caching.
- **Soundboard (`SFX`)** — Zero-dependency Web Audio API synthesizer (off by default so video calls stay quiet) with per-meme sound profiles, countdown ticks, and optional custom audio overrides at `packs/<pack>/sfx/<meme_id>.(mp3|wav|ogg)`.
- **2-person mode (`2 people` in Web Booth / `2` on Desktop / `--two-people`)** — Zero overhead when off (1 person default). When enabled, switches MediaPipe to 2 faces, 4 hands and 2 poses, assigns left/right people (`P1` / `P2`) independently, and renders simultaneous dual meme cards in Web Booth, Desktop, and Virtual Camera.

## Quick start

Meme images are bundled in `packs/`. On first launch, the scripts set up a Python virtual environment in `.venv`, install dependencies, download missing models and verify the images. The launcher prefers Python 3.12 via uv.

- **Windows** — Double-click `run.bat` or run `run.bat` in Command Prompt.
- **macOS** — Double-click `run.command` or run `./run.sh`.
- **Linux** — Run `./run.sh` or `python3 run.py`.

### Hands-free photos

Turn on **Auto capture 3s** next to **Take photo** in Web Booth or press **A** on the desktop. Once the booth recognizes your pose, hold it through the countdown. The booth saves one photo in `snapshots/`. Switch poses or relax until the pose unlocks, then pose again for another photo.

Auto capture starts off and pauses during previews, calibration and training. You can still use **Take photo** or press **S** to capture manually.

### Change the language

The interface starts in English by default. Use `--lang vi` to start in Vietnamese. Terminal output is always in English.

- **Web Booth and app window** — Choose **English** or **Tiếng Việt** next to the meme pack selector. The change applies to all tabs connected to the same running booth.
- **OpenCV desktop** — Press **L** to switch languages.
- **Phone camera** — The `/phone` page opens in the booth's current language. Its own selector changes the phone interface independently while streaming.

Switching languages preserves calibration and recorded samples.

### Adjust detection FPS

In **Web Booth** or the **App** window, open **Options → Detection FPS** and select **15**, **24**, **30**, or **Unlimited** (the default). On the **OpenCV desktop**, press **I** to cycle through the presets. Changes take effect immediately and are saved for the next launch.

Try **15 FPS** to reduce CPU usage. If the booth misses quick gestures, try **24** or **30 FPS**. The limit applies only to detection. In **Options** or with Debug enabled, **CAM** shows the camera input rate and **AI** shows the actual detection rate.

To override the saved limit for one launch, use `python3 run.py --cv-fps 15` or `run.bat --cv-fps 15` on Windows. Use `--cv-fps 0` to run without a limit for that session.

### Command-line options

```bash
python3 run.py                                      # Open Web Booth with Classic
python3 run.py --lang vi                            # Start in Vietnamese
python3 run.py --pack thinking_monkey               # Start with Thinking Monkey
python3 run.py --app                                # Open a frameless Chrome/Edge window
python3 run.py --desktop                            # Open the OpenCV desktop interface
python3 run.py --no-open                            # Start the server without opening a browser
python3 run.py --width 1920 --height 1080           # Request Full HD capture
python3 run.py --cv-fps 15                          # Limit detection to 15 FPS to reduce CPU usage
python3 run.py --camera 2                           # Select a local camera by index
python3 run.py --camera-url http://192.168.1.50:8080/video  # Open a network stream
python3 run.py --phone-port 8766                    # Set the phone camera HTTPS port
python3 run.py --virtual-cam                        # Start Virtual Camera output immediately
python3 run.py --virtual-cam-mode overlay           # Virtual Camera layout (auto/overlay/takeover/split)
python3 run.py --virtual-cam-device /dev/video11    # Target Linux v4l2loopback device path
python3 run.py --virtual-cam-flip                   # Flip Virtual Camera output horizontally
python3 run.py --two-people                         # Start in simultaneous 2-person detection mode
python3 run.py --no-face-memes                      # Disable facial expression memes
python3 run.py --debug                              # Show landmarks, gestures, emotions, AUs and YOLO boxes
python3 run.py --setup-only                         # Install dependencies, download models and check images
```

### Phone camera tips

**Option B (QR code)** — Connect the phone and computer to the same Wi-Fi. If needed, temporarily disconnect VPN/WARP. If a firewall blocks the connection, allow TCP port 8766 from your LAN. For example, if your network is `192.168.1.0/24` and you use UFW, run

```bash
sudo ufw allow in from 192.168.1.0/24 to any port 8766 proto tcp
```

Check that the phone is opening the address displayed by your own booth. For its self-signed certificate, use **Advanced → Proceed** if prompted. Then tap **Stream camera to PC**.

**Option C (Android USB)** — Enable USB debugging on Android 12+, connect the cable and approve the connection on the phone. In **Camera source → URL & USB**, click **Install packages** if needed, then **Start USB camera**. You can also run the script directly.

```bash
./scripts/android_usb_cam.sh --install           # Install scrcpy >= 2.2, adb and v4l2loopback
./scripts/android_usb_cam.sh front 1280x720 10   # Use the front camera on /dev/video10
```

## Tests & CI

GitHub Actions (`.github/workflows/ci.yml`) runs two jobs on every push and pull request: `fast-tests` (`--fast`, verifying all unit rules, i18n, bundled HaGRIDv2 ONNX, Virtual Camera, 4-cut strip, animated media, 2-person mode and HTTP routes without external model downloads) and `integration-tests` (caching `models/` and running the full real-photo suite).

```bash
python3 run.py --setup-only
.venv/bin/python tests/test_detector.py --fast   # Fast unit/ONNX/HTTP suite
.venv/bin/python tests/test_detector.py          # Full suite including real photos (Linux/macOS)
.venv\Scripts\python.exe tests/test_detector.py  # Windows
```

## License

The source code is available under the [MIT License](LICENSE). Meme images in `packs/` belong to their respective owners and are included for personal, educational and demonstration purposes. Tongue detection uses `student.onnx` from [face-lens by snakajima](https://huggingface.co/snakajima/face-lens), distributed under CC BY 4.0 and downloaded during setup.
