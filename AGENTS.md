# AGENTS.md

**Meme Booth** (`cv-meme-filter`) uses CPU inference to match poses and expressions to memes in real time. It supports Web Booth, Desktop OpenCV, phone camera streaming, and virtual camera output.

## Working in This Repository

- Check `git status --short --branch` before editing. Preserve the user's changes, including untracked files. Only commit, merge, or push when the user requests that action.
- Get the user's permission before opening a live camera or using personal photos for testing. Prefer synthetic signals, bundled fixtures, and temporary profiles.
- Keep comments, docstrings, CLI help, terminal output, and logs in English. When a feature or its usage changes, update both `README.md` (English, default) and `README.vi.md` (Vietnamese).

### Public Documentation and Screenshots

- Review both READMEs and their linked media before publishing. Use repository-relative paths. Keep usernames, home directories, hostnames, private network addresses, credentials, and device identifiers out of public examples.
- Use descriptive placeholders for machine-specific values and explain what to substitute. Quote placeholders in shell commands. Verify application defaults against the code and label them as defaults. Describe performance as hardware-dependent unless a benchmark includes its test conditions.
- Capture screenshots with sample devices, bundled media, and temporary profiles. Inspect the rendered images and their metadata for personal details, live QR codes, local URLs, device names, and system diagnostics. Recapture any affected view with sample data.

## Project Architecture

### Entrypoints & Launchers
- `run.py` (wrapped by `run.sh`, `run.command`, `run.bat`): cross-platform stdlib-only launcher that provisions `.venv` (Python 3.12 via `uv`), installs dependencies, downloads AI models, and launches `app.py`.
- `app.py`: main orchestrator — CLI parsing, camera capture loop, `AsyncCVWorker` background inference thread, hot pack switching, calibration/few-shot triggers, auto-capture (3s pose hold), 4-cut photo strip session, Web Booth server, Desktop OpenCV loop, and Virtual Camera pump.
- `download_models.py`: downloads external `.task` and `.onnx` models into `models/` (downloaded weights are ignored by Git).

### Core Package (`meme_filter/`)
- `detector.py`: `MemeDetector`, landmark feature extraction (`HandFeatures`, `FaceFeatures`, `PoseFeatures`), `SpeechMotionTracker`, `SixSevenMotionTracker`, `MemeSmoother`, `split_signals_by_person()` (for 2-person mode), and `classify_meme()`.
- `face_expression.py`: EmotiEffLib (`enet_b0_8_va_mtl.onnx`), LibreFace 2.0 Action Units (`encoder` / `intensity` / `presence`), and mouth-gated `face-lens` ONNX tongue-out detector.
- `hand_gesture_ml.py`: `HaGRIDv2` 34-class landmark ResMLP classifier (`models/hagridv2_landmarks.onnx`).
- `yolo_cup.py`: YOLO11n ONNX detector for held cups and cell phones.
- `personal_model.py`: per-pack 2s `NEUTRAL` calibration and 512-dim AU embedding few-shot learning, persisted in `profiles/<pack>_profile.json`.
- `pack_engine/`:
  - `__init__.py`: pack-agnostic auto-discovery & `PackSpec` registry (`discover_pack_ids()`, `load_pack()`, `list_packs()`, `normalize_pack_id()`, `resolve_profile_path()`).
  - `triggers.py`: canonical reusable trigger library & 6-tier declarative classifier engine.
  - `_shared.py`: shared 3D face-plane geometry, `Absolute Cinema` detector, and debug summary helpers.
  - `validator.py`: Pack Spec v2 validator & CLI (`python -m meme_filter.pack_engine.validator`).
- `renderer.py`: `MemeRenderer`, `AnimatedMedia` (`.gif`/`.webp`/`.mp4`/`.webm`), zine-style OpenCV/Pillow compositing, and `draw_debug_on_cam()`.
- `photobooth_strip.py`: `PhotoStripSession` and `compose_four_cut_strip()` (4-cut vertical `640×1920` PNG strip saved to `snapshots/strip_*.png`).
- `camera_sources.py`: local V4L2/webcam discovery & open, IP/RTSP URL streams, HTTPS `PhoneCameraServer` (`/phone` with self-signed certs in `certs/`), and `AndroidUsbCamManager` (`scrcpy` + `v4l2loopback`, paired with `scripts/android_usb_cam.sh`).
- `virtual_cam.py`: `VirtualCameraManager` with `LinuxV4L2LoopbackWriter` (YUYV/YU12 direct write, no extra Python dep) and `PyVirtualCamWriter` (Windows/macOS via OBS Virtual Camera).
- `web_server.py`: `WebStreamServer` serving `web/`, MJPEG stream (`/cam.mjpg`), pack assets (with ETag/no-cache + size query to bust stale caches), and REST/state endpoints.
- `i18n.py` and `vi.json` provide shared EN/VI translations. `browser_script()` injects `boothLocale` into both web clients.
- `qr_svg.py`: pure-Python SVG QR code generator for `/phone`.

### Assets, Frontend & Tooling
- `packs/<pack_id>/manifest.json`, `packs/<pack_id>/assets/`, `packs/<pack_id>/sfx/`: declarative meme definitions, media, and optional per-meme SFX.
- `web/`: static frontend — `index.html`, `app.js`, `styles.css`, `phone.html`, `sfx.js` (Web Audio API synth + custom SFX), `i18n.js`.
- `scripts/benchmarks/`: offline CPU and CPU + NPU benchmarks.
- `scripts/training/train_hagridv2_landmarks.py`: offline training script for `models/hagridv2_landmarks.onnx`.
- `scripts/android_usb_cam.sh`: Linux multi-distro installer/launcher for Android 12+ USB webcam via `scrcpy` + `v4l2loopback`.
- `tests/test_detector.py`: unified unit, i18n, ONNX, HTTP, strip, 2-person, and real-photo integration tests.

## Environment & Commands

Use **Python 3.12** to match CI. `pyproject.toml` declares Python 3.11–3.12. The launcher in `run.py` also accepts Python 3.10 as a fallback, outside the declared project range.

Run commands from the repository root. Use `--setup-only` for setup without camera access. All app modes below attempt to open a camera.

```bash
# Setup / sync environment (matches CI)
uv sync --python 3.12

# Full launcher setup (deps + models + asset verification, no camera)
python3 run.py --setup-only

# App modes
python3 run.py                       # Default: Web Booth (http://127.0.0.1:8765)
python3 run.py --pack thinking_monkey
python3 run.py --app                 # Frameless Chrome/Edge window
python3 run.py --desktop             # OpenCV Desktop window
python3 run.py --no-open             # Start Web Booth without opening the browser
python3 run.py --debug               # Landmarks, ML gestures, AU & YOLO overlay
python3 run.py --lang vi             # Start in Vietnamese (default: en)
```

## Verification & Testing

Choose local checks based on the change. Combine the relevant rows when a change spans multiple areas.

| Scope | Checks |
| --- | --- |
| Documentation only | Verify the content, paths, and commands against the repository. |
| UI, CSS, or translations | Run the fast suite. Inspect affected views in English and Vietnamese at desktop and phone widths where applicable. |
| Detection, models, or camera handling | Run the fast suite and the full integration suite. |
| Before merging into `main` | Run the full suite on the final changes. |

Run the syntax check for Python changes. The full suite includes the fast tests and adds real-photo integration checks. Report any checks you could not run.

```bash
# Python syntax check used by CI
.venv/bin/python -m compileall -q app.py run.py download_models.py meme_filter tests

# Fast suite (unit, i18n, selected assets, bundled HaGRIDv2 ONNX, HTTP, strip, two-person mode)
.venv/bin/python tests/test_detector.py --fast

# Full suite with downloaded models
.venv/bin/python download_models.py
.venv/bin/python tests/test_detector.py
```

On Windows, substitute `.venv\Scripts\python.exe` for `.venv/bin/python`.

### Detection Changes

- When tuning thresholds, add regression cases for intended matches, likely false positives, and activation delay. Include transitions from rest and brief movements so the tests exercise motion filtering and `MemeSmoother`.
- Report whether results came from synthetic signals, bundled photos, or a live camera. Include the frame rate when reporting simulated delays.

## Conventions & Important Constraints

### Language and Frontend

- Keep **English** as the default UI language (`DEFAULT_LANGUAGE = "en"`). Use English UI text as translation keys and add matching Vietnamese entries to `meme_filter/vi.json`. Preserve formatting placeholders.
- Use `tr(...)` for Python UI messages. In Web Booth and the phone client, mark static text with `data-i18n` and use `t(...)` from `web/i18n.js` for dynamic text.
- Preserve the Zine visual style and responsive layout. Prefer the existing HTML, CSS, and JavaScript. Add a framework only when the feature requires it.
- Preserve ETag and `no-cache` handling in `meme_filter/web_server.py` and asset version queries in `web/app.js` so browsers refresh replaced media.

### Meme Packs

- Keep metadata in `packs/<pack_id>/manifest.json` and media in `packs/<pack_id>/assets/`. Provide both `pose_en` and `pose_vi`. Keep `category_id` and `name_en` stable across language changes.
- Packs are auto-discovered from `packs/*/manifest.json` (sorted by `order`, aliases resolved from manifest). Follow `packs/PACK_SPEC.md`: pure-JSON packs run on `meme_filter/pack_engine/triggers.py`, and optional `packs/<pack_id>/rules.py` plugins augment or override rules.
- Keep personal profiles isolated in `profiles/<pack_id>_profile.json`.
- When changing manifests or media, run `.venv/bin/python -m meme_filter.pack_engine.validator` (also invoked by `run.py --setup-only`) and check `_verify_pack_assets()` in `run.py`.

### Performance and Platform Support

- Keep CPU inference off the main camera/UI thread. Avoid blocking the web stream or virtual camera pump. Preserve the uncapped default (`--cv-fps 0`) and let users opt into a rate limit.
- Run `face-lens` only when the mouth is open. Keep `--two-people` opt-in and skip unnecessary second-person processing in single-person mode.
- Keep the Linux V4L2 loopback defaults separate. Android USB camera input uses `/dev/video10` and virtual camera output prefers `/dev/video11`.
- Keep the Wayland Qt guard (`QT_QPA_PLATFORM=xcb`) before the `cv2` import in `app.py`.
- Keep the `pyvirtualcam` dependency limited to Windows and macOS via `sys_platform` markers in `pyproject.toml` and `requirements.txt`.

### Git and CI

- Keep `profiles/`, `snapshots/`, `certs/`, and downloaded models out of Git. The only tracked models are `models/hagridv2_landmarks.onnx`, `models/hand_landmarks_tuned_v1.onnx`, and `models/pose_landmarks_tail194_v1.onnx`. Qualify the bundled hand and pose models independently on each AMD Windows machine. Keep machine-specific NPU validation reports and compiled caches local.
- `.github/workflows/ci.yml` runs `fast-tests` followed by `integration-tests` on pushes to `main` and `feat/**` and on pull requests.

#### Commit Messages

Use the repository's Conventional Commits format `type(scope): description`.

- Write the entire commit message in English.
- Choose a short scope that identifies the affected component, such as `cv`, `classic`, `renderer`, or `readme`.
- Start the description with an imperative verb such as `add`, `fix`, or `update`.
- Limit the full subject line to 72 characters, including the prefix and spaces. Omit the final period.
- Keep each commit focused on one logical change. Include related tests and documentation with that change.

| Type | Use for |
| --- | --- |
| `feat` | New functionality |
| `fix` | Bug fixes |
| `perf` | Performance improvements |
| `ui` | Interface layout or styling |
| `assets` | Images, animations, sounds, or other media |
| `refactor` | Code restructuring that preserves behavior |
| `docs` | Documentation changes |
| `test` | Test additions or corrections |
| `chore` | Routine repository maintenance |
| `ci` | Continuous integration workflows |
| `build` | Build tooling, packaging, or dependencies |

Example subjects

```text
feat(cv): add live detection FPS controls
fix(classic): improve Pikachu mouth detection
perf(renderer): reduce CPU usage during compositing
docs(readme): update camera setup instructions
test(detector): add speech rejection regression tests
```
