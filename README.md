# Meme Booth — Real-Time Computer Vision Automatic Meme Filter (Multi-Pack)

**Tiếng Việt** · [English](README.en.md)

Ứng dụng **Computer Vision** thời gian thực hỗ trợ **nhiều Bộ Meme chuyển đổi nóng (Multi-Pack)** — gồm **Bộ Cổ Điển (21 Meme)** và **Bộ Thinking Monkey (17 biến thể + Staring Monkey mặc định)** — qua webcam máy tính hoặc **camera điện thoại** theo phong cách **Indie Zine / Instant Photo Booth**, tối ưu chạy **30 FPS Full HD** hoàn toàn trên CPU.

![Meme Booth Web Studio V3 — Chế độ Chia đôi nhận diện tự động](docs/screenshots/web-booth.png)

## Ảnh demo

### Danh mục 21 meme (15 tư thế tay/cơ thể/cầm ly + 6 biểu cảm mặt)
![Bảng 21 meme Meme Booth V3](docs/screenshots/pose-guide-21.jpg)

### Bộ chọn nguồn Camera & 3 chế độ dùng Camera Điện Thoại
![Bộ chọn nguồn Camera và cài đặt tự động USB Android theo distro Linux](docs/screenshots/camera-picker.png)

### Chế độ Góc màn hình (PiP) & Khung xương Debug (MediaPipe + YOLO11n + EmotiEffLib + LibreFace AU)
![Chế độ Góc màn hình và Khung xương Debug V3](docs/screenshots/pip-debug.jpg)

## Tính năng nổi bật

- **Kiến trúc Multi-Pack đổi bộ nóng không cần tắt camera (`packs/` + menu chọn bộ trên Web / phím `K` trên Desktop):**
  - **Bộ Cổ Điển (`classic` — 21 meme):** 15 tư thế tay/cơ thể/cầm ly (*Absolute Cinema*, *Shocked Black Guy*, *Trade Offer*, *Khaby Lame*, *6-7 Kid*, *Disappointed Cricket Fan*, *Thinking Monkey*, *Shushing*, *Roll Safe*, *Thumbs Up Cat*, *Peace Out*, *Success Kid*, *Leo Pointing*, *One Does Not Simply*, *Hide the Pain Harold*) + 6 biểu cảm mặt (*The Rock Eyebrow*, *Monkey Puppet*, *Surprised Pikachu*, *IShowSpeed Nhịn Cười*, *Megamind*, *Chill Guy*).
  - **Bộ Thinking Monkey (`thinking_monkey` — 17 biến thể + 1 Staring Monkey mặc định):** cùng chú khỉ Barbary macaque trước cảng Gibraltar gồm **cầm Ly & cầm Điện Thoại** (YOLO11n 1 lượt), *Absolute Cinema*, *Shy/Polite*, *Thinking*, *Shushing*, *Idea*, *Thumbs Up*, *Peace Out*, *Middle Finger*, và 7 biểu cảm mặt (*Angry/khoanh tay*, *Shocked*, *Winking*, *Demonic*, *Freaky Tongue Out*, *Side-Eye*, *Trying Not to Laugh*).
  - **Nhắc hiệu chuẩn lần đầu (First-Run Calibration Prompt):** Tự tô vàng nút `Hiệu chuẩn 2s` và hiện banner nhắc nhẹ ở đáy khung camera (cùng stamp `[B]` trên Desktop) khi chưa hiệu chuẩn, lưu profile riêng cho từng bộ trong `profiles/<pack>_profile.json`.
- **Kiến trúc CV lai V3 chạy 30 FPS trên CPU (không cần GPU rời):**
  - 10 model gọn nhẹ chạy thuần ONNXRuntime / MediaPipe: `FaceLandmarker`, `HandLandmarker` (21 khớp 3D) + **`HaGRIDv2` 34-class Landmark ResMLP ONNX** (~338 KB, < 0.1 ms/tay CPU — nhận trực tiếp 33 cử chỉ bàn tay + `no_gesture` với xác suất softmax thật), `PoseLandmarker Full`, `YOLO11n`, `EmotiEffLib` (`enet_b0_8_va_mtl.onnx`), 3 nhánh `LibreFace AU` (`encoder` / `intensity` / `presence`), và **`face-lens` ONNX** (`face_lens_student.onnx`, chỉ kích chạy nền khi mở miệng để bắt chính xác cử chỉ lè lưỡi, 0 ms lúc khép miệng).
  - Tách luồng đọc camera (`AsyncCVWorker`), chạy nền không chặn cho YOLO & Face Expression, tự mở khóa 30 FPS cho webcam Linux V4L2 (`BUFFERSIZE=2`, `exposure_dynamic_framerate=0`) và luồng `/cam.mjpg` đẩy theo sự kiện.
  - **Personal Few-Shot Learning (512-dim AU Embedding):** dạy máy học đúng dáng tay hoặc biểu cảm của riêng bạn chỉ trong 2 giây + hiệu chuẩn trạng thái bình thường (`Hiệu chuẩn 2s`).
- **Bộ chọn nguồn Camera & 3 chế độ dùng Camera Điện Thoại:**
  - **Webcam cục bộ:** tự động lọc đúng thiết bị thật (loại bỏ node metadata V4L2), đổi nguồn nóng & đổi độ phân giải trực tiếp (`360p` → `1080p Full HD` + nhập `Rộng × Cao` tùy chỉnh).
  - **Cách A — Dán URL IP/RTSP:** hỗ trợ trực tiếp luồng `http://...` / `rtsp://...` từ IP Webcam, DroidCam, OBS.
  - **Cách B — Quét QR mở trình duyệt ĐT (iPhone & Android, không cần cài app):** tự sinh chứng chỉ HTTPS cục bộ + mã QR ngay trong app (`https://<IP-LAN>:8766/phone`), có nút đổi cam trước/sau và chọn độ phân giải trên điện thoại.
  - **Cách C — USB Android 12+ → Linux (`scrcpy` + `v4l2loopback`):** tự nhận diện distro Linux (**Arch / CachyOS / Manjaro / EndeavourOS**, **Ubuntu / Debian / Mint / Pop!_OS**, **Fedora / Nobara**, **RHEL / Rocky / AlmaLinux**, **openSUSE**, **Void**, **Alpine**) và hỗ trợ cài đặt gói + nạp cam ảo 1 chạm ngay trong giao diện web hoặc qua [`scripts/android_usb_cam.sh`](scripts/android_usb_cam.sh).
- **Xuất Camera Ảo (Virtual Camera cho Discord / Zoom / Google Meet / OBS):**
  - Phát trực tiếp khung hình sạch 16:9 HD (không dính thanh nút hay phím tắt, hỗ trợ 3 bố cục **Góc màn hình**, **Toàn màn hình**, **Chia đôi** + tùy chọn kèm Debug) trên luồng nền riêng không làm tụt 30 FPS.
  - **Linux:** ghi trực tiếp YUYV/YU12 vào `v4l2loopback` (`/dev/video11` — *Meme Booth Cam*, tách riêng khỏi `/dev/video10` của Android USB) không cần thư viện Python bổ sung, có nút cài & nạp 1 chạm đa distro ngay trên thanh trên cùng (**Cam ảo**) hoặc phím **`V`** trên Desktop.
  - **Windows / macOS:** tự động cài `pyvirtualcam` khi setup — chỉ cần cài thêm OBS Studio (có sẵn OBS Virtual Camera) rồi chọn *OBS Virtual Camera* trong Discord / Zoom / Meet.
  - Có sẵn tùy chọn **Lật ngang đầu ra (`--virtual-cam-flip`)** trong menu **Cam ảo** (mặc định tối ưu chuẩn chữ xuôi cho người xem bên kia cuộc gọi và đúng chiều gương tự nhiên cho webcam).
- **Giao diện Zine Photo Booth đồng bộ Web & Desktop + Studio giải trí V4:**
  - Ưu tiên mở **Web Booth** (`http://127.0.0.1:8765`), hỗ trợ cửa sổ App không viền (`--app`) và cửa sổ OpenCV Desktop (`--desktop`), với 3 bố cục: **Chia đôi**, **Góc màn hình (PiP)**, **Toàn màn hình**.
  - **Chụp dải ảnh 4 tấm dọc (`Chụp 4 tấm` trên Web / phím `4` trên Desktop):** chuỗi đếm ngược `5s` × 4 lần tạo dáng kèm hiệu ứng chớp màn trập, tự ghép thành dải ảnh dọc phong cách Indie Zine (`640×1920` lưu trong `snapshots/strip_*.png`) và mở ngay khung xem trước + nút **Tải ảnh PNG**.
  - **Hỗ trợ Meme động (`.gif` / `.webp` / `.mp4` / `.webm`):** bộ giải mã `AnimatedMedia` phát mượt meme động đồng bộ trên cả Web Booth (`<img>` / `<video autoplay loop muted>`), cửa sổ Desktop OpenCV và Camera Ảo.
  - **Bảng hiệu ứng âm thanh (Soundboard `SFX`):** tổng hợp âm thanh trực tiếp bằng Web Audio API không cần phụ thuộc ngoài (mặc định tắt để tránh giật mình khi gọi video, hỗ trợ gắn âm thanh tùy chỉnh tại `packs/<pack>/sfx/<meme_id>.(mp3|wav|ogg)`).
  - **Chế độ 2 người cùng lúc (`2 người` trên Web / phím `2` trên Desktop / `--two-people`):** mặc định chạy 1 người (0 chi phí thừa); khi bật sẽ mở `num_faces=2`, `num_hands=4`, `num_poses=2`, tách độc lập Người 1 (trái) & Người 2 (phải) và hiển thị đồng thời 2 thẻ meme trên Web Booth, Desktop và Camera Ảo (góc trên trái + trên phải).

## Khởi chạy nhanh (Windows / Linux / macOS)

Toàn bộ ảnh của các bộ meme đã được đóng gói sẵn trong `packs/`. Các script khởi chạy sẽ **tự động cài đặt môi trường Python 3.12 (`.venv`), thư viện và các model AI** ở lần chạy đầu tiên rồi tự mở Web Booth trên trình duyệt:

- **Windows:** double-click `run.bat` (hoặc chạy `run.bat` trong Terminal)
- **macOS:** double-click `run.command` hoặc chạy `./run.sh`
- **Linux:** chạy `./run.sh` (hoặc `python3 run.py`)

### Tự chụp khi giữ dáng

Bật **Tự chụp 3s** cạnh **Chụp ảnh** trên Web hoặc nhấn **A** trên Desktop. Khi máy nhận ra tư thế, giữ nguyên dáng đến hết đếm ngược. Ứng dụng lưu một ảnh vào `snapshots/`. Để chụp tiếp, hãy đổi dáng hoặc thả tay, chờ máy bỏ khóa rồi tạo lại dáng.

Tự chụp mặc định tắt và tạm dừng khi xem thử, hiệu chuẩn hoặc dạy mẫu. Bạn vẫn có thể chụp thủ công bằng **Chụp ảnh** hoặc phím **S**.

### Đổi ngôn ngữ

Giao diện mặc định dùng tiếng Anh. Để mở bằng tiếng Việt, chạy `python3 run.py --lang vi` hoặc `run.bat --lang vi` trên Windows.

- **Web Booth và cửa sổ App** — Chọn **Tiếng Việt** hoặc **English** cạnh bộ chọn meme. Các tab đang kết nối với cùng một phiên sẽ đổi theo.
- **Desktop OpenCV** — Nhấn **L** để chuyển qua lại giữa hai ngôn ngữ.
- **Camera điện thoại** — Trang `/phone` mở theo ngôn ngữ hiện tại của máy tính. Dùng menu trên điện thoại để đổi riêng mà không làm gián đoạn luồng camera.

Đổi ngôn ngữ không làm mất dữ liệu hiệu chuẩn hay các mẫu đã dạy. Thông báo trong terminal luôn dùng tiếng Anh.

### Điều chỉnh FPS nhận diện

Trong **Web Booth** hoặc cửa sổ **App**, mở **Tùy chọn → FPS nhận diện** để chọn **15**, **24**, **30** hoặc **Không giới hạn** (mặc định). Trên **Desktop OpenCV**, nhấn **I** để chuyển lần lượt giữa các mức. Lựa chọn có hiệu lực ngay và được lưu cho lần mở sau.

Thử **15 FPS** để giảm tải CPU. Nếu máy bỏ sót cử chỉ nhanh, hãy tăng lên **24** hoặc **30 FPS**. Giới hạn này chỉ áp dụng cho nhận diện. Trong **Tùy chọn** hoặc khi bật Debug, **CAM** cho biết FPS đầu vào và **AI** cho biết FPS nhận diện thực tế.

Để dùng mức khác cho một lần chạy, dùng `python3 run.py --cv-fps 15` hoặc `run.bat --cv-fps 15` trên Windows. Tham số `--cv-fps` được ưu tiên hơn mức đã lưu khi khởi động. Dùng `--cv-fps 0` để bỏ giới hạn cho phiên này.

### Các tùy chọn dòng lệnh

```bash
python3 run.py                                      # Mặc định: mở Web Booth (bộ Classic 21)
python3 run.py --pack thinking_monkey               # Mở thẳng bộ Thinking Monkey (17+1)
python3 run.py --app                                # Mở cửa sổ App riêng không viền (Chrome/Edge)
python3 run.py --desktop                            # Mở cửa sổ Desktop OpenCV
python3 run.py --no-open                            # Chạy server Web không tự mở trình duyệt
python3 run.py --width 1920 --height 1080           # Chỉ định độ phân giải webcam khởi đầu
python3 run.py --cv-fps 15                          # Giới hạn nhận diện ở 15 FPS để giảm tải CPU
python3 run.py --camera 2                           # Chọn chỉ số webcam cục bộ khởi đầu
python3 run.py --camera-url http://192.168.1.50:8080/video  # Mở trực tiếp luồng IP/RTSP
python3 run.py --phone-port 8766                    # Đổi cổng HTTPS cho Camera ĐT (/phone)
python3 run.py --virtual-cam                        # Bật sẵn Camera ảo (Discord/Zoom/Meet/OBS)
python3 run.py --virtual-cam-mode overlay           # Bố cục Camera ảo (auto/overlay/takeover/split)
python3 run.py --virtual-cam-device /dev/video11    # Chỉ định thiết bị v4l2loopback đích (Linux)
python3 run.py --virtual-cam-flip                   # Lật ngang đầu ra Camera ảo
python3 run.py --two-people                         # Bật sẵn chế độ nhận diện 2 người cùng lúc
python3 run.py --no-face-memes                      # Chỉ dùng 15 meme tay/cơ thể/cầm ly
python3 run.py --debug                              # Hiện khung xương, cử chỉ, cảm xúc, AU & khung YOLO
python3 run.py --setup-only                         # Cài thư viện, tải model AI và kiểm tra ảnh có sẵn
```

### Mẹo dùng Camera Điện Thoại

- **Cách B (QR Web `/phone`):** Đảm bảo PC và điện thoại cùng mạng Wi-Fi (tạm tắt VPN/WARP nếu đang bật). Nếu máy bật firewall (như `ufw`), chỉ cần mở riêng cổng TCP `8766` cho mạng LAN:
  ```bash
  sudo ufw allow in from 192.168.1.0/24 to any port 8766 proto tcp
  ```
  Khi trình duyệt điện thoại báo chứng chỉ tự ký, chọn **Nâng cao → Tiếp tục** 1 lần rồi bấm **Bật & phát camera về PC**.
- **Cách C (USB Android 12+ → Linux):** Bật **USB Debugging** trên điện thoại, cắm cáp USB, sau đó bấm nút **`Cài gói (...)`** / **`Bật USB Cam`** ngay trong menu **Nguồn Camera → URL & USB**, hoặc chạy độc lập:
  ```bash
  ./scripts/android_usb_cam.sh --install   # Tự nhận distro & cài scrcpy (>=2.2), adb, v4l2loopback
  ./scripts/android_usb_cam.sh front 1280x720 10
  ```

## Kiểm thử & CI

GitHub Actions (`.github/workflows/ci.yml`) tự động chạy 2 luồng trên mỗi push/PR: `fast-tests` (`--fast`, không cần tải model nặng) và `integration-tests` (cache thư mục `models/` và kiểm thử nhận diện trên ảnh thật).

```bash
python3 run.py --setup-only
.venv/bin/python tests/test_detector.py --fast   # Kiểm thử nhanh (unit, i18n, ONNX, HTTP, strip, 2P)
.venv/bin/python tests/test_detector.py          # Đầy đủ cả ảnh thật (Linux/macOS)
.venv\Scripts\python.exe tests/test_detector.py  # Windows
```

## License

Mã nguồn được phát hành theo giấy phép [MIT License](LICENSE). Các hình ảnh meme minh họa trong thư mục `packs/` thuộc bản quyền của các chủ sở hữu tương ứng và chỉ được đính kèm phục vụ mục đích cá nhân, học tập và minh họa. Model nhận diện lè lưỡi sử dụng `student.onnx` từ [face-lens (snakajima)](https://huggingface.co/snakajima/face-lens) theo giấy phép CC BY 4.0 (tự động tải khi cài đặt).
