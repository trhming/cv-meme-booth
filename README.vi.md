# Meme Booth — Real-Time Computer Vision Automatic Meme Filter (Multi-Pack)

[English](README.md) · **Tiếng Việt**

Meme Booth nhận diện cử chỉ, tư thế và biểu cảm qua webcam hoặc camera điện thoại. Bạn có thể đổi giữa **Bộ Cổ Điển** (27 meme) và **Thinking Monkey** (17 biến thể và Staring Monkey khi chờ) ngay khi camera đang chạy. Ứng dụng xử lý trên CPU. FPS thực tế phụ thuộc vào camera, độ phân giải và cấu hình máy.

![Web Booth nhận diện tư thế Absolute Cinema trong chế độ Chia đôi](docs/screenshots/web-booth.png)

## Ảnh demo

Chọn ảnh để xem kích thước đầy đủ. Tên camera và chỉ số FPS trong ảnh chỉ để minh họa. Trên Web Booth, bấm **Hướng dẫn** bên trái **Tùy chọn** để xem các tư thế. Chọn **Xem thử** hoặc **Dạy 2 giây** để quay lại camera, hoặc nhấn **Esc** để đóng bảng. Trên Desktop, nhấn **G** để mở bảng hướng dẫn và **K** để đổi bộ meme.

| Bộ Cổ Điển · 21 meme | Thinking Monkey · 17 tư thế |
| :---: | :---: |
| [![Hướng dẫn 15 tư thế và 6 biểu cảm mặt của bộ Cổ Điển](docs/screenshots/pose-guide-21-vi.jpg)](docs/screenshots/pose-guide-21-vi.jpg) | [![Hướng dẫn tạo dáng, cầm ly, cầm điện thoại và biểu cảm của bộ Thinking Monkey](docs/screenshots/pose-guide-monkey-vi.jpg)](docs/screenshots/pose-guide-monkey-vi.jpg) |
| **Chọn nguồn camera** | **Góc màn hình và khung xương Debug** |
| [![Menu nguồn camera với camera tích hợp và webcam USB minh họa](docs/screenshots/camera-picker-vi.png)](docs/screenshots/camera-picker-vi.png) | [![Các điểm nhận diện tay, mặt và cơ thể khi giơ hai tay](docs/screenshots/pip-debug.jpg)](docs/screenshots/pip-debug.jpg) |

### Thử meme động trong bộ Cổ Điển

| Peace Out | 6-7 Kid |
| :---: | :---: |
| ![Peace Out](packs/classic/assets/peace_out.gif) | ![6-7 Kid](packs/classic/assets/six_seven_kid.gif) |
| Giơ ngón trỏ và ngón giữa thành chữ V. | Ngửa hai lòng bàn tay rồi nhấc lên hạ xuống luân phiên. |

## Tính năng nổi bật

- **Kiến trúc Multi-Pack đổi bộ nóng không cần tắt camera (`packs/` + menu chọn bộ trên Web / phím `K` trên Desktop):**
  - **Bộ Cổ Điển (`classic` — 27 meme):** 21 tư thế tay/cơ thể/cầm ly (*Absolute Cinema*, *Shocked Black Guy*, *Trade Offer*, *Shaq Timeout*, *Gareth Bale Heart*, *Wakanda Forever*, *Khaby Lame*, *6-7 Kid*, *Disappointed Cricket Fan*, *Thinking Monkey*, *Shushing*, *Roll Safe*, *Thumbs Up Cat*, *Thumbs Down Cat*, *Peace Out*, *Success Kid*, *Leo Pointing*, *Erm Actually*, *I'm Gonna Stop You Right There*, *One Does Not Simply*, *Hide the Pain Harold*) + 6 biểu cảm mặt (*The Rock Eyebrow*, *Monkey Puppet*, *Surprised Pikachu*, *IShowSpeed Nhịn Cười*, *Megamind*, *Chill Guy*).
  - **Bộ Thinking Monkey (`thinking_monkey` — 17 biến thể + 1 Staring Monkey mặc định):** cùng chú khỉ Barbary macaque trước cảng Gibraltar gồm **cầm Ly & cầm Điện Thoại** (YOLO11n 1 lượt), *Absolute Cinema*, *Shy/Polite*, *Thinking*, *Shushing*, *Idea*, *Thumbs Up*, *Peace Out*, *Middle Finger*, và 7 biểu cảm mặt (*Angry/khoanh tay*, *Shocked*, *Winking*, *Demonic*, *Freaky Tongue Out*, *Side-Eye*, *Trying Not to Laugh*).
  - **Nhắc hiệu chuẩn lần đầu (First-Run Calibration Prompt):** Tự tô vàng nút `Hiệu chuẩn 2s` và hiện banner nhắc nhẹ ở đáy khung camera (cùng stamp `[B]` trên Desktop) khi chưa hiệu chuẩn, lưu profile riêng cho từng bộ trong `profiles/<pack>_profile.json`.
- **Nhận diện trên CPU**
  - 10 model gọn nhẹ chạy thuần ONNXRuntime / MediaPipe: `FaceLandmarker`, `HandLandmarker` (21 khớp 3D) + **`HaGRIDv2` 34-class Landmark ResMLP ONNX** (khoảng 338 KB, nhận diện 33 cử chỉ tay và `no_gesture`), `PoseLandmarker Full`, `YOLO11n`, `EmotiEffLib` (`enet_b0_8_va_mtl.onnx`), 3 nhánh `LibreFace AU` (`encoder` / `intensity` / `presence`), và **`face-lens` ONNX** (`face_lens_student.onnx`, chỉ chạy khi mở miệng để nhận diện cử chỉ lè lưỡi).
  - `AsyncCVWorker` chạy nhận diện trên luồng riêng. Trên Linux, ứng dụng yêu cầu webcam chạy ở 30 FPS và điều chỉnh bộ đệm cùng chế độ phơi sáng nếu thiết bị hỗ trợ.
  - **Personal Few-Shot Learning (512-dim AU Embedding):** dạy máy học đúng dáng tay hoặc biểu cảm của riêng bạn chỉ trong 2 giây + hiệu chuẩn trạng thái bình thường (`Hiệu chuẩn 2s`).
- **Bộ chọn nguồn Camera & 3 chế độ dùng Camera Điện Thoại:**
  - **Webcam cục bộ:** tự động lọc đúng thiết bị thật (loại bỏ node metadata V4L2), đổi nguồn nóng & đổi độ phân giải trực tiếp (`360p` → `1080p Full HD` + nhập `Rộng × Cao` tùy chỉnh).
  - **Xoay & lật camera ngang/dọc (`↺` / `↻` / `↔` / `↕`):** xoay khung hình `0°`, `90°`, `180°`, `270°` và lật ngang hoặc lật dọc trước khi nhận diện để dùng điện thoại ở bất kỳ hướng ngang dọc nào. Có sẵn nút nhanh ngay trên khung camera (bấm nhãn góc để đặt lại `0°`), trên trang `/phone`, qua `--rotate` / `--flip-v` / `--no-mirror`, hoặc trên Desktop bằng phím **O** (xoay 90°), **H** (lật ngang) và **U** (lật dọc).
  - **Cách A — Dán URL IP/RTSP:** hỗ trợ trực tiếp luồng `http://...` / `rtsp://...` từ IP Webcam, DroidCam, OBS.
  - **Cách B — Quét mã QR trên iPhone hoặc Android** để mở trang `/phone` qua HTTPS. Web Booth tạo mã QR theo địa chỉ mạng của máy tính. Bạn có thể đổi camera trước/sau và chọn độ phân giải ngay trên điện thoại.
  - **Cách C — USB Android 12+ trên Linux** dùng `scrcpy` và `v4l2loopback`. Công cụ tự nhận diện bản phân phối Linux để chọn gói cài đặt phù hợp. Xem danh sách hệ thống hỗ trợ trong [script Android USB](scripts/android_usb_cam.sh).
- **Xuất Camera Ảo (Virtual Camera cho Discord / Zoom / Google Meet / OBS):**
  - Camera ảo phát video HD 16:9 trên luồng riêng với mục tiêu 30 FPS. Có ba bố cục **Góc màn hình**, **Toàn màn hình**, **Chia đôi** và tùy chọn hiển thị Debug.
  - **Linux** dùng `v4l2loopback`. Mặc định, script Android USB dùng `/dev/video10` cho đầu vào và ứng dụng ưu tiên *Meme Booth Cam* hoặc `/dev/video11` cho đầu ra. Số thiết bị có thể khác trên máy của bạn.
  - **Windows / macOS:** tự động cài `pyvirtualcam` khi setup — chỉ cần cài thêm OBS Studio (có sẵn OBS Virtual Camera) rồi chọn *OBS Virtual Camera* trong Discord / Zoom / Meet.
  - Có sẵn tùy chọn **Lật ngang đầu ra (`--virtual-cam-flip`)** trong menu **Cam ảo** (mặc định tối ưu chuẩn chữ xuôi cho người xem bên kia cuộc gọi và đúng chiều gương tự nhiên cho webcam).
- **Giao diện Zine Photo Booth đồng bộ Web & Desktop + Studio giải trí V4:**
  - **Web Booth** mặc định mở tại `http://127.0.0.1:8765` trên máy đang chạy ứng dụng. Web Booth, cửa sổ App không viền (`--app`) và OpenCV Desktop (`--desktop`) đều hỗ trợ **Chia đôi**, **Góc màn hình (PiP)** và **Toàn màn hình**.
  - **Chụp dải ảnh 4 tấm dọc (`Chụp 4 tấm` trên Web / phím `4` trên Desktop):** chuỗi đếm ngược `5s` × 4 lần tạo dáng kèm hiệu ứng chớp màn trập, tự ghép thành dải ảnh dọc phong cách Indie Zine (`640×1920` lưu trong `snapshots/strip_*.png`) và mở ngay khung xem trước + nút **Tải ảnh PNG**.
  - **Hỗ trợ Meme động (`.gif` / `.webp` / `.mp4` / `.webm`):** bộ giải mã `AnimatedMedia` phát mượt meme động đồng bộ trên cả Web Booth (`<img>` / `<video autoplay loop muted>`), cửa sổ Desktop OpenCV và Camera Ảo.
  - **Bảng hiệu ứng âm thanh (Soundboard `SFX`):** tổng hợp âm thanh trực tiếp bằng Web Audio API không cần phụ thuộc ngoài (mặc định tắt để tránh giật mình khi gọi video, hỗ trợ gắn âm thanh tùy chỉnh tại `packs/<pack>/sfx/<meme_id>.(mp3|wav|ogg)`).
  - **Chế độ 2 người cùng lúc (`2 người` trên Web / phím `2` trên Desktop / `--two-people`):** mặc định chỉ nhận diện một người. Khi bật, ứng dụng dùng `num_faces=2`, `num_hands=4`, `num_poses=2`, tách độc lập Người 1 (trái) & Người 2 (phải) và hiển thị đồng thời 2 thẻ meme trên Web Booth, Desktop và Camera Ảo (góc trên trái + trên phải).

## Khởi chạy nhanh (Windows / Linux / macOS)

Toàn bộ ảnh của các bộ meme đã được đóng gói sẵn trong `packs/`. Các script khởi chạy sẽ **tự động cài đặt môi trường Python 3.12 (`.venv`), thư viện và các model AI** ở lần chạy đầu tiên rồi tự mở Web Booth trên trình duyệt:

- **Windows:** double-click `run.bat` (hoặc chạy `run.bat` trong Terminal)
- **macOS:** double-click `run.command` hoặc chạy `./run.sh`
- **Linux:** chạy `./run.sh` (hoặc `python3 run.py`)

### Tự chụp khi giữ dáng

Bạn có thể chọn **2, 3, 5, 10 hoặc 15 giây** (mặc định **3 giây**). Nếu đổi thời gian khi đang đếm ngược, máy sẽ đếm lại từ đầu. Chế độ chụp 4 tấm vẫn đếm 5 giây cho mỗi tấm.

- **Web Booth** — Bấm **▾** cạnh **Chụp ảnh**, chọn thời gian rồi bật **Tự chụp**.
- **Desktop** — Nhấn **Y** để chuyển lần lượt giữa các mức thời gian và **A** để bật hoặc tắt tự chụp.

Khi máy nhận ra tư thế, giữ nguyên dáng đến hết đếm ngược. Ứng dụng lưu một ảnh vào `snapshots/`. Để chụp tiếp, hãy đổi dáng hoặc thả tay, chờ máy bỏ khóa rồi tạo lại dáng.

Tự chụp mặc định tắt và tạm dừng khi xem thử, hiệu chuẩn hoặc dạy mẫu. Bạn vẫn có thể chụp thủ công bằng **Chụp ảnh** hoặc phím **S**.

### Đổi ngôn ngữ

Giao diện mặc định dùng tiếng Anh. Để mở bằng tiếng Việt, chạy `python3 run.py --lang vi` hoặc `run.bat --lang vi` trên Windows.

- **Web Booth và cửa sổ App** — Chọn **Tiếng Việt** hoặc **English** cạnh bộ chọn meme. Các tab đang kết nối với cùng một phiên sẽ đổi theo.
- **Desktop OpenCV** — Nhấn **L** để chuyển qua lại giữa hai ngôn ngữ.
- **Camera điện thoại** — Trang `/phone` mở theo ngôn ngữ hiện tại của máy tính. Dùng menu trên điện thoại để đổi riêng mà không làm gián đoạn luồng camera.

Đổi ngôn ngữ không làm mất dữ liệu hiệu chuẩn hay các mẫu đã dạy. Thông báo trong terminal luôn dùng tiếng Anh.

### Điều chỉnh FPS nhận diện

Trong **Web Booth** hoặc cửa sổ **App**, mở **Tùy chọn → FPS nhận diện** để chọn **15**, **24**, **30** hoặc **Không giới hạn** (mặc định). Trên **Desktop OpenCV**, nhấn **I** để chuyển lần lượt giữa các mức. Lựa chọn có hiệu lực ngay và được lưu cho lần mở sau.

![Menu Tùy chọn với mức 24 FPS được chọn và chỉ số CAM, AI bên dưới](docs/screenshots/options-vi.png)

Thử **15 FPS** để giảm tải CPU. Nếu máy bỏ sót cử chỉ nhanh, hãy tăng lên **24** hoặc **30 FPS**. Giới hạn này chỉ áp dụng cho nhận diện. Trong **Tùy chọn** hoặc khi bật Debug, **CAM** cho biết FPS đầu vào và **AI** cho biết FPS nhận diện thực tế.

Để dùng mức khác cho một lần chạy, dùng `python3 run.py --cv-fps 15` hoặc `run.bat --cv-fps 15` trên Windows. Tham số `--cv-fps` được ưu tiên hơn mức đã lưu khi khởi động. Dùng `--cv-fps 0` để bỏ giới hạn cho phiên này.

### Các tùy chọn dòng lệnh

Thay từng mục `<...>`, kể cả hai dấu ngoặc, bằng giá trị trên máy bạn. Dùng số thứ tự webcam cho `<CAMERA_INDEX>` (mặc định là `0`), URL luồng video do ứng dụng camera cung cấp cho `<CAMERA_URL>` và đường dẫn thiết bị đầu ra Linux cho `<VCAM_DEVICE>`.

```bash
python3 run.py                                      # Mặc định: mở Web Booth (bộ Classic 27)
python3 run.py --pack thinking_monkey               # Mở thẳng bộ Thinking Monkey (17+1)
python3 run.py --app                                # Mở cửa sổ App riêng không viền (Chrome/Edge)
python3 run.py --desktop                            # Mở cửa sổ Desktop OpenCV
python3 run.py --no-open                            # Chạy server Web không tự mở trình duyệt
python3 run.py --width 1920 --height 1080           # Chỉ định độ phân giải webcam khởi đầu
python3 run.py --cv-fps 15                          # Giới hạn nhận diện ở 15 FPS để giảm tải CPU
python3 run.py --camera "<CAMERA_INDEX>"            # Chọn webcam theo số thứ tự
python3 run.py --camera-url "<CAMERA_URL>"          # Mở luồng HTTP hoặc RTSP
python3 run.py --rotate 90                          # Xoay camera theo chiều kim đồng hồ (0, 90, 180 hoặc 270)
python3 run.py --flip-v                             # Lật dọc khung hình camera
python3 run.py --no-mirror                          # Tắt lật gương ngang camera
python3 run.py --phone-port 8766                    # Đổi cổng HTTPS cho Camera ĐT (/phone)
python3 run.py --virtual-cam                        # Bật sẵn Camera ảo (Discord/Zoom/Meet/OBS)
python3 run.py --virtual-cam-mode overlay           # Bố cục Camera ảo (auto/overlay/takeover/split)
python3 run.py --virtual-cam-device "<VCAM_DEVICE>" # Chọn đầu ra v4l2loopback trên Linux
python3 run.py --virtual-cam-flip                   # Lật ngang đầu ra Camera ảo
python3 run.py --two-people                         # Bật sẵn chế độ nhận diện 2 người cùng lúc
python3 run.py --no-face-memes                      # Chỉ dùng 21 meme tay/cơ thể/cầm ly
python3 run.py --debug                              # Hiện khung xương, cử chỉ, cảm xúc, AU & khung YOLO
python3 run.py --setup-only                         # Cài thư viện, tải model AI và kiểm tra ảnh có sẵn
```

### Mẹo dùng Camera Điện Thoại

- **Cách B (QR Web)** — Kết nối điện thoại và máy tính vào cùng mạng Wi-Fi. Nếu UFW chặn kết nối, thay `<PHONE_IP>` bằng địa chỉ IP của điện thoại trên mạng Wi-Fi này. Nếu bạn đã đổi `--phone-port`, thay `8766` bằng cổng trong địa chỉ `/phone` cạnh mã QR.

  ```bash
  sudo ufw allow in from "<PHONE_IP>" to any port 8766 proto tcp
  ```

  Kiểm tra địa chỉ trên điện thoại có khớp với địa chỉ Web Booth hiển thị trước khi tiếp tục qua cảnh báo chứng chỉ cục bộ. Sau đó bấm **Bật & phát camera về PC**.
- **Cách C (USB Android 12+ → Linux):** Bật **USB Debugging** trên điện thoại, cắm cáp USB, sau đó bấm nút **`Cài gói (...)`** / **`Bật USB Cam`** ngay trong menu **Nguồn Camera → URL & USB**, hoặc chạy độc lập:
  ```bash
  ./scripts/android_usb_cam.sh --install   # Tự nhận distro & cài scrcpy (>=2.5), adb, v4l2loopback
  ./scripts/android_usb_cam.sh             # Dùng camera trước với thiết lập mặc định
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
