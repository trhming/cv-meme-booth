# Meme Booth — Bộ lọc meme theo thời gian thực

[English](README.md) · **Tiếng Việt**

Meme Booth nhận diện cử chỉ, tư thế và biểu cảm qua webcam hoặc camera điện thoại. Bạn có thể chuyển giữa **Bộ Cổ Điển** (27 meme), **Thinking Monkey** (17 meme) và **Bộ Mèo** (29 meme) ngay khi camera đang chạy. Mặc định, ứng dụng xử lý hình ảnh trên CPU của máy. Trên Windows, bạn có thể [thử tăng tốc bằng GPU](#tăng-tốc-bằng-gpu-và-npu). FPS thực tế phụ thuộc vào camera, độ phân giải và cấu hình máy.

## Hướng dẫn nhanh cho lần đầu sử dụng

### Tải và cài đặt

Đã cài Meme Booth? Xem [cách cập nhật](#kiểm-tra-cập-nhật) để giữ lại ảnh đã chụp và các mẫu đã dạy.

1. Mở [GitHub Releases](https://github.com/trhming/cv-meme-booth/releases). Tìm bản có nhãn **Latest**, mở phần **Assets** rồi chọn **Source code (zip)**.
2. Nếu chưa có bản ổn định, hãy [tải ZIP từ nhánh `main`](https://github.com/trhming/cv-meme-booth/archive/refs/heads/main.zip). Đây là bản đang phát triển, có thể chứa những thay đổi chưa phát hành.
3. Giải nén toàn bộ tệp ZIP vào một thư mục mới. Mở thư mục chứa `run.py` rồi chạy tệp tương ứng với hệ điều hành của bạn.

| Hệ điều hành | Cách mở Meme Booth |
| --- | --- |
| Windows | Nhấp đúp vào `run.bat`. |
| macOS | Nhấp đúp vào `run.command`. |
| Linux | Mở Terminal trong thư mục dự án và chạy `bash run.sh`. |

> Trên macOS, nếu không mở được `run.command` bằng cách nhấp đúp, hãy mở Terminal trong cùng thư mục và chạy `bash run.sh`.

Lần đầu chạy cần có Internet để cài thư viện và tải mô hình nhận diện. Giữ cửa sổ dòng lệnh mở và chờ trình duyệt tự mở Web Booth. Nếu trình duyệt chưa mở sau khi khởi động xong, vào [Web Booth trên máy này](http://127.0.0.1:8765) theo địa chỉ mặc định.

Để cài đặt và kiểm tra các tệp mà không mở camera, chạy `run.bat --setup-only` trong Command Prompt trên Windows hoặc `bash run.sh --setup-only` trong Terminal trên macOS hoặc Linux.

### Chụp tấm ảnh meme đầu tiên

1. **Chọn ngôn ngữ và camera.** Đổi **English** thành **Tiếng Việt** ở thanh trên cùng. Nếu hình hiển thị chưa đúng, bấm vào tên camera để chọn webcam khác.
2. **Hiệu chuẩn khi có lời nhắc.** Ngồi tự nhiên, hạ tay, bấm **Hiệu chuẩn ngay (2s)** và giữ yên trong 2 giây.
3. **Thử meme Peace Out.** Giữ nguyên **Bộ Cổ Điển** mặc định. Giơ ngón trỏ và ngón giữa thành chữ V trong khung hình cho đến khi meme xuất hiện.
4. **Bấm Chụp ảnh.** Ảnh được lưu dưới dạng JPG trong thư mục `snapshots/` của dự án. Muốn rảnh tay khi tạo dáng, bấm **▾** cạnh **Chụp ảnh**, chọn thời gian rồi bật **Tự chụp**.

Muốn thử tư thế khác? Bấm **Hướng dẫn** bên trái **Tùy chọn** để xem các dáng của bộ meme đang chọn. Nhấn **Esc** để đóng bảng rồi làm theo hình mẫu.

Muốn dùng meme khi gọi video? [Xem cách bật cam ảo cho Discord, Zoom và Google Meet](#cam-ảo).

![Web Booth nhận diện tư thế Absolute Cinema trong chế độ Chia đôi](docs/screenshots/web-booth.png)

## Kiểm tra cập nhật

Trong Web Booth hoặc cửa sổ App, chọn **Tùy chọn → Kiểm tra cập nhật**. Chỉ khi bạn bấm nút này, ứng dụng mới liên hệ GitHub để kiểm tra phiên bản. Bạn sẽ thấy phiên bản đang dùng và liên kết đến trang tải nếu có bản ổn định mới hơn. Ứng dụng bỏ qua bản nháp, bản thử nghiệm và các commit riêng lẻ trên `main`.

Nếu cài bằng ZIP, hãy tắt Meme Booth, tải **Source code (zip)** từ trang phát hành và giải nén vào thư mục mới. Chép `profiles/` và `snapshots/` từ thư mục cũ sang để giữ dữ liệu hiệu chuẩn, mẫu đã dạy và ảnh đã chụp. Nếu dùng camera điện thoại trên cùng máy tính, bạn có thể chép thêm `certs/`. Mở bản mới như bình thường và giữ thư mục cũ cho đến khi kiểm tra xong.

## Ảnh demo

Chọn ảnh để xem kích thước đầy đủ. Tên camera và chỉ số FPS trong ảnh chỉ để minh họa. Trong bảng **Hướng dẫn**, chọn **Xem thử** để xem meme hoặc **Dạy 2 giây** để ghi lại tư thế của bạn. Trên Desktop, nhấn **G** để mở bảng hướng dẫn và **K** để đổi bộ meme.

| Bộ Cổ Điển · Ảnh phiên bản 21 meme | Thinking Monkey · 17 tư thế |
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
  - **Bộ Mèo** (`cat`) có 29 meme. Thử cầm ly hoặc điện thoại, làm dấu Rock On, giả vờ gọi điện hoặc nháy mắt. Khi bạn không tạo dáng, Zazu sẽ xuất hiện. Bộ này có ảnh động mèo xoay OIIA và hiệu ứng âm thanh riêng cho một số meme.
  - **Nhắc hiệu chuẩn lần đầu (First-Run Calibration Prompt):** Tô vàng nút **Tùy chọn → Hiệu chuẩn 2s** và hiện banner nhắc nhẹ ở đáy khung camera (cùng stamp `[B]` trên Desktop) khi chưa hiệu chuẩn, lưu profile riêng cho từng bộ trong `profiles/<pack>_profile.json`.
  - **Tự tạo bộ meme mới (Pack Spec v2):** Chỉ cần thêm thư mục `packs/<pack_id>/` theo đúng [quy chuẩn Pack Spec v2](packs/PACK_SPEC.md) (thuần JSON với thư viện trigger sẵn có và tùy chọn đồ vật YOLO COCO, hoặc thêm file `rules.py` tùy chọn) — không cần chỉnh sửa các file code bên ngoài.
- **Nhận diện trên CPU và tùy chọn tăng tốc bằng GPU**
  - 10 model gọn nhẹ chạy thuần ONNXRuntime / MediaPipe: `FaceLandmarker`, `HandLandmarker` (21 khớp 3D) + **`HaGRIDv2` 34-class Landmark ResMLP ONNX** (khoảng 338 KB, nhận diện 33 cử chỉ tay và `no_gesture`), `PoseLandmarker Full`, `YOLO11n`, `EmotiEffLib` (`enet_b0_8_va_mtl.onnx`), 3 nhánh `LibreFace AU` (`encoder` / `intensity` / `presence`), và **`face-lens` ONNX** (`face_lens_student.onnx`, chỉ chạy khi mở miệng để nhận diện cử chỉ lè lưỡi).
  - `AsyncCVWorker` chạy nhận diện trên luồng riêng. Trên Linux, ứng dụng yêu cầu webcam chạy ở 30 FPS và điều chỉnh bộ đệm cùng chế độ phơi sáng nếu thiết bị hỗ trợ.
  - **Personal Few-Shot Learning (512-dim AU Embedding):** dạy máy học đúng dáng tay hoặc biểu cảm của riêng bạn chỉ trong 2 giây + hiệu chuẩn trạng thái bình thường (`Hiệu chuẩn 2s`).
- **Bộ chọn nguồn Camera & 3 chế độ dùng Camera Điện Thoại:**
  - **Webcam cục bộ:** tự động lọc đúng thiết bị thật (loại bỏ node metadata V4L2), đổi nguồn nóng & đổi độ phân giải trực tiếp (`360p` → `1080p Full HD` + nhập `Rộng × Cao` tùy chỉnh).
  - **Xoay & lật camera ngang/dọc (`↺` / `↻` / `↔` / `↕`):** xoay khung hình `0°`, `90°`, `180°`, `270°` và lật ngang hoặc lật dọc trước khi nhận diện để dùng điện thoại ở bất kỳ hướng ngang dọc nào. Trên Web Booth, nhóm nút nằm ở hàng công cụ thứ hai, giữa các chế độ nhận diện và **Hướng dẫn**. Mỗi lần bấm ↺ hoặc ↻, camera xoay 90°. Bấm vào số đo góc để về `0°` và giữ nguyên các tùy chọn lật. Bạn cũng có thể chỉnh hướng trên trang `/phone`, qua `--rotate` / `--flip-v` / `--no-mirror`, hoặc trên Desktop bằng phím **O** (xoay 90°), **H** (lật ngang) và **U** (lật dọc).
  - **Cách A — Dán URL IP/RTSP:** hỗ trợ trực tiếp luồng `http://...` / `rtsp://...` từ IP Webcam, DroidCam, OBS.
  - **Cách B — Quét mã QR trên iPhone hoặc Android** để mở trang `/phone` qua HTTPS. Web Booth tạo mã QR theo địa chỉ mạng của máy tính. Bạn có thể đổi camera trước/sau và chọn độ phân giải ngay trên điện thoại. Cả ba mức chất lượng đều tự đổi theo chiều camera. Ví dụ, ở mức HD, điện thoại gửi tối đa 1280×720 khi quay ngang hoặc 720×1280 khi quay dọc. Kích thước thực gửi hiển thị trên điện thoại có thể nhỏ hơn để giữ đúng tỷ lệ khung hình hoặc tránh phóng to ảnh gốc.
  - Điện thoại và Web Booth đều hiển thị trọn khung hình. Ở chế độ **Chia đôi**, khi quay dọc, khung camera trên PC thu hẹp lại bên cạnh meme. Khi điện thoại nằm ngang và không đủ chỗ bên dưới, các nút điều khiển nằm cạnh khung xem trước.
  - **Cách C — USB Android 12+ trên Linux** dùng `scrcpy` và `v4l2loopback`. Công cụ tự nhận diện bản phân phối Linux để chọn gói cài đặt phù hợp. Xem danh sách hệ thống hỗ trợ trong [script Android USB](scripts/android_usb_cam.sh).
- **[Cam ảo](#cam-ảo)** — Phát hình camera kèm meme vào cuộc gọi mà không hiện các nút điều khiển. Cam ảo phát hình 1280×720 với mục tiêu 30 FPS, tùy cấu hình máy. Bạn có thể chọn **Theo bố cục hiện tại**, **Góc màn hình**, **Toàn màn hình** hoặc **Chia đôi** và bật **Kèm khung xương Debug trên cam ảo**. Trên Desktop, nhấn **V** để bật hoặc tắt.
- **Giao diện Zine Photo Booth đồng bộ Web & Desktop + Studio giải trí V4:**
  - **Web Booth** mặc định mở tại `http://127.0.0.1:8765` trên máy đang chạy ứng dụng. Web Booth, cửa sổ App không viền (`--app`) và OpenCV Desktop (`--desktop`) đều hỗ trợ **Chia đôi**, **Góc màn hình (PiP)** và **Toàn màn hình**.
  - **Chụp dải ảnh 4 tấm dọc (`Chụp 4 tấm` trên Web / phím `4` trên Desktop):** chuỗi đếm ngược `5s` × 4 lần tạo dáng kèm hiệu ứng chớp màn trập, tự ghép thành dải ảnh dọc phong cách Indie Zine (`640×1920` lưu trong `snapshots/strip_*.png`) và mở ngay khung xem trước + nút **Tải ảnh PNG**.
  - **Hỗ trợ Meme động (`.gif` / `.webp` / `.mp4` / `.webm`):** bộ giải mã `AnimatedMedia` phát mượt meme động đồng bộ trên cả Web Booth (`<img>` / `<video autoplay loop muted>`), cửa sổ Desktop OpenCV và Camera Ảo.
  - **Hiệu ứng âm thanh** — Bấm **Âm thanh** trong Web Booth để bật tiếng meme, tiếng đếm ngược và tiếng màn trập. Mặc định, âm thanh tắt. Để thay âm thanh tổng hợp, đặt tệp MP3, WAV hoặc OGG tại `packs/<pack>/sfx/<meme_id>.<ext>`. Thay các phần trong ngoặc nhọn bằng tên thư mục bộ meme, mã meme trong manifest và phần mở rộng viết thường.
  - **Chế độ 2 người cùng lúc (`Tùy chọn → 2 người` trên Web / phím `2` trên Desktop / `--two-people`):** mặc định chỉ nhận diện một người. Khi bật, ứng dụng dùng `num_faces=2`, `num_hands=4`, `num_poses=2`, tách độc lập Người 1 (trái) & Người 2 (phải) và hiển thị đồng thời 2 thẻ meme trên Web Booth, Desktop và Camera Ảo (góc trên trái + trên phải).

## Hướng dẫn chi tiết

### Cam ảo

Trong Meme Booth, chọn webcam hoặc camera điện thoại để lấy hình. Trong Discord, Zoom hoặc Google Meet, chọn **cam ảo** để người bên kia thấy cả bạn và meme. Nếu chỉ muốn chụp ảnh, bạn có thể bỏ qua phần này.

#### Thiết lập lần đầu

| Hệ điều hành | Cách thiết lập | Camera cần chọn trong cuộc gọi |
| --- | --- | --- |
| Windows | Cài [OBS Studio](https://obsproject.com/download). Bạn có thể để OBS đóng khi dùng Meme Booth. | **OBS Virtual Camera** |
| Windows không dùng OBS | Tải và giải nén [Unity Capture](https://github.com/schellingb/UnityCapture#installation), mở thư mục `Install` rồi chạy `Install.bat`. | **Unity Video Capture** |
| macOS | Cài [OBS Studio](https://obsproject.com/download). Mở OBS, bấm **Start Virtual Camera**, cấp quyền nếu được hỏi, rồi bấm **Stop Virtual Camera** và thoát OBS. | **OBS Virtual Camera** |
| Linux | Mở **Cam ảo** trong Meme Booth. Nếu thấy **Cài v4l2loopback** hoặc **Nạp cam ảo**, bấm nút đó và xác nhận quyền quản trị khi được hỏi. | Thường là **Meme Booth Cam** |

Trên Windows và macOS, trình khởi chạy tự cài [pyvirtualcam](https://github.com/letmaik/pyvirtualcam#installation) để gửi hình đến camera ảo đã cài. Bạn chỉ cần chọn một cách thiết lập trên Windows.

#### Khi gọi video

1. Mở Meme Booth và kiểm tra xem bạn đã thấy hình từ camera chưa. Bấm **Cam ảo** trên thanh công cụ.
2. Trong **Bố cục phát**, chọn **Chia đôi** để đặt bạn và meme cạnh nhau hoặc **Góc màn hình** để hiện meme nhỏ trên hình camera.
3. Bấm **Bật camera ảo** nếu chưa thấy **Cam ảo · BẬT**. Giữ Meme Booth chạy trong suốt cuộc gọi.
4. Trong ứng dụng gọi video, mở phần cài đặt video và chọn camera theo bảng trên. Giơ tay hình chữ V với Bộ Cổ Điển để kiểm tra meme trong khung xem trước.
5. Khi dùng xong, mở **Cam ảo** và bấm **Tắt camera ảo**.

**Nền mờ hai bên** được bật mặc định. Khi quay dọc, cam ảo dùng chính hình ảnh đang phát để tạo nền mờ, tối nhẹ ở hai bên. Hình ở giữa vẫn rõ nét. Bạn có thể bỏ chọn **Cam ảo → Nền mờ hai bên** ngay trong cuộc gọi để trở lại viền đen. Tùy chọn này giữ nguyên hình quay ngang và ô meme.

**Không thấy cam ảo?** Mở lại ứng dụng gọi video hoặc tải lại trang cuộc gọi sau khi bật cam ảo. Nếu dùng OBS, kiểm tra xem OBS đã ngừng phát chưa. Trên Mac, xem [cách cấp quyền cho camera ảo của OBS](https://obsproject.com/kb/virtual-camera-troubleshooting).

**Chữ bị ngược trong khung xem trước?** Hỏi người bên kia xem chữ có đúng chiều không trước khi bật **Lật ngang đầu ra** (`--virtual-cam-flip`, mặc định tắt). Một số ứng dụng chỉ lật hình bạn tự xem.

Trên Linux, mặc định Meme Booth ưu tiên `/dev/video11` cho đầu ra cam ảo và dùng `/dev/video10` cho đầu vào Android USB. Số thiết bị thực tế có thể khác.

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

### Tăng tốc bằng GPU và NPU

Trong Web Booth hoặc cửa sổ **App**, mở **Tùy chọn → Bộ xử lý AI** rồi chọn **CPU**, **Kết hợp** (Hybrid), **Full GPU** hoặc **Tự động**. Tích **Dùng NPU (thử nghiệm)** (**Dùng Core ML (thử nghiệm)** trên Apple Silicon) để chuyển các model đạt yêu cầu sang bộ tăng tốc. Ô này mặc định tắt. Khi mở bình thường, ứng dụng dùng lại kết quả đã lưu hoặc tự dò thiết bị và môi trường chạy tương thích dưới nền. Bước này chưa đo hiệu năng model. Nếu không tìm thấy thiết bị hoặc môi trường chạy phù hợp, bạn sẽ không thể tích ô này.

Lần đầu bạn tích ô khi chưa có kết quả, ứng dụng chuẩn bị gói chuyển đổi cho AMD nếu cần rồi kiểm tra bốn model chính dưới nền. Bạn có thể tiếp tục sử dụng ứng dụng và xem tiến trình trong Tùy chọn. Khi có model đạt yêu cầu và nạp thành công, ứng dụng bật tăng tốc và lưu lựa chọn này riêng với chế độ chính. Nếu thiết lập thất bại, chế độ chính vẫn hoạt động và bạn có thể tích lại để thử lại. Bạn vẫn có thể dùng `--npu` để thiết lập trước khi mở ứng dụng hoặc `--setup-only --npu` để chỉ thiết lập.

Nếu nút **Kết hợp** bị mờ trên Windows, chạy `run.bat --backend directml` để cài DirectML và mở ứng dụng. Trình khởi chạy cài DirectML vào thư mục riêng trong `.venv` và giữ nguyên bản ONNX Runtime cho CPU. Để cài đặt và kiểm thử mà không mở camera, chạy hai lệnh sau trong Command Prompt:

```bat
run.bat --setup-only --backend directml
.venv\Scripts\python.exe tests\test_detector.py --directml
```

Lệnh đầu kiểm tra thư viện DirectML. Lệnh thứ hai yêu cầu DirectML hoạt động khi nhận diện các ảnh mẫu, sau đó dừng tiến trình GPU thử nghiệm để kiểm tra khả năng chuyển về CPU. Các tham số sau được ưu tiên hơn lựa chọn đã lưu cho một lần khởi chạy:

- `--backend cpu` (mặc định ban đầu) chạy toàn bộ model trên CPU.
- `--backend directml` chọn chế độ **Kết hợp**. GPU xử lý YOLO11n, EmotiEffLib, bộ mã hóa LibreFace và model nhận diện lè lưỡi khi mở miệng. MediaPipe, HaGRIDv2 và hai model nhỏ đo cường độ và sự hiện diện của AU vẫn chạy trên CPU. Một số phép tính trong model GPU cũng có thể chạy trên CPU.
- `--backend full-gpu` chuyển thêm phần phát hiện và xác định các điểm mốc trên mặt, tay, cơ thể cùng model tính biểu cảm khuôn mặt sang GPU. Chế độ thử nghiệm này có thể cho kết quả khác MediaPipe khi bạn di chuyển vì dùng thuật toán theo dõi riêng. CPU vẫn cắt ảnh, làm mượt chuyển động, chạy các model nhỏ như HaGRIDv2, xử lý camera và dựng hình. Full GPU giải phóng các model xác định điểm mốc trên CPU sau khi xử lý thành công khung hình đầu tiên.
- `--backend auto` dùng Kết hợp khi đã cài DirectML trên Windows, nếu không sẽ dùng CPU.
- Thêm `--npu` hoặc `--no-npu` để bật hoặc tắt NPU cho một lần chạy. Ví dụ, `run.bat --backend full-gpu --npu` giữ Full GPU cho các model còn lại. Cú pháp cũ `--backend npu` chọn CPU và bật NPU.

Để bật **Full GPU** và kiểm thử mà không mở camera, chạy hai lệnh dưới đây rồi mở lại ứng dụng. Trình khởi chạy cài công cụ chuyển đổi riêng trong `.venv` và tạo 7 model ONNX ngay trên máy từ các file `.task` có sẵn. Nếu thay file `.task`, hãy chạy lại lệnh cài đặt.

```bat
run.bat --setup-only --backend full-gpu
.venv\Scripts\python.exe tests\test_detector.py --full-gpu
```

#### Hỗ trợ backend NPU

Ở chế độ Kết hợp và Full GPU, ứng dụng có thể chạy song song bộ mã hóa LibreFace và EmotiEffLib khi một model chạy trên NPU và model còn lại trên DirectML. Mức tăng tốc tùy thuộc phần cứng.

| Hệ điều hành | Phần cứng | Provider |
| --- | --- | --- |
| Windows | AMD Ryzen AI | `VitisAIExecutionProvider` (Windows ML) |
| Windows | Intel Core Ultra | `OpenVINOExecutionProvider` (Windows ML hoặc runtime đã cài) |
| Windows | Snapdragon X | `QNNExecutionProvider` (Windows ML hoặc runtime đã cài) |
| Linux | Intel Core Ultra | `OpenVINOExecutionProvider` |
| Linux | AMD Ryzen AI | `VitisAIExecutionProvider` |
| macOS | Apple Silicon | `CoreMLExecutionProvider` (CPU và Neural Engine) |

Để kiểm chứng các model trên NPU và chạy kiểm thử mà không mở camera:

```bash
# Windows Command Prompt
run.bat --setup-only --npu
.venv\Scripts\python.exe tests\test_detector.py --npu

# Linux / macOS
python3 run.py --setup-only --npu
.venv/bin/python tests/test_detector.py --npu
```

Trình thiết lập kiểm tra từng model ONNX chính trong tiến trình riêng. Thêm `--include-landmarks` để xuất và kiểm tra ba nhóm độc lập. Nhóm mặt gồm phát hiện, xác định điểm mốc và tính biểu cảm. Nhóm tay và nhóm cơ thể mỗi nhóm gồm phát hiện và xác định điểm mốc. Chỉ nhóm có tất cả model đạt yêu cầu mới chuyển sang NPU. Các nhóm còn lại giữ chế độ chính. Khi suy luận lỗi, ứng dụng thử lại trên cùng khung hình. Nếu model đã chạy và không phát hiện đối tượng, ứng dụng dùng luôn kết quả đó. Ứng dụng dùng hai nhóm ảnh riêng để hiệu chuẩn và kiểm tra. Báo cáo `profiles/npu-v1.json` ghi sai lệch tương đối lớn nhất, độ trễ trung vị và phân vị 95 (P95) qua 20 lượt đo cho mỗi bộ xử lý. Các số đo này chưa tính thời gian truyền dữ liệu sang tiến trình riêng. Chạy lại thiết lập sau khi đổi driver, thư viện suy luận hoặc model. Máy cần có trình điều khiển và thư viện tương thích. Trên Apple Silicon, Core ML có thể phân bổ công việc cho CPU hoặc Neural Engine.

Để kiểm tra lại từng nhóm đã xuất mà không chạy lại các model chính, dùng Python trong môi trường của dự án. Ví dụ, chạy `python -m meme_filter.npu --include-landmarks --models hand_detector.onnx hand_landmarks_detector.onnx` cho nhóm tay. Báo cáo giữ cả số đo và lý do loại model. Sai số tương đối đo độ lệch dữ liệu đầu ra của model, không phải tỷ lệ nhận sai cử chỉ.

Với AMD Vitis AI, chế độ CPU có thể chuyển một phần YOLO11n sang NPU. CPU vẫn xử lý khối attention và giải mã khung vật thể. Chế độ Kết hợp và Full GPU giữ YOLO trên DirectML để tránh chuyển phần việc đó về CPU. Vì vậy số model hỗ trợ có thể thay đổi theo chế độ chính.

NPU và GPU dùng hai tiến trình riêng nên có thể tốn thêm RAM. Khi chuyển model sang NPU, ứng dụng giải phóng phiên chạy model đó trên CPU và DirectML. Nếu một model lỗi, ứng dụng thử lại dữ liệu đó bằng chế độ chính. Nếu cả tiến trình gặp sự cố hoặc quá thời gian chờ, tất cả model trên tiến trình đó cùng chuyển về chế độ chính. Bỏ tích để chủ động trả các model về chế độ đó. Nếu DirectML lỗi, CPU sẽ tiếp nhận phần việc của GPU. Khung hình đầu sau khi chuyển có thể chậm hơn trong lúc nạp lại model. Hiệu năng phụ thuộc vào phần cứng và trình điều khiển.

#### Thử nghiệm landmark ngoại tuyến (AMD, Windows)

Khi đã xuất các model landmark và có Vitis AI cùng DirectML hoạt động, lập trình viên có thể dùng [tune_landmarks.py](scripts/tune_landmarks.py) để chạy AdaRound trên ảnh mẫu của dự án. Thay `<quark-packages>` bằng thư mục gói riêng chứa AMD Quark 0.10, PyTorch CPU, ONNX 1.17, ONNX Runtime 1.22.1 và các thư viện phụ thuộc. Có thể lặp lại `--quark-dir` theo thứ tự ưu tiên nếu dùng nhiều thư mục. Giữ các gói này tách biệt với môi trường chạy ứng dụng.

```bat
.venv\Scripts\python.exe scripts\tune_landmarks.py prepare hand
.venv\Scripts\python.exe scripts\tune_landmarks.py train hand --iterations 100 --cut 24 --quark-dir "<quark-packages>"
set "TRIAL=.venv\landmark-trials\hand_landmarks_detector.aug-cut24-100.onnx"
.venv\Scripts\python.exe scripts\tune_landmarks.py check hand --candidate "%TRIAL%"
.venv\Scripts\python.exe scripts\tune_landmarks.py split hand --candidate "%TRIAL%"
```

Chọn `hand` hoặc `pose`. Ví dụ trên giữ FP32 từ node 24 trở đi. Bỏ `--cut` để tinh chỉnh tất cả các lớp được hỗ trợ. Giới hạn mặc định là 100 vòng mỗi lớp. `check` so sánh với CPU trên tập ảnh riêng và các biến thể đổi độ sáng hoặc dịch ảnh. Khi báo cáo đạt yêu cầu, `split` so sánh DirectML với phương án phát hiện bằng DirectML và chạy landmark bằng Vitis AI ở 30 FPS mô phỏng. Model thử và báo cáo JSON nằm trong `.venv/landmark-trials/`. Các lệnh này giữ nguyên lựa chọn model của ứng dụng.

Để đo phương án dùng GPU kiểm tra lại dự đoán bàn tay, chạy `.venv\Scripts\python.exe scripts\tune_landmarks.py guard hand --candidate "%TRIAL%"` trong cùng cửa sổ Command Prompt. Thử nghiệm ngoại tuyến này kiểm tra model trên tiến trình NPU riêng rồi dùng DirectML xử lý lại cùng vùng ảnh khi điểm có tay nằm trong khoảng 0,50–0,60 hoặc điểm trái/phải của tay đã phát hiện nằm trong khoảng 0,425–0,575. Script so sánh với DirectML, lưu các trường hợp khác CPU trên ảnh biến đổi vào `.venv/landmark-trials/*.guard.json` và giữ nguyên model trong ứng dụng.

**Theo dõi tay với CPU + NPU trên Windows dùng AMD.** Repo đã kèm [model tay tinh chỉnh](licenses/hand-landmarks.md). Chọn CPU rồi tích **Dùng NPU (thử nghiệm)** hoặc chạy `run.bat --setup-only --npu`. Khi có model chính đạt yêu cầu trên Vitis AI, ứng dụng tự xuất hai model tay từ gói MediaPipe đã tải, kiểm tra model tinh chỉnh cùng cơ chế chạy lại trên CPU và lưu kết quả riêng cho máy vào `models/hand_landmarks_tuned_v1.json`. Nếu LibreFace AU, YOLO11n và model điểm mốc tay đều đạt, bạn sẽ thấy ba model hoạt động. Nếu bước kiểm tra tay thất bại, các model khác đã đạt vẫn dùng được. Bạn không cần cài công cụ huấn luyện.

Chọn CPU và bật **Dùng NPU (thử nghiệm)**. Với video một người, CPU tìm lòng bàn tay, NPU xác định điểm mốc tay song song với quá trình xử lý mặt và tư thế. CPU kiểm tra lại các vùng ảnh có điểm sát ngưỡng. Nếu toàn bộ nhóm tay đã đạt chuẩn NPU, ứng dụng ưu tiên nhóm đó. Khi thiếu file, model không còn phù hợp hoặc theo dõi tay gặp lỗi, ứng dụng dùng MediaPipe. Kết hợp, Full GPU, Tự động, ảnh tĩnh và chế độ hai người giữ cách xử lý hiện tại.

[benchmark_cpu_npu.py](scripts/benchmark_cpu_npu.py) phát lại hai ảnh tĩnh 720p ở mức mục tiêu 15 và 30 FPS trên Windows với hồ sơ tạm. Chạy `.venv\Scripts\python.exe scripts\benchmark_cpu_npu.py cpu`, sau đó thay `cpu` bằng `overlay` trên máy chỉ có bộ mã hóa LibreFace AU và YOLO11n đạt chuẩn NPU. Dùng `hands --candidate "%TRIAL%"` sau khi báo cáo guard đạt yêu cầu hoặc `parallel` với model đã cài trên máy. Cả hai dùng CPU để phát hiện lòng bàn tay và kiểm tra lại dự đoán sát ngưỡng. Bản parallel xử lý tay song song với mặt và tư thế. Thêm `--reverse` để đảo thứ tự các cảnh hoặc `--seconds 4` để thay thời lượng mặc định ba giây mỗi trường hợp. Các file JSON trong `.venv/landmark-trials/` ghi FPS thực tế và thời gian CPU của phần nhận diện cùng tiến trình NPU. Phần trăm CPU tính trên tổng số bộ xử lý logic, không gồm thu hình, dựng hình hay phát video.

### Điều chỉnh FPS nhận diện

Trong **Web Booth** hoặc cửa sổ **App**, mở **Tùy chọn → FPS nhận diện** để chọn **15**, **24**, **30** hoặc **Không giới hạn** (mặc định). Trên **Desktop OpenCV**, nhấn **I** để chuyển lần lượt giữa các mức. Lựa chọn có hiệu lực ngay và được lưu cho lần mở sau.

![Menu Tùy chọn với mức 24 FPS được chọn và chỉ số CAM, AI bên dưới](docs/screenshots/options-vi.png)

Thử **15 FPS** để giảm tải CPU. Nếu máy bỏ sót cử chỉ nhanh, hãy tăng lên **24** hoặc **30 FPS**. Giới hạn này chỉ áp dụng cho nhận diện. Trong **Tùy chọn** hoặc khi bật Debug, **CAM** cho biết FPS đầu vào và **AI** cho biết FPS nhận diện thực tế.

Để dùng mức khác cho một lần chạy, dùng `python3 run.py --cv-fps 15` hoặc `run.bat --cv-fps 15` trên Windows. Tham số `--cv-fps` được ưu tiên hơn mức đã lưu khi khởi động. Dùng `--cv-fps 0` để bỏ giới hạn cho phiên này.

### Giảm tải CPU

Mặc định, cả ba chế độ CPU, Kết hợp và Full GPU đều điều chỉnh tần suất quét YOLO để tìm ly, điện thoại và các vật khác trong video. Khi không phát hiện mặt, tư thế hay bàn tay, YOLO tạm dừng. Nếu thấy mặt hoặc tư thế nhưng chưa thấy bàn tay hay cổ tay, YOLO quét tối đa hai lần mỗi giây. Khi thấy bàn tay hoặc cổ tay của một trong hai người, YOLO quét ngay khi rảnh rồi duy trì nhịp bình thường là một lần mỗi 5 khung hình nhận diện. Chỉ thấy vật trên bàn chưa đủ để kích hoạt meme cầm vật.

Dùng `--always-detect-objects` để giữ nhịp quét bình thường suốt phiên. Khi bật chế độ gỡ lỗi trên ứng dụng hoặc camera ảo đang chạy, hay khi bộ meme dùng quy tắc Python riêng, ứng dụng cũng giữ nhịp này. Các tùy chọn này giữ nguyên FPS đã đặt của camera và camera ảo.

Khi dùng camera ảo hoặc chế độ chia đôi trên Desktop, thử `python3 run.py --cv-fps 15 --opencv-threads 4` (Windows: `run.bat --cv-fps 15 --opencv-threads 4`). Giảm số luồng OpenCV có thể giảm tải CPU nhưng cũng có thể tăng thời gian xử lý mỗi khung hình tùy phần cứng. Mặc định `--opencv-threads 0` giữ cấu hình của OpenCV.

Sau khi cài đặt, chạy `.venv/bin/python -m scripts.benchmark_cpu` (Windows: `.venv\Scripts\python.exe -m scripts.benchmark_cpu`) rồi chạy lại với `--opencv-threads 4`. Công cụ đo ngoại tuyến luôn dùng chế độ CPU với ảnh giả lập 720p, meme tĩnh đi kèm và hồ sơ tạm, không mở camera hay thiết bị đầu ra. So sánh thời gian thực thi trung vị, phân vị 95 và thời gian CPU trung bình của tiến trình (ms/lần gọi) trên cùng máy. Từng bước được đo riêng. MediaPipe nhận ảnh nhiễu với mốc thời gian mô phỏng 15 FPS, từng model ONNX nhận tensor toàn số 0. Kết quả không bao gồm việc đọc ghi thiết bị và không dùng để suy ra phần trăm CPU khi chạy trực tiếp.

### Các tùy chọn dòng lệnh

Thay từng mục `<...>`, kể cả hai dấu ngoặc, bằng giá trị trên máy bạn. Dùng số thứ tự webcam cho `<CAMERA_INDEX>` (mặc định là `0`), URL luồng video do ứng dụng camera cung cấp cho `<CAMERA_URL>` và đường dẫn thiết bị đầu ra Linux cho `<VCAM_DEVICE>`.

```bash
python3 run.py                                      # Mặc định: mở Web Booth (bộ Classic 27)
python3 run.py --pack thinking_monkey               # Mở thẳng bộ Thinking Monkey (17+1)
python3 run.py --pack cat                           # Mở thẳng bộ Mèo (29+1)
python3 run.py --app                                # Mở cửa sổ App riêng không viền (Chrome/Edge)
python3 run.py --desktop                            # Mở cửa sổ Desktop OpenCV
python3 run.py --no-open                            # Chạy server Web không tự mở trình duyệt
python3 run.py --width 1920 --height 1080           # Chỉ định độ phân giải webcam khởi đầu
python3 run.py --cv-fps 15                          # Giới hạn nhận diện ở 15 FPS để giảm tải CPU
python3 run.py --opencv-threads 4                   # Thử 4 luồng OpenCV (mặc định 0 giữ cấu hình thư viện)
python3 run.py --always-detect-objects              # Giữ nhịp quét vật thể ngay cả khi không có người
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

**Đổi điện thoại mà không cần tạo lại mã QR**

Mỗi lần chỉ một điện thoại được phát hình và điều khiển xoay, lật. Nếu máy thứ hai bấm phát, máy đó sẽ nhận thông báo đang có điện thoại khác sử dụng.

1. Bấm **Dừng phát camera** trên điện thoại thứ nhất. Bạn cũng có thể mở menu camera trên PC, chọn **ĐT · QR Web** rồi bấm **Ngắt kết nối điện thoại**. Mã QR vẫn dùng được.
2. Trên điện thoại thứ hai, quét cùng mã QR hoặc dùng trang đã mở rồi bấm **Bật & phát camera về PC**.

Nếu máy thứ nhất mất mạng, sau 2,5 giây không nhận được hình mới, PC sẽ cho phép máy khác kết nối. Để kết nối lại, bấm **Bật & phát camera về PC**.

- **Cách B (QR Web)** — Kết nối điện thoại và máy tính vào cùng mạng Wi-Fi. Nếu UFW chặn kết nối, thay `<PHONE_IP>` bằng địa chỉ IP của điện thoại trên mạng Wi-Fi này. Nếu bạn đã đổi `--phone-port`, thay `8766` bằng cổng trong địa chỉ `/phone` cạnh mã QR.

  ```bash
  sudo ufw allow in from "<PHONE_IP>" to any port 8766 proto tcp
  ```

  Kiểm tra địa chỉ trên điện thoại có khớp với địa chỉ Web Booth hiển thị trước khi tiếp tục qua cảnh báo chứng chỉ cục bộ. Sau đó bấm **Bật & phát camera về PC**.
- **Cách C (USB Android 12+ → Linux):** Bật **USB Debugging** trên điện thoại, cắm cáp USB, sau đó bấm nút **`Cài gói (...)`** / **`Bật USB Cam`** ngay trong menu **Nguồn Camera → URL & USB**. Nếu chỉ cắm một máy, ứng dụng tự chọn máy đó. Nếu cắm nhiều máy, hãy chọn tên mẫu điện thoại trước khi bật camera. Các máy trùng tên có số thứ tự riêng. Cắm thêm máy không làm đổi nguồn đang phát. Để đổi máy, chọn điện thoại khác rồi bấm **Khởi động lại USB**. Nếu rút máy đang phát, hãy chọn máy khác rồi bấm **Bật USB Cam**.

  Khi chạy script trực tiếp, bạn cũng có thể chọn máy theo số thứ tự nếu đang cắm nhiều điện thoại.
  ```bash
  ./scripts/android_usb_cam.sh --install   # Tự nhận distro & cài scrcpy (>=2.5), adb, v4l2loopback
  ./scripts/android_usb_cam.sh             # Dùng camera trước với thiết lập mặc định
  ```

## Kiểm thử & CI

[GitHub Actions](.github/workflows/ci.yml) chạy khi có pull request hoặc khi đẩy mã lên nhánh `main` hay các nhánh khớp với `feat/**`. Bước `fast-tests` không cần tải thêm mô hình. Khi bước này thành công, `integration-tests` chạy toàn bộ kiểm thử, bao gồm nhận diện trên ảnh thật.

```bash
python3 run.py --setup-only
.venv/bin/python tests/test_detector.py --fast   # Kiểm thử nhanh (unit, i18n, ONNX, HTTP, strip, 2P)
.venv/bin/python tests/test_detector.py          # Đầy đủ cả ảnh thật (Linux/macOS)
.venv\Scripts\python.exe tests/test_detector.py  # Windows
```

## Giấy phép và ghi công

- **Mã nguồn** — Phát hành theo [giấy phép MIT](LICENSE).
- **Hình ảnh meme** — Hình ảnh trong `packs/` thuộc về các chủ sở hữu tương ứng và được đính kèm để sử dụng cá nhân, học tập và minh họa.
- **Hiệu ứng âm thanh** — Xem [Nguồn âm thanh](docs/audio-credits.md) để biết từng bản ghi và tên người đăng.
- **Nhận diện lè lưỡi** — Khi cài đặt, ứng dụng tải mô hình `student.onnx` từ [face-lens của snakajima](https://huggingface.co/snakajima/face-lens) theo giấy phép CC BY 4.0.
