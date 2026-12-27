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

1. **Chọn ngôn ngữ và camera.** Đổi **English** thành **Tiếng Việt** ở thanh trên cùng. Nếu hình hiển thị chưa đúng, bấm vào tên camera để chọn webcam khác. Nếu không mở được webcam hoặc luồng IP mới, ứng dụng vẫn giữ nguồn camera hiện tại.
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
- **[Cam ảo](#cam-ảo)** — Phát hình camera kèm meme vào cuộc gọi mà không hiện các nút điều khiển. Cam ảo phát hình với mục tiêu 30 FPS, tùy cấu hình máy. Bạn có thể chọn **Theo bố cục hiện tại**, **Góc màn hình**, **Toàn màn hình** hoặc **Chia đôi** và bật **Kèm khung xương Debug trên cam ảo**. Trên Desktop, nhấn **V** để bật hoặc tắt.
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

Trên Windows và macOS, trình khởi chạy kiểm tra [pyvirtualcam](https://github.com/letmaik/pyvirtualcam#installation) mỗi lần khởi động và tự cài nếu thiếu, kể cả khi đã có môi trường ảo. Bạn vẫn cần trình điều khiển camera ảo để xuất video. Trên Windows, bạn chỉ cần chọn một cách thiết lập.

#### Khi gọi video

1. Mở Meme Booth và kiểm tra xem bạn đã thấy hình từ camera chưa. Bấm **Cam ảo** trên thanh công cụ.
2. Trong **Bố cục phát**, chọn **Chia đôi** để đặt bạn và meme cạnh nhau hoặc **Góc màn hình** để hiện meme nhỏ trên hình camera.
3. Bấm **Bật camera ảo** nếu chưa thấy **Cam ảo · BẬT**. Giữ Meme Booth chạy trong suốt cuộc gọi.
4. Trong ứng dụng gọi video, mở phần cài đặt video và chọn camera theo bảng trên. Giơ tay hình chữ V với Bộ Cổ Điển để kiểm tra meme trong khung xem trước.
5. Khi dùng xong, mở **Cam ảo** và bấm **Tắt camera ảo**.

**Độ phân giải phát** mặc định là **Tự động (OBS)** trên Windows và macOS. Mỗi lần bật cam ảo, Meme Booth đọc độ phân giải **Output (Scaled)** đã lưu trong hồ sơ OBS đang chọn. Bạn có thể đóng OBS. Nếu đổi cài đặt OBS, hãy tắt rồi bật lại cam ảo. Khi không đọc được kích thước hợp lệ hoặc khi dùng Unity Capture, chế độ tự động dùng 1280×720. Để chọn kích thước riêng cho phiên hiện tại, tắt cam ảo rồi mở **Cam ảo → Độ phân giải phát**. Trên Linux, mặc định vẫn là 1280×720.

Với webcam ngang, Meme Booth giữ tỷ lệ và cắt bớt hai mép đối xứng để lấp đầy khung, kể cả ở bố cục **Chia đôi**. Với video dọc hẹp hơn khung, **Làm mờ phần viền** tạo nền mờ hai bên theo mặc định. Bỏ chọn để dùng viền đen. Cỡ chữ trên thẻ meme và tiêu đề toàn màn hình thay đổi theo độ phân giải phát.

**Không thấy cam ảo?** Mở lại ứng dụng gọi video hoặc tải lại trang cuộc gọi sau khi bật cam ảo. Nếu dùng OBS, kiểm tra xem OBS đã ngừng phát chưa. Trên Mac, xem [cách cấp quyền cho camera ảo của OBS](https://obsproject.com/kb/virtual-camera-troubleshooting).

Các nút **xoay, lật ngang và lật dọc** điều chỉnh phần webcam trên cả Booth và Cam ảo. Nếu hình webcam phản chiếu mặc định, cam ảo cũng phát hình phản chiếu. Chữ và thẻ meme giữ nguyên chiều. Riêng **Lật ngang đầu ra** lật toàn bộ bố cục, kể cả chữ.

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

Nếu model NPU đã lưu không tải được sau khi cập nhật môi trường chạy, hãy bật lại **Dùng NPU**. Nếu ô đang bật, hãy bỏ chọn rồi chọn lại. Ứng dụng kiểm tra lại các model liên quan dưới nền và tiếp tục dùng chế độ chính trong lúc chờ.

Lần đầu bạn tích ô khi chưa có kết quả, ứng dụng chuẩn bị gói chuyển đổi cho AMD nếu cần rồi kiểm tra bốn model chính dưới nền. Bạn có thể tiếp tục sử dụng ứng dụng và xem tiến trình trong Tùy chọn. Khi có model đạt yêu cầu và nạp thành công, ứng dụng bật tăng tốc và lưu lựa chọn này riêng với chế độ chính. Nếu thiết lập thất bại, chế độ chính vẫn hoạt động và bạn có thể tích lại để thử lại. Bạn vẫn có thể dùng `--npu` để thiết lập trước khi mở ứng dụng hoặc `--setup-only --npu` để chỉ thiết lập.

Trên Windows, ứng dụng tự kiểm tra GPU mặc định có hỗ trợ DirectX 12 hay không. Chọn **Kết hợp** hoặc **Full GPU** để cài các thành phần còn thiếu. Lần đầu có thể cần kết nối Internet. Bạn vẫn có thể dùng ứng dụng và xem tiến trình trong Tùy chọn. Khi nạp model thành công, ứng dụng tự chuyển chế độ và lưu lựa chọn mà không cần khởi động lại. Nếu thiết lập thất bại, ứng dụng dùng CPU. Chọn lại chế độ để thử lại.

- **Kết hợp** dùng DirectML cho một số model.
- **Full GPU** chuyển thêm phần theo dõi mặt, tay và cơ thể sang GPU. Ứng dụng tự xuất model theo dõi trên máy trong lần thiết lập đầu tiên.
- **Tự động** dùng Kết hợp khi DirectML đã được cài trên Windows, nếu không sẽ dùng CPU. Chế độ này không tự cài DirectML.

Trên Windows dùng AMD Ryzen AI, chọn **CPU** và tích **Dùng NPU** để kiểm tra các model tay và tư thế đi kèm. Số model được bật tùy máy và chế độ đã chọn. Nếu NPU gặp lỗi, ứng dụng thử lại bằng chế độ chính. Nếu DirectML gặp lỗi, CPU tiếp quản.

**Face Lens trên AMD Ryzen AI.** Khi chọn **CPU** và bật **Dùng NPU**, ứng dụng có thể chạy phần đầu model nhận diện thè lưỡi trên NPU. Khi cả Face Lens và YOLO11n đạt chuẩn, hai model chạy luân phiên trong cùng một tiến trình để tiết kiệm RAM. CPU xử lý phần cuối và kiểm tra lại cùng vùng mặt khi kết quả gần ngưỡng. Model chỉ chạy khi miệng mở. Nếu đã thiết lập NPU ở phiên bản cũ, chạy `run.bat --setup-only --npu` để kiểm tra lại mà không mở camera.

LibreFace và EmotiEffLib có thể chạy song song khi một model dùng NPU và model còn lại dùng CPU hoặc DirectML. Với CPU + NPU trên AMD, ứng dụng có thể chạy nhận diện vật thể và thè lưỡi song song với theo dõi tay và tư thế.

**Phát hiện lòng bàn tay trên Windows dùng AMD.** Khi thiết lập model tay đã tinh chỉnh cho NPU, trình khởi chạy cũng thử cài OpenVINO vào môi trường ảo của dự án. OpenVINO chạy model FP32 gốc trên một luồng CPU. Nếu OpenVINO không khả dụng hoặc gặp lỗi, ONNX Runtime xử lý ngay khung hình đó và các khung hình tiếp theo cho đến khi bộ theo dõi tay được nạp lại. Để dùng ONNX Runtime từ đầu, chạy `set "MEME_BOOTH_OPENVINO_PALM=0"` trong Command Prompt trước khi mở ứng dụng. Các mốc bàn tay vẫn chạy trên NPU. Hiệu năng tùy cấu hình máy.

**Pose Tail 194 đi kèm trên Windows dùng AMD.** Chọn **CPU** và bật **Dùng NPU** hoặc chạy `run.bat --setup-only --npu` để thiết lập mà không mở camera. Ứng dụng tự xuất các model tư thế cho CPU từ MediaPipe và kiểm tra [Tail 194](licenses/pose-landmarks.md) trên NPU của máy. Bạn không cần huấn luyện hay thiết lập Full GPU. Báo cáo chỉ lưu trên máy. Nếu nâng cấp từ Tail 44, bạn có thể giữ lại các tệp cũ.

Với video một người, CPU tìm người và kiểm tra lại khi độ tin cậy chưa rõ hoặc độ sâu quá lớn. Nếu toàn bộ nhóm tư thế đã đạt kiểm tra NPU, ứng dụng ưu tiên nhóm đó. Nếu Tail 194 không đạt, ứng dụng tiếp tục theo dõi tư thế trên CPU và giữ các model khác đã đạt. [Đo hiệu năng trên máy của bạn](docs/benchmarking.vi.md) vì tốc độ tùy cấu hình. Để tắt riêng Tail 194 và giữ các model NPU khác, chạy `set "MEME_BOOTH_NPU_POSE=0"` trong Command Prompt rồi mở ứng dụng từ cùng cửa sổ.

Xem [hướng dẫn tăng tốc](docs/acceleration.vi.md) để tra phần cứng hỗ trợ, tham số dòng lệnh và cách kiểm tra khi không mở camera.

### Điều chỉnh FPS nhận diện

Trong **Web Booth** hoặc cửa sổ **App**, mở **Tùy chọn → FPS nhận diện** để chọn **15**, **24**, **30** hoặc **Không giới hạn** (mặc định). Trên **Desktop OpenCV**, nhấn **I** để chuyển lần lượt giữa các mức. Lựa chọn có hiệu lực ngay và được lưu cho lần mở sau.

![Menu Tùy chọn với mức 24 FPS được chọn và chỉ số CAM, AI bên dưới](docs/screenshots/options-vi.png)

Thử **15 FPS** để giảm tải CPU. Nếu máy bỏ sót cử chỉ nhanh, hãy tăng lên **24** hoặc **30 FPS**. Giới hạn này chỉ áp dụng cho nhận diện. Trong **Tùy chọn** hoặc khi bật Debug, **CAM** cho biết FPS đầu vào và **AI** cho biết FPS nhận diện thực tế.

Để dùng mức khác cho một lần chạy, dùng `python3 run.py --cv-fps 15` hoặc `run.bat --cv-fps 15` trên Windows. Tham số `--cv-fps` được ưu tiên hơn mức đã lưu khi khởi động. Dùng `--cv-fps 0` để bỏ giới hạn cho phiên này.

### Giảm tải CPU

Mặc định, cả ba chế độ CPU, Kết hợp và Full GPU đều điều chỉnh tần suất quét YOLO để tìm ly, điện thoại và các vật khác trong video. Khi không phát hiện mặt, tư thế hay bàn tay, YOLO tạm dừng. Nếu thấy mặt hoặc tư thế nhưng chưa thấy bàn tay hay cổ tay, YOLO quét tối đa hai lần mỗi giây. Khi thấy bàn tay hoặc cổ tay của một trong hai người, YOLO quét ngay khi rảnh rồi duy trì nhịp bình thường là một lần mỗi 5 khung hình nhận diện. Chỉ thấy vật trên bàn chưa đủ để kích hoạt meme cầm vật.

Dùng `--always-detect-objects` để giữ nhịp quét bình thường suốt phiên. Khi bật chế độ gỡ lỗi trên ứng dụng hoặc camera ảo đang chạy, hay khi bộ meme dùng quy tắc Python riêng, ứng dụng cũng giữ nhịp này. Các tùy chọn này giữ nguyên FPS đã đặt của camera và camera ảo.

Mặc định OpenCV dùng một luồng xử lý ảnh. Để thử bốn luồng cho lần chạy này, dùng `run.bat --opencv-threads 4` trên Windows hoặc `python3 run.py --opencv-threads 4` trên nền tảng khác. Dùng `--opencv-threads 0` để trở về cấu hình của thư viện. Tùy chọn này chỉ áp dụng cho OpenCV, giữ nguyên giới hạn FPS nhận diện, số luồng của model và chất lượng JPEG. Hiệu năng tùy phần cứng.

Xem [cách đo hiệu năng và huấn luyện model](docs/benchmarking.vi.md).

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
python3 run.py --opencv-threads 4                   # Thử 4 luồng OpenCV (mặc định 1, dùng 0 để theo thư viện)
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

### Điều khiển Web Booth

Trình duyệt chỉ được gửi lệnh từ chính trang Web Booth có cùng giao thức, tên máy và cổng. Công cụ cục bộ có thể gửi lệnh JSON đến `POST /control` với `Content-Type: application/json` (tối đa 64 KiB). Đây không phải là cơ chế xác thực. Chỉ mở Web Booth trên mạng tin cậy.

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
