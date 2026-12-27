# Đo hiệu năng và huấn luyện model

[English](benchmarking.md) · [README](../README.vi.md)

Chạy các lệnh từ thư mục gốc của dự án sau khi cài đặt. Các bài kiểm tra bên dưới dùng ảnh mẫu và không mở camera.

Xem [hướng dẫn tăng tốc](acceleration.vi.md) để chuẩn bị DirectML và NPU trước khi chạy các bài đo tương ứng.

## Đo riêng từng bước trên CPU

Sau khi cài đặt, chạy `.venv/bin/python -m scripts.benchmarks.benchmark_cpu` (Windows: `.venv\Scripts\python.exe -m scripts.benchmarks.benchmark_cpu`) rồi chạy lại với `--opencv-threads 4`. Công cụ đo ngoại tuyến luôn dùng chế độ CPU với ảnh giả lập 720p, meme tĩnh đi kèm và hồ sơ tạm, không mở camera hay thiết bị đầu ra. So sánh thời gian thực thi trung vị, phân vị 95 và thời gian CPU trung bình của tiến trình (ms/lần gọi) trên cùng máy. Từng bước được đo riêng. MediaPipe nhận ảnh nhiễu với mốc thời gian mô phỏng 15 FPS, từng model ONNX nhận tensor toàn số 0. Kết quả không bao gồm việc đọc ghi thiết bị và không dùng để suy ra phần trăm CPU khi chạy trực tiếp.

## So sánh CPU và CPU + NPU trên Windows

[benchmark_cpu_npu.py](../scripts/benchmarks/benchmark_cpu_npu.py) phát lại hai ảnh tĩnh 720p ở mức mục tiêu 15 và 30 FPS trên Windows với hồ sơ tạm. Chạy `.venv\Scripts\python.exe scripts\benchmarks\benchmark_cpu_npu.py cpu`, sau đó thay `cpu` bằng `overlay` trên máy có bộ mã hóa LibreFace AU và YOLO11n đạt chuẩn NPU. Dùng `hands --candidate "%TRIAL%"` sau khi báo cáo guard đạt yêu cầu hoặc `parallel` với model đã cài trên máy. Cả hai dùng CPU để phát hiện lòng bàn tay và kiểm tra lại dự đoán sát ngưỡng. Bản parallel xử lý tay song song với mặt và tư thế. Thêm `--reverse` để đảo thứ tự các cảnh hoặc `--seconds 4` để thay thời lượng mặc định ba giây mỗi trường hợp. Các file JSON trong `.venv/landmark-trials/` ghi FPS thực tế và thời gian CPU của phần nhận diện cùng tiến trình NPU. Phần trăm CPU tính trên tổng số bộ xử lý logic, không gồm thu hình, dựng hình hay phát video.

Nếu Face Lens đạt chuẩn, các chế độ NPU chỉ tính thời gian CPU của tiến trình dùng chung với YOLO11n một lần. Chỉ những cảnh mở miệng mới chạy model này.

So sánh `parallel` (model tay và các model chính đạt chuẩn) với `pose` (thêm Tail 194 đã qua kiểm tra trên máy). Thêm `--uncapped` cho cả hai lệnh để chạy bốn cảnh tĩnh không giới hạn FPS. Mỗi cảnh chạy 15 khung hình làm nóng rồi đo 30 × `--seconds` khung hình. Tính FPS bằng tổng số khung hình chia tổng thời gian. Xem `npu_pose`, `pose_retries`, `poses` và `labels` để đối chiếu số lần chạy và kết quả nhận diện.

Để dùng chế độ `hands`, đặt biến `TRIAL` và chạy `guard` theo hướng dẫn bên dưới. Mỗi lần chạy ghi đè báo cáo cùng chế độ và thứ tự cảnh.

## Thử nghiệm landmark ngoại tuyến (AMD, Windows)

Khi đã xuất các model landmark và có Vitis AI cùng DirectML hoạt động, lập trình viên có thể dùng [tune_landmarks.py](../scripts/tune_landmarks.py) để chạy AdaRound trên ảnh mẫu của dự án. Thay `<quark-packages>` bằng thư mục gói riêng chứa AMD Quark 0.10, PyTorch CPU, ONNX 1.17, ONNX Runtime 1.22.1 và các thư viện phụ thuộc. Có thể lặp lại `--quark-dir` theo thứ tự ưu tiên nếu dùng nhiều thư mục. Giữ các gói này tách biệt với môi trường chạy ứng dụng.

```bat
.venv\Scripts\python.exe scripts\tune_landmarks.py prepare hand
.venv\Scripts\python.exe scripts\tune_landmarks.py train hand --iterations 100 --cut 24 --quark-dir "<quark-packages>"
set "TRIAL=.venv\landmark-trials\hand_landmarks_detector.aug-cut24-100.onnx"
.venv\Scripts\python.exe scripts\tune_landmarks.py check hand --candidate "%TRIAL%"
.venv\Scripts\python.exe scripts\tune_landmarks.py split hand --candidate "%TRIAL%"
```

Chọn `hand` hoặc `pose`. Ví dụ trên giữ FP32 từ node 24 trở đi. Bỏ `--cut` để tinh chỉnh tất cả các lớp được hỗ trợ. Giới hạn mặc định là 100 vòng mỗi lớp. `check` so sánh với CPU trên tập ảnh riêng và các biến thể đổi độ sáng hoặc dịch ảnh. Khi báo cáo đạt yêu cầu, `split` so sánh DirectML với phương án phát hiện bằng DirectML và chạy landmark bằng Vitis AI ở 30 FPS mô phỏng. Model thử và báo cáo JSON nằm trong `.venv/landmark-trials/`. Các lệnh này giữ nguyên lựa chọn model của ứng dụng.

Để đo phương án dùng GPU kiểm tra lại dự đoán bàn tay, chạy `.venv\Scripts\python.exe scripts\tune_landmarks.py guard hand --candidate "%TRIAL%"` trong cùng cửa sổ Command Prompt. Thử nghiệm ngoại tuyến này kiểm tra model trên tiến trình NPU riêng rồi dùng DirectML xử lý lại cùng vùng ảnh khi điểm có tay nằm trong khoảng 0,50–0,60 hoặc điểm trái/phải của tay đã phát hiện nằm trong khoảng 0,425–0,575. Script so sánh với DirectML, lưu các trường hợp khác CPU trên ảnh biến đổi vào `.venv/landmark-trials/*.guard.json` và giữ nguyên model trong ứng dụng.

## Huấn luyện HaGRIDv2

Ứng dụng đã có sẵn bộ phân loại cử chỉ. Nếu cần huấn luyện lại, thay `<annotations.zip>` bằng đường dẫn đến tệp chú thích HaGRIDv2. Ví dụ này lưu model thử riêng để giữ nguyên model đi kèm.

```sh
uv run --with torch --with onnx python scripts/training/train_hagridv2_landmarks.py --annotations-zip "<annotations.zip>" --output .venv/hagridv2-trial.onnx
```
