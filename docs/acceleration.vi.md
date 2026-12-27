# Tăng tốc bằng GPU và NPU

[English](acceleration.md) · [README](../README.vi.md)

Chạy các lệnh từ thư mục gốc của dự án sau khi cài đặt. Các bài kiểm tra bên dưới dùng ảnh mẫu và không mở camera.

## DirectML trên Windows

Web Booth và cửa sổ App dùng tiến trình riêng để kiểm tra Direct3D 12 trên GPU mặc định. Hai nút GPU bị mờ trong lúc kiểm tra hoặc khi máy không vượt qua bước này. Chọn **Kết hợp** hoặc **Full GPU** để cài DirectML riêng trong `.venv`, giữ nguyên thư viện cho CPU. Full GPU còn chuẩn bị các model theo dõi. Ứng dụng tiếp tục xử lý hình ảnh trong lúc cài, tự chuyển khi sẵn sàng và dùng CPU nếu có lỗi. Nếu cài thất bại, hãy kiểm tra kết nối mạng và trình điều khiển GPU rồi chọn lại chế độ.

Bạn cũng có thể chạy `run.bat --backend directml` để cài và mở chế độ Kết hợp. Để cài đặt và kiểm thử mà không mở camera, chạy hai lệnh sau trong Command Prompt.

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

Chọn **Full GPU** trong giao diện để ứng dụng tự thiết lập mà không cần khởi động lại. Bạn cũng có thể chạy hai lệnh dưới đây để cài trước và kiểm thử mà không mở camera. Trình khởi chạy cài công cụ chuyển đổi riêng trong `.venv` và tạo 7 model ONNX ngay trên máy từ các file `.task` có sẵn. Nếu thay file `.task`, hãy chạy lại lệnh cài đặt.

```bat
run.bat --setup-only --backend full-gpu
.venv\Scripts\python.exe tests\test_detector.py --full-gpu
```

## Hỗ trợ backend NPU

LibreFace và EmotiEffLib có thể chạy song song khi một model dùng NPU và model còn lại dùng CPU hoặc DirectML. Mức tăng tốc tùy thuộc phần cứng.

Với CPU và AMD Vitis AI, ứng dụng dùng tối đa hai tiến trình NPU. Tiến trình chính xử lý LibreFace và các model theo dõi. Khi Face Lens đạt chuẩn hoặc có model tay hay tư thế đã tinh chỉnh, tiến trình thứ hai xử lý các model đạt chuẩn trong nhóm YOLO11n và Face Lens. Hai model dùng chung bộ đệm nên chạy lần lượt. Nếu không khởi động được tiến trình thứ hai, YOLO11n có thể dùng tiến trình chính và Face Lens chạy trên CPU.

Trên Windows dùng AMD, chạy `.venv\Scripts\python.exe -m meme_filter.npu --models face_lens_student.onnx` để chỉ kiểm tra lại Face Lens sau khi đã cài bộ chuyển đổi. Ứng dụng tạo hai phần model trong bộ nhớ đệm cục bộ. CPU chạy phần cuối FP32. Nếu một model gặp lỗi, chỉ model đó chuyển về CPU. Nếu cả tiến trình phụ dừng, CPU tiếp quản cả hai model và tiến trình chính vẫn hoạt động.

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

## Theo dõi tay và tư thế trên AMD

Trên Windows dùng AMD, chọn **CPU** và tích **Dùng NPU (thử nghiệm)** hoặc chạy `run.bat --setup-only --npu`. Khi có model chính đạt yêu cầu trên Vitis AI, ứng dụng tự xuất các model CPU cần thiết từ gói MediaPipe đã tải và kiểm tra độc lập [model tay](../licenses/hand-landmarks.md) và [Pose Tail 194](../licenses/pose-landmarks.md) cùng cơ chế chạy lại trên CPU. Bạn không cần cài công cụ huấn luyện. Nếu cả bốn model đều đạt, hai model này có thể chạy cùng LibreFace AU và YOLO11n.

Báo cáo `models/hand_landmarks_tuned_v1.json` và `models/pose_landmarks_tail194_v1.json` chỉ lưu trên từng máy. Nếu một model không đạt, các model khác đã đạt vẫn dùng được. Với video một người, CPU tìm lòng bàn tay và người, kiểm tra lại khi điểm sát ngưỡng hoặc độ sâu tư thế quá lớn. Ứng dụng ưu tiên nhóm đã đạt kiểm tra NPU toàn bộ. Khi thiếu model, model không còn phù hợp hoặc theo dõi gặp lỗi, ứng dụng dùng MediaPipe. Kết hợp, Full GPU, Tự động, ảnh tĩnh và chế độ hai người giữ cách xử lý hiện tại.

Xem [cách đo hiệu năng và tinh chỉnh model](benchmarking.vi.md).
