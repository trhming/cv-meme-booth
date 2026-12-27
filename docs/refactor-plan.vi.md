# Refactor giai đoạn 3 và 4

Đã tách các bước nhận diện, kết xuất hình ảnh và gom điều kiện chọn bàn tay gần mặt. Các ngưỡng nhận diện, thứ tự ưu tiên của quy tắc, định dạng profile và cơ chế dự phòng CPU vẫn giữ nguyên.

## Cách lấy mốc so sánh

- Chạy bộ test nhanh và tích hợp trên phiên bản trước khi sửa. Lưu kết quả làm mốc so sánh.
- Dùng cùng ảnh mẫu, phiên bản model, độ phân giải, số luồng OpenCV và chế độ nguồn điện cho các lần đo. Ghi rõ CPU, backend thực tế và cấu hình máy trong báo cáo cục bộ.
- Đo CPU bằng `.venv\Scripts\python.exe -m scripts.benchmarks.benchmark_cpu --seconds 3` trên Windows. Lặp lại ít nhất ba lần và lưu kết quả từng lần.

## Giai đoạn 3 — Tách nhận diện và kết xuất hình ảnh

1. Trong [detector.py](../meme_filter/detector.py), `_HandGeometry` tính hình học ngón tay và hướng bàn tay. `_HandScores` nhóm các điểm HaGRIDv2. Hàm `extract_hand_features()` kết hợp hai nguồn này và trả về các điểm neo trong hệ tọa độ của ảnh gốc.
2. Hàm `_detect_landmarks()` chọn nguồn landmark và chuyển về MediaPipe ngay trong cùng khung hình nếu một nhóm bị lỗi. Hàm `_active_objects()` nhận kết quả quét vật thể và lên lịch quét tiếp theo. Các lượt quét bắt buộc vẫn chạy song song với nhận diện landmark.
3. Trong [renderer.py](../meme_filter/renderer.py), `_RenderFrame` chứa dữ liệu chung của ba bố cục. Split tách riêng phần camera, thẻ meme và phím tắt. Overlay và takeover dùng chung thanh trạng thái. Khi chụp dải ảnh, thông báo của dải ảnh được ưu tiên hơn đếm ngược tự động.

Khi kiểm tra lại, cố định thời gian và khung hình tổng hợp để so sánh từng pixel trên cùng máy. Kiểm tra tiếng Anh, tiếng Việt, camera ảo và ảnh chụp.

## Giai đoạn 4 — Gom điều kiện lặp và đo lại

1. Trong [triggers.py](../meme_filter/pack_engine/triggers.py), `_hands_near_face()` chọn bàn tay gần mặt dùng chung cho `_trig_shush_on_lips` và `_trig_index_mouth_or_chin`. Mỗi cử chỉ giữ riêng điều kiện khớp và loại trừ.
2. Trong [bộ test](../tests/test_detector.py), `test_mouth_and_chin_transitions()` kiểm tra tay ở sát ngưỡng, tay đưa về phía camera, hai tay cùng xuất hiện, cử động ngắn và chuyển từ tư thế nghỉ. Test kiểm tra cả kết quả thô lẫn kết quả sau `MemeSmoother` ở 15 và 30 FPS mô phỏng.
3. Chạy validator cho tất cả pack, kiểm tra cú pháp, test nhanh và tích hợp. Đo lại CPU theo quy trình ban đầu. Chỉ đo GPU hoặc NPU khi backend tương ứng đã được xác nhận trên máy, theo [hướng dẫn benchmark](benchmarking.vi.md).
4. So sánh trung vị và độ dao động giữa các lần đo. Nếu thời gian xử lý tăng vượt dao động thông thường, đo lại từng thay đổi để xác định nguyên nhân. Ghi rõ các backend chưa kiểm thử.
