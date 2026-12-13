# Thử nghiệm nhánh tính toán RAG

**Cấu hình được chọn là router mở rộng, bộ tính xác định và đọc bảng/cấu trúc khung.** Cấu hình này đạt **249/265** trên toàn bộ đề nội bộ và **71/77** ở nhóm tính toán. So với đối chứng chạy lại trên cùng kernel, cấu hình cứu **17 câu**, trong đó **16 câu tính toán**, và không làm sai thêm câu nào.

## Thiết kế đối chứng

Các lượt dùng 265 câu nội bộ, trong đó 77 câu mang nhãn tính toán. Đóng băng bốn đoạn truy xuất của cấu hình `facts_index` đã đạt 234/265 trong báo cáo OCR. Giữ thứ tự phương án cố định theo ID. Chạy lại nhánh gốc và các nhánh cần đổi prompt trên hai GPU Tesla T4 của Kaggle.

- **Router mở rộng.** Giữ quy tắc cũ và thêm dấu hiệu ở câu hỏi cùng phương án, gồm yêu cầu đọc dãy bit, giá trị logic, khoảng thời gian và các phép có tên. Các câu giữ cùng đường xử lý dùng lại dự đoán của lượt đối chứng mới.
- **Bộ tính cơ bản.** Nhận dạng phép và toán hạng có cấu trúc rõ, tính bằng Python rồi chọn khi khớp đúng một phương án. Bao gồm CRC, LRC, parity, nhồi bit, đổi đơn vị thời gian, khoảng thời gian, backoff và một số phép dựa trực tiếp vào bằng chứng. Các trường hợp còn lại dùng nhánh LLM của biến thể tương ứng.
- **Bảng và công thức có cấu trúc.** Bổ sung phép chọn cột theo ngưỡng dòng MBP, tính chiều dài theo nhóm trường được nêu rõ trong khung PROFIBUS và CAN, cùng phép so tích tốc độ–chiều dài. Với phép cần nguồn, mỗi dự đoán lưu ID đoạn làm căn cứ.
- **Prompt chọn căn cứ.** Chạy thêm trên các câu router mở rộng đưa vào nhánh suy luận mà bộ tính chưa xử lý. Yêu cầu xác định đại lượng, điều kiện, hàng/cột hoặc phạm vi trường khung trước khi tính.

Cách đo thời gian dùng ngữ cảnh đã truy xuất sẵn. Thời gian trên cấu hình ghép lấy từ lượt suy luận tương ứng và cộng thời gian kiểm tra bộ tính. Phép so lúc đã làm nóng bỏ câu đầu tiên của từng lượt GPU khỏi phép đo thời gian và vẫn chấm điểm các câu đó.

[Báo cáo OCR gốc](OCR_BENCHMARK.md) · [Runner đối chứng](../../tools/calc_rag_ab.py) · [Router và bộ tính](../../tools/calc_rag_rules.py)

## Kết quả

| Cấu hình | Đúng / 265 | Câu tính đúng / 77 | Câu cứu / câu sai thêm | Trung bình sau truy xuất | p95 sau truy xuất |
| --- | ---: | ---: | ---: | ---: | ---: |
| Đối chứng chạy lại | 232 | 55 | — | 1,90 s | 5,19 s |
| Router mở rộng | 237 | 59 | +5 / 0 | 2,04 s | 5,34 s |
| Bộ tính cơ bản, router cũ | 243 | 66 | +11 / 0 | 1,70 s | 5,15 s |
| Router mở rộng + bộ tính cơ bản | 245 | 67 | +13 / 0 | 1,75 s | 5,15 s |
| Bộ tính + bảng/cấu trúc khung, router cũ | 248 | **71** | +16 / 0 | **1,53 s** | **4,44 s** |
| **Router mở rộng + bộ tính + bảng/cấu trúc khung** | **249** | **71** | **+17 / 0** | 1,57 s | **4,44 s** |
| Cấu hình trên + prompt chọn căn cứ | 248 | **71** | +19 / −3 | 1,99 s | 6,62 s |

Đối chứng lịch sử là **234/265** và **57/77 câu tính**. Lượt chạy trên kernel mới dùng cùng top 4 đã lưu, Qwen3.5‑4B Q8 và llama.cpp b12946 CUDA 12.8. Đối chứng mới lặp đúng lựa chọn của lượt cũ ở **257/265 câu**. Các mức tăng trong bảng dùng **232/265** làm mốc so sánh.

## Bộ tính đã xử lý gì

Bộ tính nhận **27 câu** và cả 27 kết quả khớp nhãn nội bộ. Với `MCN-139`, nó tính **249 mA**, tìm cột **250 mA** của nguồn kiểu IV trong bảng, rồi lấy **1300 m** ở hàng tiết diện **0,8 mm²**. Với `MCN-188`, nó lấy độ dài các trường từ hình khung CAN đã OCR, dùng đúng tải **4 byte** trong đề và tính **96 bit**. Với `MCN-215` và `MCN-216`, phép LRC trả lần lượt **F7** và **7E**.

Trên Kaggle, **115 biến thể số tự sinh** khớp kết quả kiểm tra độc lập cho LRC, CRC, parity, khoảng thời gian và độ dài khung CAN. Phép thử này kiểm tra bộ tính và khả năng đọc đầu vào có cấu trúc. Kết quả RAG dùng riêng bộ 265 câu có nhãn nội bộ vẫn mang trạng thái `chua_kiem_tra`.

## Sáu câu tính còn sai

| Câu | Bằng chứng cần xử lý tốt hơn |
| --- | --- |
| `MCN-127` | Nhãn logic và cực tính đầu thu trong hình RS-485. Đoạn truy xuất hiện có nêu ngưỡng điện áp. |
| `MCN-158` | Phạm vi đếm cổng nhận. Cụm *trạm khác* loại trạm gửi. |
| `MCN-173`, `MCN-174` | Ghép số byte của từng loại khung PROFIBUS với số bit trên mỗi ký tự UART. |
| `MCN-205` | Xác định phạm vi đếm là toàn khung Modbus ASCII cùng các trường mở đầu, kiểm lỗi và kết thúc. |
| `MCN-220` | Lấy đủ `Loopback`, dữ liệu, `CRC` và `CNTR` của khung INTERBUS lớp 2. |

Prompt chọn căn cứ cứu thêm hai câu PROFIBUS, đồng thời làm sai thêm ba câu khác và tăng p95. Cấu hình được chọn giữ prompt suy luận ngắn cũ. Phần cải thiện tiếp theo cần tập trung vào việc lấy đủ hình hoặc các đoạn liền kề theo cùng cấu trúc khung.

[Bản ghi kết quả](calc_2026-12-03.zip) gồm ngữ cảnh đóng băng, dự đoán từng câu, phép tính đã chọn, số câu đúng lên hoặc sai thêm và thông tin phiên bản.

[Thử nghiệm tiếp theo](RAG_CACHE_BENCHMARK.md) đo lại cấu hình trên 265 câu, thêm bộ holdout từ sách và kiểm tra hiệu năng của cache.
