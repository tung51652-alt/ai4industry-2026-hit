# Đánh giá RAG trên bộ pilot v1.1

Lượt chạy ngày 04/12/2026 trên một Tesla T4 của phiên Kaggle `377976387`. Hai file đầu vào trên Kaggle khớp SHA-256 với bản trong workspace. Phạm vi gồm 70 câu build và 15 câu validation. Bộ 15 câu holdout ứng viên, bộ thử cache và stress test được giữ ngoài lượt đo.

## Cấu hình

[![Sơ đồ kiến trúc từ OCR và chỉ mục đến ba nhánh suy luận và bước chấm](./kien-truc-rag-hien-tai.png)](./kien-truc-rag-hien-tai.png)

Giữ OCR `book_ghep`, Vietnamese_Embedding FP16, chỉ mục 702 đoạn dùng BM25 và embedding kết hợp RRF top 4, router tính toán và Qwen3.5-4B Q8_0 qua llama.cpp b12946 CUDA 12.8. Câu một đáp án dùng đường suy luận đã đo trước đây. Câu đúng/sai sinh một lựa chọn A hoặc B. Câu nhiều đáp án được yêu cầu xét từng lựa chọn trong tối đa 320 token và xuất tập chữ cái. Khi thiếu dòng đáp án hợp lệ, một lời gọi khác sinh trực tiếp tập 2 hoặc 3 chữ cái. Các nhánh mới dùng thứ tự phương án trong đề. [Runner](../../tools/rag_pilot_eval.py) · [Benchmark trước](RAG_CACHE_BENCHMARK.md)

Runner chỉ đọc câu hỏi và kho OCR hoặc chạy với ngữ cảnh rỗng ở lượt bỏ nguồn. Dự đoán được lưu trước khi ghép với đáp án trong workspace. Chấm nhiều đáp án theo tập chữ cái chính xác, không phân biệt thứ tự. Tất cả nhãn vẫn ở trạng thái `pending_review`.

## Kết quả đối chứng

| Nhóm | Có RAG | Bỏ nguồn |
| --- | ---: | ---: |
| **Tổng** | **77/85 (90,6%)** | **47/85 (55,3%)** |
| Build | 63/70 | 40/70 |
| Validation | 14/15 | 7/15 |
| Một đáp án | 50/56 | 33/56 |
| Nhiều đáp án | 18/20 | 7/20 |
| Đúng/sai | 9/9 | 7/9 |
| Bài tính đã tái tính bằng Python | 12/14 | 9/14 |
| Có căn cứ từ hình | 10/14 | 6/14 |

RAG thêm **30 câu đúng**, tương đương **35,3 điểm phần trăm**. Trong phép đối chiếu từng câu, 47 câu đúng ở cả hai lượt và 8 câu sai ở cả hai lượt. Toàn bộ 47 câu đúng ở lượt bỏ nguồn vẫn đúng khi thêm truy xuất. Cỡ mẫu validation là 15 câu, mỗi câu làm thay đổi 6,7 điểm phần trăm. [Kết quả chi tiết và dự đoán theo ID](rag_pilot_v1_1_2026-12-04.zip)

| Độ khó | Có RAG | Bỏ nguồn | Top 4 có đủ trang căn cứ |
| --- | ---: | ---: | ---: |
| L1 | 20/21 | 11/21 | 18/21 |
| L2 | 20/21 | 11/21 | 20/21 |
| L3 | 19/21 | 13/21 | 17/21 |
| L4 | 9/13 | 5/13 | 8/13 |
| L5 | 9/9 | 7/9 | 8/9 |

## Truy xuất và thời gian

- Top 4 chứa ít nhất một trang dẫn chứng ở **77/85** câu và đủ trang cho ít nhất một tập căn cứ tối thiểu ở **71/85**. Có **7/8** câu sai dù đã lấy đủ trang. Tỷ lệ theo trang chưa đánh giá từng đoạn OCR có giữ được thông tin cần dùng hay không.
- RAG sau khởi động có trung vị **0,88 giây/câu**, trung bình **3,43 giây** và p95 **9,58 giây** khi bỏ câu đầu tiên khỏi thống kê ổn định. Riêng truy xuất mất trung vị **27,8 ms**, p95 **30,8 ms**. Câu nhiều đáp án có trung vị **9,25 giây**.
- Câu đầu mất **56,10 giây**, các câu sau đều dưới **16,54 giây**. Các phép đo theo câu bắt đầu sau khi nạp model. Phiên này mất **6,10 giây** nạp embedding từ bản trọng số đặt trên ổ làm việc, **9,56 giây** dựng chỉ mục và **67,13 giây** khởi động llama-server. Độ trễ cold start cần đo riêng khi mô phỏng máy thi.

## Chẩn đoán lỗi

| Câu | Quan sát từ đoạn truy xuất và lời giải |
| --- | --- |
| `000062` · CAN, validation | Lời giải đánh giá đúng cả bốn phương án, nhưng hết ngân sách sinh trước dòng đáp án. Lượt gọi dự phòng thêm phương án B. Hai câu nhiều đáp án bị sai đều đi qua lượt gọi dự phòng. Lượt gọi này được kích hoạt ở 11/20 câu. |
| `000075` · khung INTERBUS | PDF 214 có cả từ loopback 16 bit và quy tắc thêm 5 bit cho mỗi ký tự. Model tính với loopback 1 byte và 11 bit/ký tự. Kết quả đối chiếu là `(10 + 2 + 2 + 2) × (8 + 5) = 208 bit`. |
| `000057` · PROFIBUS | Top 4 có cả bảng chiều dài và đoạn quy định daisy-chain từ 1,5 Mbit/s. Đường chọn trực tiếp lấy 1.500 kbit/s. Khi giữ đường trục/đường nhánh, đáp án là 500 kbit/s. |
| `000034` · Manchester-II | Lấy đúng PDF 94. OCR có chú thích hình nhưng không thể hiện rõ quan hệ 0 với sườn lên và 1 với sườn xuống. Model trả thứ tự ngược. |
| `000059` · địa chỉ quảng bá | Top 4 bỏ sót PDF 155 có địa chỉ PROFIBUS 127 và lấy đoạn Modbus nói về địa chỉ 0. Model chọn 0. |

Bộ tính xác định không trả đáp án ở câu nào trong 85 câu. Hai câu tính sai là INTERBUS và ràng buộc tốc độ–topology PROFIBUS ở trên. Nhóm L4 đạt 9/13, nhóm có bằng chứng từ hình đạt 10/14. Ưu tiên thử đầu ra nhiều đáp án ngắn hơn trên tập phát triển, sau đó mở rộng mẫu tính cho trường khung và bộ lọc nhiều điều kiện. Với hình, giữ quan hệ giữa nhãn, mũi tên và các thành phần của hình khi tạo dữ liệu truy xuất.

Sau khi tải và kiểm tra kết quả, cả hai GPU báo 0 MiB và 0% sử dụng. Jupyter xác nhận dừng phiên bằng HTTP 204. Danh sách phiên và kernel đều trống sau đó.
