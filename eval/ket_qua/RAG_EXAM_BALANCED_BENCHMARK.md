# Cân bằng độ chính xác và thời gian trả lời RAG thi đấu

Ngày 05/12/2026. Bộ tính mở rộng được tích hợp vào backend thi. Nhánh nhiều đáp án được thử ở ba mức kiểm tra trên cùng OCR, chỉ mục, bốn đoạn truy xuất và Qwen3.5-4B Q8_0. Thời gian tính sau khi đã làm nóng. [Đối chứng trước nâng cấp](RAG_EXAM_ARCHITECTURE_BENCHMARK.md)

## Bộ tính trước LLM

Bộ tính kiểm tra phạm vi câu hỏi, tham số, đơn vị, căn cứ đã truy xuất và phương án khớp duy nhất. Câu thiếu dữ kiện, thiếu nguồn hoặc có kết quả trùng nhiều lựa chọn chuyển về nhánh đang dùng. Lượt này bổ sung nhồi bit theo mô tả của giáo trình, LRC8 Modbus ASCII, số kênh AS-i và cách diễn đạt khác của bài chọn cáp MBP. Hai phép tính PROFIBUS và INTERBUS từ lượt trước cũng được đưa vào backend.

| Tập phát lại | Đối chứng | Thay câu đủ điều kiện bằng kết quả bộ tính | Sửa đúng / đổi sai | Số câu đủ điều kiện |
| --- | ---: | ---: | ---: | ---: |
| Build nội bộ | 63/70 | **64/70** | 1 / 0 | 2 |
| Validation nội bộ | 13/15 | **13/15** | 0 / 0 | 0 |
| Đồng đội | 330/350 | **335/350** | 5 / 0 | 5 |

Năm câu đồng đội được sửa gồm nhồi bit, MBP, Modbus LRC, INTERBUS và AS-i. Bài tính kích thước khung Modbus ASCII/RTU vẫn cần giữ đầy đủ trường từ hai hình. Số liệu 335/350 là phép thay đáp án trên nguồn đã truy xuất của lượt trước. Đây là bộ câu đã được xem để tìm họ lỗi và các nhãn còn chờ duyệt. Kiểm tra CPU bổ sung đổi tham số của năm họ, thử thiếu nguồn, trùng phương án, giá trị ngoài miền và quy tắc LRC khác. Năm bài có tham số mới và các ca chuyển về nhánh suy luận đều qua. [Mã bộ tính](../../tools/rag_numeric_probe.py)

## Câu nhiều đáp án

Với phương án không tham chiếu chữ cái, chạy đối chiếu ngắn một lần theo thứ tự đề và một lần theo thứ tự đảo. Quy đổi chữ cái về đề gốc. Nếu hai tập trùng nhau thì chốt. Nếu bất đồng, thử hai chính sách.

- `balanced` gọi suy luận đầy đủ theo thứ tự gốc.
- `focused` đưa phần bất đồng sang một lượt kiểm tra ngắn với căn cứ trong sách. Lượt này có thể chọn một trong hai tập hoặc yêu cầu suy luận đầy đủ khi chưa phân biệt được. Khi một lần đối chiếu ngắn lỗi định dạng hoặc hết thời gian, dùng suy luận đầy đủ.

Phương án tham chiếu như “Cả A và B” được xử lý theo thứ tự gốc. Mỗi lần kiểm tra ngắn có tối đa 6 giây từ lúc gọi. Tổng ngân sách backend vẫn là 82 giây. [Chính sách suy luận](../../tools/rag_exam_policy.py)

Việc đảo phương án tạo phép kiểm tra độ ổn định trước lựa chọn vị trí. Cách phân bổ lượt suy luận sau đó dựa trên mức nhất quán giữa hai lần. Hai công trình dưới đây cung cấp cơ sở cho thiết kế. Hiệu quả với bộ thi được đo riêng. [Pezeshkpour và Hruschka, 2024](https://aclanthology.org/2024.findings-naacl.130/) · [Aggarwal và cộng sự, 2023](https://aclanthology.org/2023.emnlp-main.761/)

Lượt build gồm 14 câu nhiều đáp án. Đối chứng và `balanced` cùng đúng 12/14. Median giảm 9,40 → 7,95 giây, số câu đúng trong 5 giây tăng 0 → 6, nhưng p95 tăng 11,35 → 15,62 giây. Cùng độ chính xác trên build vẫn có phần chờ thêm ở các câu đi qua suy luận đầy đủ.

Lượt sau có 39 câu nhiều đáp án của đồng đội, 6 câu validation nội bộ và 10 câu tình huống tự kiểm tra. Mười tình huống có năm câu hai đáp án, năm câu ba đáp án, có phủ định, hoán vị nội dung và tham chiếu, gồm cả câu Modbus RTU do người dùng đưa. Nhãn được ghép khi chấm. Hai bộ nội bộ build/validation được dùng để phát triển. Holdout vẫn lưu riêng.

| Tập | Legacy | Balanced | Focused |
| --- | ---: | ---: | ---: |
| Đồng đội, 39 câu | 32/39 | **34/39** | 33/39 |
| Validation, 6 câu | 5/6 | 5/6 | 4/6 |
| Tình huống, 10 câu | **9/10** | 5/10 | 5/10 |
| P50 đồng đội | 9,73 giây | 4,37 giây | 4,37 giây |
| P95 đồng đội | 10,72 giây | 16,01 giây | 8,08 giây |
| Đồng đội đúng trong 5 giây | 0 | 27 | 28 |

Legacy và balanced được đo trực tiếp, đảo thứ tự chạy trong từng cặp. Với focused, chỉ chạy lượt kiểm tra ngắn trên các ca có hai tập bất đồng hợp lệ. Độ trễ ước tính bằng thời gian balanced trừ thời gian suy luận đầy đủ nếu lượt rà ngắn chốt được, rồi cộng thời gian thực đo của lượt rà. Trên bộ đồng đội, balanced cứu 2 câu và làm sai thêm 0 câu. Focused cứu 3 câu và làm sai thêm 2 câu. Focused kiểm tra 7 ca bất đồng trên bộ đồng đội và chọn được một tập ở cả 7.

Cả hai nhánh thử cùng chọn mệnh đề đúng ở ba câu yêu cầu chọn mệnh đề sai. Backend đã thêm nhận diện lời dẫn phủ định để dùng legacy trong các ca này. Phát lại quy tắc trên log trả đúng thêm ba câu tình huống, đưa hai nhánh lên **8/10**. Câu Modbus ASCII yêu cầu chọn phát biểu đúng vẫn có nguy cơ bỏ sót phương án. Nhánh compact cùng bỏ A ở hai thứ tự. Ca Modbus RTU người dùng gửi trả A và B ở cả ba cấu hình. Ca “A và B đều dùng trường dài 8 bit” giữ nguyên thứ tự và trả A, B, C.

**Cấu hình mặc định cho thi là bộ tính mở rộng + legacy cho câu nhiều đáp án.** Balanced và focused có sẵn để tiếp tục đánh giá với `--multiple-mode`. Chênh lệch ở tập tình huống đủ để giữ mặc định thận trọng.

## Kiểm tra trực tiếp backend

Hai phép tính tham số mới đã chạy qua parser văn bản thô, truy xuất và backend đang làm nóng trên T4. Khi tắt riêng bộ tính mới trong cùng backend, câu LRC mất 18.122 ms và trả sai. Khi bật bộ tính, trả đúng trong 30 ms. Câu AS-i đúng ở cả hai lượt, từ 3.990 ms xuống 29 ms. Đây là số đo của hai ca cụ thể, gồm truy xuất. Nhánh focused ở lượt smoke để lộ lại ca thiếu lựa chọn của Modbus ASCII.

Lượt kiểm tra cuối với cấu hình mặc định trả đúng 6/6 đề nhập thô, gồm hai bài tính, một câu một đáp án, một câu nhiều đáp án, một câu có lựa chọn tham chiếu và một câu đúng/sai. Hai bài tính mất 26–31 ms gồm truy xuất. Mã backend và danh sách tệp trong Dockerfile đã cập nhật. Image thi cần build lại để lấy mã mới.

Kernel Kaggle đã tắt sau khi lưu kết quả. API xác nhận còn 0 phiên và 0 kernel.

[Gói log, số liệu, câu kiểm tra và mã thử nghiệm](rag_exam_balanced_2026-12-05.zip)

