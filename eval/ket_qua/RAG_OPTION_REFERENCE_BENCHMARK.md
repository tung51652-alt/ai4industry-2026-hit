# Kiểm tra phương án tham chiếu A–D

Chạy ngày 04/12/2026 trên một Tesla T4 của Kaggle với Qwen3.5-4B Q8_0 và llama.cpp b12946. Tám câu chẩn đoán dùng riêng ngoài pilot v1.1. Sáu câu có phương án tổng hợp đúng, hai câu đặt phương án tổng hợp làm nhiễu. Quy tắc chấm chọn một phương án được nêu rõ trong mỗi câu. Đáp án được khóa trước lượt chạy và ghép sau khi tải dự đoán về.

Mọi lượt dùng cùng chỉ mục book_ghep và cùng bốn đoạn truy xuất cho một câu. Cả tám câu đều lấy được trang PDF chứa căn cứ dự kiến.

| Cách chạy | Đúng / 8 | Phương án tổng hợp đúng | Phương án tổng hợp sai |
| --- | ---: | ---: | ---: |
| Đảo A–D theo runner hiện tại | 3/8 | 1/6 | 2/2 |
| Giữ thứ tự gốc, Qwen chọn một chữ cái | 6/8 | 4/6 | 2/2 |
| Giữ thứ tự, Qwen đánh giá nhận định, Python chọn đáp án | 6/8 | 5/6 | 1/2 |

Đảo A–D đã đổi tập nhận định mà phương án tổng hợp trỏ tới ở **6/8 câu**. Trong đó **3 câu** bị tham chiếu vào chính phương án tổng hợp. Ví dụ ở câu CAN, D gốc được chuyển lên A, nên nội dung “Cả A và C đều đúng” nay tự nhắc đến chính nó.

Ở hai câu giữ thứ tự còn sai, Qwen chọn nhận định đúng riêng lẻ ở câu Modbus RTU và cáp UTP. Thử nghiệm tiếp theo tách phương án tổng hợp khỏi các nhận định, yêu cầu Qwen xuất tập các nhận định đúng và dùng Python đối chiếu tập đó với chữ cái được tham chiếu. Phép thử này nhận mẫu “Cả X và Y đúng/đều đúng”. Cách xử lý mới được thử trên cùng tám câu sau khi xem lỗi ban đầu. Kết quả dùng để chẩn đoán và chưa đo trên tập độc lập. Mã RAG chính chưa tích hợp thay đổi này.

Lượt Qwen + Python sửa đúng hai câu Modbus RTU và UTP. Lượt này đồng thời sai hai câu khác. Với LAS, Qwen coi yêu cầu “phải trực tiếp tham gia mọi trao đổi” là đúng và Python chọn nhầm phương án tổng hợp. Với bảng nguồn kiểu IV, Qwen chọn mốc 650 m ở cột 500 mA cho câu hỏi về cột 250 mA. Tổng điểm giữ ở 6/8. Bằng chứng từ phép thử hiện ủng hộ giữ thứ tự gốc khi có tham chiếu chữ cái.

## Kết quả từng câu

| Câu | PDF | Chuẩn | Đảo | Giữ | Qwen + Python | Nhận định đúng theo Qwen ở lượt Qwen + Python |
| --- | ---: | --- | --- | --- | --- | --- |
| REFOPT-01 · PROFIBUS | 152 | D | D | D | D | A, B |
| REFOPT-02 · Phân xử CAN | 183 | D | A | D | D | A, C |
| REFOPT-03 · Modbus RTU | 202 | B | C | A | B | A, C |
| REFOPT-04 · INTERBUS | 214 | D | B | D | D | B, C |
| REFOPT-05 · Kiểu VCR | 234 | A | A | A | A | A |
| REFOPT-06 · Vai trò LAS | 231 | C | C | C | B | C, D |
| REFOPT-07 · Bảng IEC 1158-2 | 115 | C | D | C | D | D |
| REFOPT-08 · Cáp UTP | 120 | A | D | D | A | B, D |

[Đề, đáp án, dự đoán và mã thử nghiệm](rag_option_reference_2026-12-04.zip)

Kernel dùng cho phép thử đã dừng sau khi lưu và kiểm tra kết quả.
