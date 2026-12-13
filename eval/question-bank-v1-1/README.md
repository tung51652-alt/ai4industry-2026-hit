# Pilot câu hỏi AI4Industry theo quy chuẩn 1.1

Bản `1.1-pilot.1`, namespace `CDX26R11`. Soạn từ bản scan *Mạng truyền thông công nghiệp* của BTC và OCR mới thực hiện riêng. File manifest lưu SHA-256 của sách, luật sinh và tài liệu thể lệ. Mỗi câu có đề và phương án, cùng bản nội bộ chứa đáp án, lý do từng phương án, trang PDF, trang in và căn cứ.

[Quy chuẩn sinh câu hỏi 1.1](../../docs/quy-chuan/README.md) · [Sách nguồn](../../docs/btc/Data-AI4I-Hackathon.pdf)

## Gói nào đưa lên Kaggle

- **Gói Kaggle inputs-only** chứa `build/input.jsonl` (70 câu) và `validation/input.jsonl` (15 câu). Mỗi dòng có đúng bốn trường `id`, `question`, `options` và `question_type`. Gắn riêng sách hoặc OCR hợp lệ của đội vào notebook làm kho tri thức.
- **Gói rà soát nội bộ** có cả đề, nhãn, căn cứ, tập `holdout_candidate` và các phép thử phụ. Giữ các file gold ở phía chấm điểm. Giữ riêng 15 câu holdout ứng viên để người phụ trách duyệt và chốt cách dùng.
- **Hai suite phụ** có 2 seed và 9 query kiểm thử cache, cùng 5 case stress. Chỉ dùng cache challenge theo giao thức seed-query. Khi chấm stress, dùng dữ liệu và hành vi mong đợi theo từng case.

Tất cả câu hiện ở trạng thái **`pending_review`**. Dùng gói đầu vào để thử đọc dữ liệu, xử lý ba loại câu và đo sơ bộ. Khóa bản đã duyệt trước khi dùng làm điểm chuẩn hoặc cấp quyền đưa câu và đáp án vào cache. Dùng bản pilot để thử tốc độ cũng cần ghi trạng thái nhãn khi báo cáo điểm.

## Phân bổ 100 câu

| Phần | Phân bổ |
| --- | --- |
| Định dạng | 65 một đáp án, 25 nhiều đáp án, 10 đúng/sai |
| Mức dự kiến | L1 25, L2 25, L3 25, L4 15, L5 10 |
| Chương | Chương 1 có 10, chương 2 có 25, chương 3 có 15, chương 4 có 33, chương 5 có 17 |
| Tách theo họ và template | Build 70, validation 15, holdout ứng viên 15 |
| Căn cứ của bộ chính | 63 trang PDF |

Mục kiểm kê có **96 KU**, trong đó **95 KU** có câu ứng viên. `page_inventory.csv` ghi trang, mục theo mục lục, lượt OCR sơ bộ và KU đã dùng. `coverage.csv` ghi các tổ hợp luật đã có ứng viên, trường hợp chưa áp dụng và KU chưa có câu. OCR đã chạy trên 256 trang in của sách. Việc kiểm kê KU ở cấp chi tiết và duyệt độc lập vẫn đang tiếp tục.

## Chấm trên Kaggle

Mỗi dòng dự đoán có ID và trường `answers` là một mảng chữ cái. Ví dụ `{"id":"CDX26R11-Q-000001","answers":["B"]}`. Câu nhiều đáp án cần trả đủ tập chữ cái. Câu đúng/sai dùng A cho Đúng và B cho Sai. Trình chạy RAG một đáp án trước đây cần hỗ trợ các định dạng mới trước khi chạy trọn gói.

Từ thư mục gói rà soát nội bộ:

```bash
python validate_and_score.py validate
python validate_and_score.py score \
  --split validation \
  --predictions predictions.jsonl \
  --allow-pending
```

`--allow-pending` chỉ dùng để báo điểm sơ bộ. Khi nhãn được duyệt và cập nhật, bỏ cờ này để chấm theo các nhãn `verified`. Câu timeout hoặc thiếu dự đoán vẫn nằm trong mẫu số của tập được chấm. Câu nhiều đáp án đúng khi tập dự đoán trùng tập đáp án.

## Kiểm tra đã thực hiện

- Ghép ID, schema, số lựa chọn, đáp án và lý do của từng phương án. Bộ core có vị trí đáp án đơn lần lượt 17/16/16/16 và đúng/sai 5/5.
- Tái tính độc lập **22 bài số** gồm 16 câu core và 6 lượt trong cache challenge bằng Python. Các chương trình nhận tham số nguồn và trả kết quả trước khi đối chiếu nhãn.
- Kiểm tra quan hệ seed-query, câu trùng chính xác và rò family/template giữa các split core. Đã rà ứng viên trùng mặt chữ trong bộ mới. Phép so tương đồng ngữ nghĩa giữa các bộ độc lập thực hiện sau khi khóa.
- Ghi phân tích bỏ từng căn cứ cho 15 câu L4. Người duyệt cần xác nhận điều kiện cần của mỗi mẩu bằng chứng và kiểm tra các căn cứ tương đương trong toàn sách.
- Câu hỏi phát triển từ sách và scan. Các hiện trạng công nghệ trong đề giữ theo ấn bản năm 2006.

`review_queue.csv` là danh sách để ghi đáp án và nhận xét độc lập sau khi đọc câu hỏi cùng vùng nguồn. Người duyệt cần chốt bất đồng và trạng thái nhãn trước khi khóa benchmark.
