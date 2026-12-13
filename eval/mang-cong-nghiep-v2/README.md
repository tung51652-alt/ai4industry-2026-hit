# Bộ đánh giá RAG Mạng truyền thông công nghiệp v2

Bộ này có **160 câu trắc nghiệm A–D** dựa trên `Data-AI4I-Hackathon.pdf` của ban tổ chức. Dùng **40 câu dev** để phát triển và giữ **120 câu holdout** để so các phiên bản đã chốt. Giữ riêng bộ 265 câu cũ để đo hồi quy.

## Tệp và cách dùng

| Tệp | Nội dung |
| --- | --- |
| `questions.jsonl` | ID, nội dung câu và bốn phương án. Đây là đầu vào duy nhất của lệnh dự đoán. |
| `gold.jsonl` | Đáp án, giải thích, nhóm kỹ năng, split, họ câu, trang PDF, trang in và vị trí căn cứ. |
| `manifest.json` | SHA-256 của PDF, phân bổ kỹ năng, chương, câu số và trang căn cứ theo split. |
| `sources.tsv` | Các căn cứ được diễn giải từ sách, kèm đề mục, hình, hàng/cột bảng hoặc công thức. |
| `items.tsv` | Câu hỏi viết tay và các phương án nhiễu. |
| `tools/build_rag_eval_v2.py` | Tái sinh JSONL và kiểm tra cấu trúc, dữ liệu tính cùng cách chia. |

Mỗi dòng `gold.jsonl` có `evidence` chứa các căn cứ gắn với trang in và trang PDF tính từ 1. Số trang PDF lớn hơn số trang in 15. Có 31 câu dùng căn cứ từ nhiều trang. Nhãn `tong_hop` có thể gồm nhiều căn cứ cùng trang, do đó không đồng nghĩa với nhiều trang. `legacy_template` đánh dấu 19 câu số có dạng tương tự bộ cũ, gồm 8 dev và 11 holdout. Khi so khả năng tổng quát hóa, xem riêng 109 câu holdout còn lại và các họ tình huống.

Câu hỏi dùng dữ kiện lịch sử theo ấn bản của sách. Các câu có hình và bảng được đối chiếu trực tiếp với ảnh trang PDF. Các phép tính có diễn giải, kiểm tra bằng chương trình và giá trị kỳ vọng nhập riêng. Trạng thái `tu_doi_chieu` ghi nhận việc tác giả tự kiểm tra. Nhãn vẫn cần người thứ hai đọc câu cùng nguồn độc lập trước khi dùng làm điểm chuẩn chính thức.

Bản 2.1 quy định rõ ở `MCNX-098` rằng cần so **trị số AWG** trong cột Kích cỡ. Cách viết ban đầu dùng “cỡ AWG” và có thể được hiểu theo kích thước vật lý của dây. Các phương án, nhãn và câu còn lại giữ nguyên. Báo cáo kết quả ghi riêng lượt chấm đầu và lượt kiểm tra lại câu đã sửa.

## Dự đoán trên Kaggle

Tải mã, `ocr/book_ghep.jsonl` và tệp câu hỏi vào cùng workspace. Đặt `Vietnamese_Embedding` và tokenizer `Qwen3.5-4B` trong thư mục models. Trỏ tới GGUF Qwen3.5-4B Q8_0 và llama-server hỗ trợ GPU. Benchmark dùng llama.cpp b12946 CUDA 12.8. Các thư viện `libcudart.so.12`, `libcublas.so.12` và `libcublasLt.so.12` phải có trong đường dẫn thư viện của runtime Linux.

```bash
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="$PWD/runtime/llama-b12946:$LD_LIBRARY_PATH"

python tools/rag_cache_eval.py predict \
  --models models \
  --pages ocr/book_ghep.jsonl \
  --index-file corpus_index.zip \
  --questions eval/mang-cong-nghiep-v2/questions.jsonl \
  --server runtime/llama-b12946/llama-server \
  --model Qwen3.5-4B-Q8_0.gguf \
  --output predictions_v2
```

Lệnh ghi `predictions_v2/predictions.jsonl` với chữ cái theo thứ tự phương án gốc. Lần kế tiếp, dùng lại `corpus_index.zip` và chọn thư mục đầu ra mới. Chỉ mục gồm chunk, BM25 và vector chuẩn hóa xây từ sách. Thay bản OCR, mã xử lý, phiên bản thư viện, thiết bị hoặc đường dẫn và tệp embedding có thể làm chỉ mục tạo lại. Giữ chỉ mục cùng bộ tệp đã tạo nó nếu cần tái sử dụng trên kernel khác. Tệp câu hỏi và đáp án chỉ thuộc bộ đánh giá, ở ngoài chỉ mục.

Để đo các biến thể RAG, xem các lệnh con `retrieve`, `infer` và `summarize` của runner. Lượt `oracle` đưa căn cứ sạch vào prompt để đo khâu trả lời. Lượt `closed_book` bỏ nguồn. So lần lượt tỷ lệ đúng, tỷ lệ lấy được đủ trang và tốc độ trên từng nhóm câu. Tỷ lệ đủ trang chỉ là phép đo gần đúng cho bằng chứng đủ.

### Kiểm tra cache với câu lặp và câu gần giống

Dùng kernel Kaggle có GPU và các đường dẫn model như lệnh dự đoán. Phép thử gửi lại nguyên câu trong cùng tiến trình, đổi dữ kiện hoặc khái niệm trong câu trên cùng bộ lựa chọn, rồi đảo vị trí các lựa chọn. Mỗi lượt dùng cùng ID để phát hiện việc tái dùng kết quả theo ID. Bật hoặc tắt cache prompt trên hai tiến trình riêng và so đáp án, thời gian, số token dùng lại.

```bash
python tools/rag_cache_probe.py \
  --models models \
  --model Qwen3.5-4B-Q8_0.gguf \
  --server runtime/llama-b12946/llama-server \
  --output cache_probe
```

Dùng `--freeze-context` và thư mục đầu ra mới để đo thêm với cùng trích đoạn trong mỗi cặp. Runner vẫn truy xuất và ghi top 4 ở mọi lượt. Có 6 cặp và 30 yêu cầu cho mỗi cấu hình.

### Chế độ trả lời sớm và rà lại

Dùng lệnh `predict` ở trên với thư mục đầu ra mới và thêm `--adaptive --review-budget-seconds 15`. Chế độ này ghi từng đáp án ngay vào `quick_predictions.jsonl` sau lượt nhanh. Sau khi đã có đủ ID, nó công bố `predictions.jsonl` rồi dành phần ngân sách còn lại để rà các câu yếu. Khi có cập nhật hợp lệ, file `predictions.jsonl` được thay nguyên vẹn. Mỗi file có một đáp án A–D cho mỗi ID. `adaptive_trace.jsonl` ghi ngữ cảnh, lý do rà và đáp án ở mỗi lượt.

Thêm `--review-budget-seconds 0` để đo riêng lượt nhanh. Hai cấu hình 0 và 15 giây dùng cùng đầu vào và đường dẫn chỉ mục. Chấm cả đáp án sớm và đáp án cuối bằng lệnh sau.

```bash
python tools/rag_cache_eval.py score-adaptive \
  --run predictions_adaptive \
  --gold eval/mang-cong-nghiep-v2/gold.jsonl
```

Chế độ này đang chờ phép so sánh accuracy và tốc độ với cấu hình gốc trên Kaggle. Ngân sách rà bắt đầu sau khi công bố toàn bộ đáp án nhanh. Request có timeout riêng và phản hồi đến muộn giữ nguyên đáp án đã ghi.

## Đối chiếu nhãn

Người duyệt độc lập đọc câu, bốn phương án và vùng sách được chỉ định trước khi mở đáp án. Xác nhận chỉ một đáp án thỏa điều kiện và ghi lý do từng phương án nhiễu không thỏa. Với câu nhiều căn cứ, thử bỏ từng căn cứ để tìm lối tắt. Đặc biệt kiểm tra số đơn vị, số cột bảng, chiều mũi tên và phạm vi trường khung. Ghi phiên bản mới khi chỉnh nhãn sau khi đã chấm holdout.

Quy trình dùng căn cứ theo câu từ HotpotQA và kiểm tra lối tắt theo MuSiQue. Cặp tình huống đổi điều kiện dựa trên Contrast Sets. Các câu số ghi phép tính theo hướng của FinQA. Đối chứng OCR và phân tách truy xuất/sinh đáp án tham khảo OHRBench và RAGChecker. [HotpotQA](https://aclanthology.org/D18-1259/) · [MuSiQue](https://aclanthology.org/2022.tacl-1.31/) · [Contrast Sets](https://aclanthology.org/2020.findings-emnlp.117/) · [FinQA](https://aclanthology.org/2021.emnlp-main.300/) · [OHRBench](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhang_OCR_Hinders_RAG_Evaluating_the_Cascading_Impact_of_OCR_on_ICCV_2025_paper.pdf) · [RAGChecker](https://proceedings.neurips.cc/paper_files/paper/2024/hash/27245589131d17368cccdfa990cbf16e-Abstract.html)
