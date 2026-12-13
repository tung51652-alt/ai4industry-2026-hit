# Thử nghiệm OCR cho bộ câu hỏi mạng công nghiệp

## Sơ đồ kiến trúc RAG

[![Sơ đồ hai giai đoạn từ book_ghep hoặc PDF mới, qua OCR và chỉ mục BM25 + Vietnamese_Embedding, đến Qwen3.5-4B và đáp án A/B/C/D](./kien-truc-rag.png)](./kien-truc-rag.png)

Luồng màu xanh lá chuẩn bị kho và chỉ mục. Luồng màu xanh dương truy xuất bằng chứng và trả lời offline. Nét đứt đánh dấu bộ tính cố định đang được đề xuất thử nghiệm.

[Kết quả đối chứng nhánh tính toán trên cùng kho và ngữ cảnh truy xuất](CALC_BENCHMARK.md)

## 2026-12-03 · Thiết kế đối chứng

Kaggle cấp hai GPU Tesla T4 15 GB. RAG dùng Qwen3.5‑4B Q8 qua llama.cpp, BM25 và Vietnamese_Embedding hợp nhất bằng RRF, lấy bốn đoạn. Thứ tự bốn phương án được xáo cố định theo ID câu hỏi trong mọi lượt.

- **Cách biểu diễn bảng.** Chạy đủ 265 câu nội bộ trên `book_ghep`. So baseline với hai cách thêm các quan hệ hàng–cột rõ ràng vào những bảng có cấu trúc đủ chắc chắn. Một lượt đổi nội dung gửi vào prompt sau truy xuất. Lượt còn lại đặt nội dung đó cả trong chỉ mục lẫn prompt. Các prompt trùng hoàn toàn dùng lại kết quả baseline. Có 14/90 bảng trong kho gốc qua quy tắc tạo dữ kiện.
- **OCR toàn trang.** So PaddleOCR‑VL 1.6 và PP‑DocLayoutV3 tại 200 và 300 DPI trên cùng 24 trang PDF. Trong đó 8 trang dùng khảo sát và 16 trang dùng đối chứng. Chấm 69 dữ kiện đối chiếu ảnh gốc gồm 21 dữ kiện khảo sát và 48 dữ kiện đối chứng. Kiểm tra riêng ô bảng, giá trị có dấu và đơn vị, biểu thức, nhãn hình và các cụm văn bản. Bộ kiểm tra đối sánh cấu trúc hoặc chuỗi đã chuẩn hóa.
- **Đọc vùng hình và biểu đồ.** Thử hai cách trên đầu ra Paddle. Cách thứ nhất dùng Qwen3.5‑4B FP16 cho tối đa hai vùng mỗi trang, ưu tiên biểu đồ, công thức trống, bảng trống/hỏng rồi hình. Bản OCR dùng cho RAG thêm chữ và quan hệ đọc được từ hình hoặc điền vùng trống. Cách thứ hai bật tùy chọn nhận diện biểu đồ và chữ trong ảnh của pipeline Paddle trên tám trang có hình.
- **Tác động xuống RAG.** Chỉ thay các trang thuộc mẫu OCR trong kho 256 trang. Đầu tiên so trên 52 câu có ít nhất một trang nguồn trong mẫu. Hai biến thể có đọc hình được kiểm thử tiếp trên đủ 265 câu, dùng lại các dự đoán có prompt trùng hoàn toàn. Lưu ID trang và đoạn văn đưa vào prompt. Một lượt chẩn đoán riêng cấp trích đoạn đã đối chiếu ảnh gốc cho tám câu sai để đo khả năng trả lời khi có bằng chứng rõ ràng.

[Kho OCR gốc](../../ocr/book_ghep.jsonl) · [Câu hỏi nội bộ](../mang-cong-nghiep/questions.jsonl) · [Kiểm tra theo ảnh gốc](../mang-cong-nghiep/ocr_field_checks.jsonl) · [Trích đoạn đối chứng](../mang-cong-nghiep/ocr_verified_evidence.json)

[Chạy Paddle toàn trang](../../tools/ocr_page_pilot.py) · [Chạy đọc lại vùng](../../tools/ocr_region_pilot.py) · [Chấm và ghép kho OCR](../../tools/ocr_pilot_eval.py) · [Chạy đối chứng RAG](../../tools/ocr_rag_ab.py)

## Biểu diễn bảng trên kho OCR hiện tại

| Cấu hình | Đúng / 265 | Có trang nguồn trong top 4 | Câu chuyển sai → đúng | Câu chuyển đúng → sai |
| --- | ---: | ---: | ---: | ---: |
| Bảng dạng dòng/cột hiện tại | 232 | 256 | — | — |
| Viết rõ quan hệ trong prompt | 233 | 256 | 2 | 1 |
| Viết rõ quan hệ trong chỉ mục và prompt | **234** | 255 | 3 | 1 |

Nhánh chỉ mục và prompt cải thiện `MCN-009`, `MCN-174`, `MCN-260`, đồng thời làm sai `MCN-172`. Mức tăng ròng là hai câu, tương đương 0,75 điểm phần trăm trên bộ nội bộ. `MCN-260` có đúng bảng trong cả hai lần. Cách ghi rõ cột yêu cầu và cột đáp ứng giúp model chọn **Báo động** theo Bảng 5.1.

Ở `MCN-163`, PDF 152 (trang in 137), baseline đưa đúng Bảng 4.1 vào prompt cùng một bảng cáp khác. Baseline chọn 1500 kbit/s, bản đổi cả chỉ mục chọn 187,5 kbit/s. Khi cung cấp các đoạn OCR của riêng trang 152 hoặc trích đoạn được đối chiếu với ảnh gốc, model chọn **500 kbit/s**. Lượt chỉ trang nguồn cũng đổi thành phần và thứ tự ngữ cảnh, nên kết quả chỉ khoanh vùng lỗi ở cách sử dụng bằng chứng có sẵn.

## Độ chính xác của dữ kiện OCR

| Phiên bản | Đúng / 69 | Đúng / 48 dữ kiện đối chứng | Ô và quan hệ bảng / 28 | Hình và biểu đồ / 8 |
| --- | ---: | ---: | ---: | ---: |
| `book_ghep` | 55 | 37 | 25 | 3 |
| Paddle toàn trang, 200 DPI | 51 | 34 | 23 | 0 |
| Paddle toàn trang, 300 DPI | 55 | 38 | **27** | 0 |
| Paddle theo độ phân giải ảnh nguồn | 54 | 37 | 26 | 0 |
| Paddle theo độ phân giải ảnh nguồn + Qwen đọc vùng | 57 | 39 | 26 | 3 |
| Paddle theo độ phân giải ảnh nguồn + bật đọc hình trên 8 trang | **58** | **40** | 26 | **4** |

Paddle toàn trang tốn trung vị **21,58 giây/trang** ở 200 DPI và **25,73 giây/trang** ở 300 DPI trên một T4. Mức tăng khoảng 19%. Chọn theo ảnh nguồn nghĩa là render 300 DPI cho 13 trang có ảnh nguồn 300 PPI, 200 DPI cho 11 trang còn lại. Qwen đọc 15 vùng trên 24 trang, tốn thêm **172,28 giây** suy luận và bổ sung ba dữ kiện hình theo bộ chấm.

Tại PDF 109, Qwen lấy đúng điểm **10 Mbit/s → khoảng 12 m** trên đường đồ thị RS-485, đồng thời ghép sai mốc **1 Mbit/s → 300 m**. Paddle khi bật đọc biểu đồ ghi **10 Mbit/s → 120 m**, lệch một bậc so với hình. Tại PDF 101, Qwen tự đặt tên các điểm thời gian `t1…t4` trên sơ đồ điện áp. Tỷ lệ đúng trên các dữ kiện đã chấm cho biết dữ kiện đó có mặt. Các sai lệch ở chi tiết khác trong cùng vùng được kiểm tra trên ảnh gốc.

Bật chế độ đọc hình thu thêm bốn dữ kiện, gồm nhãn địa chỉ AS-i, nhãn khung UART và thông tin ACK/CRC trong hình CAN. Trường hợp chậm nhất là PDF 237, tăng từ **12,72 lên 117,16 giây**. Vùng ảnh trên trang này chỉ xuất hai ký tự `AI`.

## RAG sau khi thay các trang trong mẫu OCR

| Kho OCR | Bảng dạng gốc / 52 | Quan hệ bảng trong chỉ mục và prompt / 52 |
| --- | ---: | ---: |
| `book_ghep` | 32 | **35** |
| Thay 24 trang bằng Paddle theo ảnh nguồn | 33 | 32 |
| Thay 24 trang bằng Paddle theo ảnh nguồn và Qwen đọc vùng | **35** | **35** |
| Thay 24 trang bằng Paddle theo ảnh nguồn, bật đọc hình trên 8 trang | 32 | 33 |

Nhóm 52 câu có 22 câu tham chiếu nhóm khảo sát và 30 câu tham chiếu nhóm đối chứng. Một câu có thể tham chiếu thêm các trang ngoài mẫu. Cùng bộ câu hỏi, cùng retriever và cùng model trả lời được dùng để đo từng biến thể.

| Kho OCR | Bảng dạng gốc / 265 | Quan hệ bảng trong chỉ mục và prompt / 265 | Đổi đúng/sai so với `book_ghep` cùng cách biểu diễn quan hệ |
| --- | ---: | ---: | --- |
| `book_ghep` | 232 | **234** | — |
| Thay 24 trang bằng Paddle và Qwen đọc vùng | 230 | 233 | Cứu 7 câu, làm sai thêm 8 câu |
| Thay 24 trang bằng Paddle, bật đọc hình trên 8 trang | 229 | 231 | Cứu 6 câu, làm sai thêm 9 câu |

Baseline lặp lại đúng lựa chọn cũ ở cả 265 câu. Hai kho có OCR mới đều cứu `MCN-003`, `MCN-163` và `MCN-200` trong cột biểu diễn quan hệ, đồng thời phát sinh câu sai mới. Việc thay 24 trang làm thay đổi cạnh tranh giữa các đoạn trong chỉ mục, kể cả ở những câu có trang nguồn ngoài mẫu.

## Hướng dùng cho team

1. **Cấu hình RAG hiện tại.** Dùng `book_ghep` và diễn giải quan hệ hàng–cột với những bảng có cấu trúc rõ. Đây là cấu hình dẫn đầu trên bộ 265 câu trong lần chạy này.
2. **OCR tài liệu mới hoặc trang cần phục hồi bảng.** Dùng PaddleOCR‑VL 1.6 nhận bố cục và giữ cấu trúc bảng. Ưu tiên 300 DPI khi ảnh nguồn có đủ chi tiết và bảng có số nhỏ, ký hiệu hoặc đơn vị dễ nhầm. Lưu trang PDF, trang in và tọa độ vùng để kiểm tra từng dữ kiện khi cần.
3. **Hình và biểu đồ.** Bật đọc hình theo vùng liên quan. Crop đọc bằng Qwen có thể tạo bản đối chiếu. Với số liệu lấy từ đường đồ thị và ô ghép quan trọng, chỉ đưa vào bằng chứng dùng để tính toán sau khi đối chiếu ảnh.

Bộ 265 câu là bộ nội bộ, toàn bộ nhãn vẫn mang trạng thái `chua_kiem_tra`. Mẫu OCR gồm 24 trang được chọn theo dạng nội dung và ca khó. Hai phép thay OCR trên toàn bộ benchmark chỉ thay đầu ra của 24 trang đó. Nên đọc điểm theo từng phạm vi này khi so các cấu hình.

[Bản ghi đầy đủ](ocr_2026-12-03.zip) gồm dự đoán và ngữ cảnh từng câu, đầu ra theo vùng OCR, kết quả 69 phép kiểm tra, thời gian và thông tin phiên bản. Các lượt suy luận chạy trên hai T4 của Kaggle. Cuối lần chạy, cả hai GPU về 0 MiB bộ nhớ sử dụng.

## Đối chứng bằng trích đoạn đã kiểm tra

| Nguồn ngữ cảnh cho tám câu sai đã chọn | Số đúng |
| --- | ---: |
| Các đoạn top 4 của baseline | 0/8 |
| Các đoạn OCR của trang nguồn | 3/8 |
| Trích đoạn đối chiếu trực tiếp ảnh gốc | 6/8 |

`MCN-215` vẫn sai dù model nhận được đúng quy tắc LRC. Trong log, model lập phép tính `FF − 09 + 1` nhưng ghi kết quả `F6`, trong khi giá trị đúng là `F7`. `MCN-227` vẫn chọn `36–96 µs` dù sách và đề cung cấp khoảng 3–8 thời gian bit và mỗi bit 6 µs, tương ứng `18–48 µs`. Hai ca này giúp xác định giới hạn của cải thiện OCR đối với điểm RAG.
