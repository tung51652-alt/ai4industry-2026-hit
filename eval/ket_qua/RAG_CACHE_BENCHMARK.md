# Đánh giá bộ câu hỏi và cache RAG trên Kaggle

**Ngày đo 04/12/2026.** Dùng hai Tesla T4, Qwen3.5-4B Q8_0, llama.cpp b12946 CUDA 12.8, Vietnamese_Embedding FP16 và chỉ mục BM25 + RRF top 4. Giữ OCR `book_ghep`, cấu trúc bảng, router mở rộng và bộ tính của lượt trước. [Thử nghiệm OCR](OCR_BENCHMARK.md) · [Thử nghiệm tính toán](CALC_BENCHMARK.md)

## Bộ câu hỏi

| Tiêu chí | Bộ cũ | Bộ mới |
| --- | ---: | ---: |
| Số câu | 265 | 160, gồm 40 dev và 120 holdout |
| Số trang PDF được gắn căn cứ | 142 | 67, gồm 24 trang chưa có trong nhãn bộ cũ |
| Có từ hai trang căn cứ | 40 | 31 |
| Số câu thuộc chương 1, 3 và 5 | 48 | 92 |
| Đọc hình và đồ thị | 21 | 28 |
| Tình trạng nhãn | 265 nhãn chờ duyệt | 160 nhãn đã tự đối chiếu, chờ người duyệt thứ hai |

Bộ cũ dùng làm tập hồi quy vì kiến trúc đã được chọn qua nhiều vòng trên chính tập đó. Chương 2 và 4 chiếm 217/265 câu. Hai nhóm lý thuyết và tình huống đều đã đạt điểm tối đa trong lượt tốt nhất, còn nhóm đồ thị chỉ có một câu. Tài liệu gốc của các câu cũ chủ yếu được đánh dấu ở mức trang. Trên top 4 đã lưu, 255/265 câu có ít nhất một trang và 247/265 có đủ các trang. Trong nhóm nhiều trang, đủ tất cả ở 31/40 câu.

Bộ mới có 37 câu tổng hợp căn cứ, 27 câu phân biệt khái niệm hoặc điều kiện gần nhau, 32 câu tính, 15 câu tra bảng và 28 câu đọc hình hoặc đồ thị. Các câu còn lại kiểm tra kỹ năng đọc trực tiếp, so sánh và thứ tự thao tác. Hai tập dev và holdout tách theo trang căn cứ và họ tình huống. Có 11 câu holdout dùng biến thể công thức gần với bộ cũ. Đo riêng 109 câu còn lại khi đánh giá tổng quát hóa.

Mỗi câu có đáp án và căn cứ với trang PDF, trang in, vùng hình/bảng hoặc đề mục. Đã kiểm tra liên kết ID, cân bằng đáp án, câu trùng chính xác, tính tách biệt của hai split và tái tính 32 bài số. Các trang hình/bảng dùng để ra câu được đọc từ PDF. Người duyệt thứ hai cần xác nhận độc lập độ rõ của câu và phương án nhiễu. [Bộ câu hỏi và hướng dẫn](../mang-cong-nghiep-v2/README.md) · [Gói dùng trên Kaggle](../mang-cong-nghiep-v2.zip)

Thiết kế căn cứ và kiểm tra lối tắt tham khảo HotpotQA và MuSiQue. Các tình huống đổi điều kiện dùng nguyên tắc Contrast Sets. Câu số lưu phép tính theo hướng FinQA. Ba lượt có nguồn, bỏ nguồn và cấp căn cứ sạch dựa trên cách phân tách lỗi truy xuất, OCR và suy luận của RAGChecker và OHRBench. [HotpotQA](https://aclanthology.org/D18-1259/) · [MuSiQue](https://aclanthology.org/2022.tacl-1.31/) · [Contrast Sets](https://aclanthology.org/2020.findings-emnlp.117/) · [FinQA](https://aclanthology.org/2021.emnlp-main.300/) · [RAGChecker](https://proceedings.neurips.cc/paper_files/paper/2024/hash/27245589131d17368cccdfa990cbf16e-Abstract.html) · [OHRBench](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhang_OCR_Hinders_RAG_Evaluating_the_Cascading_Impact_of_OCR_on_ICCV_2025_paper.pdf)

## Độ chính xác trên bộ mới

Ba lượt giữ cùng Qwen, phương án, bộ tính và router. Lượt bỏ nguồn gửi câu hỏi và phương án. Lượt RAG dùng top 4 thực tế. Lượt căn cứ sạch cấp các ý đã đối chiếu trong gold để chẩn đoán. Lượt này giúp nhận diện phần có thể cải thiện và có thể mất thông tin ngữ cảnh bổ sung.

| Tập hoặc kỹ năng | Bỏ nguồn | RAG | Căn cứ sạch | RAG lấy đủ trang |
| --- | ---: | ---: | ---: | ---: |
| Dev | 26/40 | **32/40** | 38/40 | 29/40 |
| Holdout | 64/120 | **99/120** | 105/120 | 108/120 |
| Holdout bỏ các biến thể gần bộ cũ | 58/109 | **88/109** | 94/109 | 97/109 |
| Holdout nhiều trang căn cứ | 13/23 | **20/23** | 21/23 | 15/23 |
| Tổng hợp căn cứ · holdout | 15/28 | **24/28** | 26/28 | |
| Tính toán · holdout | 14/24 | **23/24** | 22/24 | |
| Tra bảng · holdout | 8/15 | **12/15** | 13/15 | |
| Đọc hình · holdout | 4/16 | **9/16** | 14/16 | |
| Đọc đồ thị · holdout | 0/3 | **0/3** | 2/3 | |

Đây là lượt chấm 160 câu ban đầu. RAG giúp thêm 41 câu holdout đúng và làm sai thêm 6 câu, chênh lệch ròng **35/120 câu**, tương đương **29,2 điểm phần trăm**. Căn cứ sạch cứu 18/21 câu RAG làm sai và làm sai thêm 12 câu. Có **15/21 câu sai** dù đã lấy đủ trang được đánh dấu. Một trang đúng có thể chứa nhiều mục và nhiều khối OCR. Cần kiểm tra cả nội dung từng đoạn.

- `MCNX-043`, `044`, `045` đều lấy PDF 118. Bản OCR giữ được nhãn và mốc tần số nhưng mất quan hệ mũi tên của các dải. Với mô tả trực tiếp từ ảnh, Qwen trả lời đúng 2/3.
- `MCNX-081` lấy PDF 169 về watchdog, thiếu PDF 172 về chế độ đẳng thời. `MCNX-101` lấy PDF 229 cho loại cáp và thiếu PDF 230 cho giới hạn spur ở 25 trạm. Cả hai đúng khi cấp đủ căn cứ sạch.
- `MCNX-150` ở lượt cấp căn cứ sạch lập đúng phép chia 85/10 và xác định cần làm tròn lên, rồi ghi chữ cái ứng với phương án khác. Đây là lỗi ở bước chọn phương án.

Trong 23 câu holdout nhiều trang, cấp đủ căn cứ sạch đạt 21/23, bỏ mẩu đầu đạt 18/23 và bỏ mẩu cuối đạt 17/23. Đây là phép rà lối tắt theo từng mục căn cứ. Kết quả tổng hợp theo họ tình huống trên holdout là 79,7%, dùng trọng số bằng nhau cho 51 họ.

Sau khi xem lời giải của `MCNX-098`, mình sửa “cỡ AWG lớn nhất” thành “trị số AWG ghi trong cột Kích cỡ lớn nhất”. Lượt đầu, RAG hiểu theo đường kính và chọn loại D. Chạy lại riêng câu đã sửa, RAG dùng đúng loại C và 400 m. Bỏ nguồn vẫn đúng, còn lượt căn cứ sạch đổi sang đáp án sai. Nếu cập nhật đúng câu này vào số liệu lượt đầu, RAG đạt **100/120**. Bảng trên giữ kết quả của lần chạy toàn bộ, còn gói câu hỏi dùng bản 2.1 đã sửa.

## Chỉ mục lưu sẵn

| Lượt | Tác vụ với chỉ mục | Thời gian |
| --- | --- | ---: |
| Dựng mới không ghi tệp | 702 chunk, BM25, embedding tài liệu | 10,15 s |
| Lần đầu dùng cache | Dựng và ghi chỉ mục | 8,80 s |
| Đã có cache | Đọc và xác thực tệp 1,63 MiB | **0,088 s** |

Cả hai đường dựng mới và nạp lại khớp từng chunk, BM25, vector và top 4 có thứ tự trên **425/425 câu**. Trên bộ cũ, top 4 truy xuất lại cũng khớp từng đoạn với bản dùng trong benchmark tính toán. Nạp model embedding mất **24,13 s** trong lượt đo. Vì vậy, 0,088 s chỉ là phần nạp chỉ mục. Truy xuất trên 160 câu đầu có trung vị **27 ms** và p95 **31 ms**.

Tệp chỉ mục lưu chunk, postings BM25 và vector tài liệu. Chữ ký kiểm tra bản OCR, mã dựng chỉ mục, phiên bản runtime và model embedding trước khi nạp. Lệnh dự đoán dùng tệp câu hỏi cùng chỉ mục từ sách. Tệp đáp án chỉ dùng khi đánh giá. [Mã chỉ mục](../../tools/rag_cache_index.py) · [Lệnh dự đoán và đo đối chứng](../../tools/rag_cache_eval.py)

## Cache prompt và đường suy luận

Bốn lượt đối chứng dùng chung 265 câu, top 4 đóng băng và thứ tự phương án cố định theo ID. Mức thời gian sau truy xuất lấy cùng tập câu đã làm nóng. Tắt cache bằng `cache_prompt=false` trong request. Lượt gom theo đoạn đầu giữ nguyên thứ tự bốn đoạn của từng câu và xuất lại theo ID đầu vào.

| Biến thể | Đúng / 265 | TB sau truy xuất | p95 | Token đầu vào được dùng lại ở lượt gọi đầu |
| --- | ---: | ---: | ---: | ---: |
| Đối chứng với lượt tính logits thứ hai | 248 | 1,40 s | 4,03 s | 3.165 |
| Bỏ lượt gọi thứ hai khi đã có đáp án hợp lệ | 248 | 1,54 s | 4,37 s | 3.165 |
| Bỏ lượt gọi thứ hai và tắt cache prompt | 249 | 1,41 s | 4,06 s | 0 |
| Bỏ lượt gọi thứ hai, bật cache và gom câu theo đoạn đầu | 248 | 1,59 s | 4,71 s | 3.165 |

Hai lượt có và bỏ lời gọi thứ hai cho cùng đáp án **265/265**. Cả 58 câu đi vào nhánh suy luận đều sinh chữ cái hợp lệ ngay ở lần đầu. Lượt tắt cache đổi một chữ cái ở `MCN-163`. Lượt gom câu cũng chỉ có bốn lượt gọi đầu tận dụng cache, bằng thứ tự ban đầu. Hai T4 trên máy dùng chung có tốc độ sinh token khác nhau dù số token và văn bản sinh ra ở hai lượt đầu trùng nhau. Chênh lệch wall-clock trong bảng dùng để mô tả từng phiên.

Đo lại tuần tự trên cùng T4 với 60 câu gồm 24 suy luận, 24 trả lời trực tiếp và 12 dùng bộ tính. Hai cấu hình khớp lựa chọn **60/60** và cùng đúng **55/60**. Thời gian trung bình sau truy xuất giảm **1,89 → 1,80 s/câu** (4,5%), p95 **5,00 → 4,71 s**, và thông lượng **0,530 → 0,554 câu/s**. Mỗi lượt gọi bổ sung trong nhóm suy luận tốn trung bình **175 ms**. Phép đo giữ nhánh dự phòng để lấy logits khi chưa trích được chữ cái hợp lệ.

Lượt chạy truy xuất lại và dùng đường suy luận đã tối ưu đạt **248/265**, khớp **265/265** lựa chọn với lượt đóng băng tương ứng. Gộp thời gian truy xuất và trả lời sau khởi động, bộ cũ đạt trung bình **1,42 s** và p95 **4,08 s**. Bộ mới đạt **1,43 s** và p95 **3,82 s**. Các số xác lập trên Tesla T4 của Kaggle, sau khi loại phép khởi động bị thiếu thư viện CUDA.

Lệnh `predict` đã chạy trên 9 câu đại diện cho 9 nhóm holdout. Lệnh nạp lại chỉ mục, truy xuất và xuất A–D theo thứ tự phương án gốc từ tệp câu hỏi. Cả 9 lựa chọn khớp lượt benchmark cùng cấu hình. Các tệp truy xuất theo từng câu trong gói kết quả dùng để phát lại phép đo. Lệnh `predict` tự truy xuất từ chỉ mục cho mỗi đầu vào mới.

### Thời gian tới token đầu tiên

Đo streaming trên cùng 23 câu trả lời trực tiếp, được chọn vì có chung đoạn truy xuất đầu trong từng nhóm. Mỗi cấu hình làm nóng model bằng một câu riêng. Đo từ phía client sau khi đã có ngữ cảnh.

| Biến thể prompt | TB tới token đầu | p95 | Token tái sử dụng |
| --- | ---: | ---: | ---: |
| Gom theo đoạn đầu, tắt cache | 0,748 s | 0,933 s | 0 |
| Thứ tự gốc, bật cache | 0,716 s | 0,927 s | 1.634 |
| Gom theo đoạn đầu, bật cache | 0,715 s | 0,932 s | 1.634 |
| Gom theo đoạn đầu và đặt đoạn chung vào message riêng | 0,724 s | 0,940 s | 1.652 |

Phép đặt message riêng kiểm tra khả năng lưu trạng thái ở ranh giới prompt đối với mô hình có thành phần hồi quy. Lượt này đo thời gian với một token sinh, còn accuracy được đo trên cấu hình đầy đủ. Cả hai cách gom cho kết quả sát thứ tự ban đầu. Mức p95 trên mẫu này khoảng 0,93 s với mọi cách. [Tài liệu llama.cpp b12946](https://github.com/ggml-org/llama.cpp/blob/b12946/tools/server/README.md) · [Mã khôi phục checkpoint](https://github.com/ggml-org/llama.cpp/blob/b12946/tools/server/server-context.cpp)

## Cấu hình dùng tiếp

1. Giữ **OCR hiện tại → chỉ mục lưu sẵn → BM25 + embedding + RRF top 4 → bộ tính xác định → Qwen 3.5 4B Q8**. Dùng chữ cái đã trích từ lời giải nếu hợp lệ. Giữ lời gọi logits dự phòng và thứ tự câu đầu vào.
2. Với ảnh và đồ thị, thêm biểu diễn giữ quan hệ mũi tên, chiều liên kết và khoảng giá trị ở cấp hình. Đánh giá trên các hình dev hoặc tập chẩn đoán mới. Với câu nhiều trang, thử lấy thêm đoạn tiếp nối có điều kiện rồi đo lại việc lấy đủ căn cứ và p95 trên cùng ngân sách ngữ cảnh.
3. Dùng chung chỉ mục giữa các lần khởi động với tài sản và chữ ký phù hợp. Với đa số câu mới, ưu tiên giảm số lần gọi model và kiểm soát lượng token suy luận. RAGCache và CacheBlend là hướng thử sau khi benchmark thực tế cho thấy tiền tố hay khối tài liệu lặp đủ nhiều. [RAGCache](https://arxiv.org/abs/2404.12457) · [CacheBlend](https://www.microsoft.com/en-us/research/wp-content/uploads/2024/09/eurosys25-final999.pdf)

[Bản ghi thí nghiệm và chỉ mục đã tạo](rag_cache_2026-12-04.zip) gồm đầu vào đã chấm, log dự đoán, thời gian, hồ sơ model, bản kiểm tra riêng MCNX-098 và mã chạy.

Sau khi tải và kiểm tra gói kết quả, hai T4 đều ở 0 MiB và 0% sử dụng. Jupyter trả HTTP 204 khi dừng phiên Kaggle 377846469. Danh sách phiên và kernel đều trống sau đó.

### Câu gần giống và câu gửi lại nguyên văn

Kiểm tra lại log Kaggle cho sáu cặp trong phép thử mới. Cả 12 câu ban đầu đều đúng. Với IEEE 802.3, tải 34 byte cần 12 byte PAD. Câu tải 17 byte dùng lại 926 token tiền tố và trả đúng 29 byte PAD. Hai câu Nyquist trả 54 và 24 kbit/s. Hai câu DeviceNet tách đúng thao tác sửa một thuộc tính với sửa một phần tử của thuộc tính.

Cache chỉ mục chứa dữ liệu từ sách. Mỗi yêu cầu chạy lại truy xuất từ nội dung câu và các phương án. Cache prompt tái sử dụng token chung từ đầu prompt. Đuôi chứa câu hỏi và lựa chọn mới vẫn được đưa vào lần sinh. Log hiện có xác nhận ví dụ câu gần giống ở trên. Phép đối chứng có chủ đích cho câu lặp nguyên văn và đảo lựa chọn đã được kiểm tra ở mức gửi yêu cầu mô phỏng, còn lượt đo trên GPU cần một phiên Kaggle mới. [Mã kiểm tra lặp và đổi dữ kiện](../../tools/rag_cache_probe.py) · [Cách chạy](../mang-cong-nghiep-v2/README.md)

### Cấu hình trả lời sớm và rà theo ngân sách

`predict --adaptive` lấy danh sách ứng viên RRF một lần. Lượt nhanh đưa tối đa bốn đoạn vào prompt. Số hiệu hình hoặc bảng rõ trong đề có thể giữ chỗ cho đoạn chứa chú thích OCR tương ứng. Sau bộ tính, Qwen chọn A–D bằng một token. Nếu không lấy được lựa chọn hợp lệ hoặc request lỗi, hệ thống dùng đối sánh từ khóa giữa phương án và đoạn truy xuất để tạo đáp án dự phòng và gắn cờ rà.

Runner ghi đáp án từng câu ngay khi có kết quả và công bố đủ đáp án trước lượt rà. Câu yếu được ưu tiên dựa trên khoảng cách điểm giữa hai lựa chọn đứng đầu, khối lượng điểm dành cho A–D và tín hiệu dạng câu. Ngưỡng khởi điểm là 0,45 cho chênh lệch điểm tương đối và 0,20 cho khối lượng điểm A–D. Đây là tín hiệu xếp hàng, chưa hiệu chỉnh thành xác suất đúng. Lượt rà có thể đưa thêm hai đoạn từ các trang khác. Hệ thống chỉ nhận kết quả đến đúng hạn, có chữ cái ở dòng cuối và trích dẫn một đoạn thực sự có mặt trong prompt. Việc trích dẫn hợp lệ là kiểm tra định dạng căn cứ. [Mã chế độ trả lời sớm](../../tools/rag_adaptive.py)

Mặc định thử 15 giây rà cho cả lô và timeout 3 giây mỗi request rà. Đây là ngân sách thử nghiệm ở cấp client. Trước mọi lượt rà, file đáp án nhanh đầy đủ đã được công bố. Chưa đo độ đúng và thời gian của chế độ này trên GPU. Cấu hình benchmark trước vẫn chạy qua `predict` với các tham số cũ.

Phát lại phần chọn đoạn trên top 4 đã lưu với các câu có số hiệu hình hoặc bảng rõ ràng. Sau khi ưu tiên đoạn có chú thích tương ứng, tỷ lệ lấy đủ trang tăng từ **6/12 → 10/12 dev** và **41/45 → 45/45 holdout**. Đây là phép đo đủ trang, chưa đo chất lượng đọc hình hay độ chính xác đáp án. Kiểm tra mô phỏng còn xác nhận đáp án được ghi trước lượt rà, giữ nguyên khi lượt rà đến muộn và ánh xạ đúng về thứ tự phương án gốc.
