# Kiểm thử kiến trúc RAG thi đấu trên bộ nội bộ và bộ đồng đội

## Phạm vi đo

Thể lệ cho 90 giây mỗi câu, trả lời sai thì chuyển lượt. Thời gian của lượt thử được đo khi máy đã nạp và làm nóng model. Điểm đúng trong 1, 3, 5 và 10 giây giúp so các phương án trong phần thời gian suy luận còn lại sau khi nhập tay. [Thể lệ BTC](../../docs/btc/PhoBien_TheLe_AI4Industry_2026.pdf)

Đối chứng dùng cùng OCR book_ghep, BM25 + Vietnamese_Embedding FP16, RRF lấy bốn đoạn, bộ tính hiện có và Qwen3.5-4B Q8_0 qua llama.cpp b12946. Giữ thứ tự các phương án để sát lúc thi. Dùng hai Tesla T4 để chia câu. Mỗi câu được xử lý trên một T4. Khi cần chạy hai biến thể cho cùng câu, đảo thứ tự chạy theo vị trí và dùng chung truy xuất. Các đường xử lý trùng nhau dùng chung dự đoán và thời gian đo của đối chứng. Cả hai lượt dùng cache prompt.

Ba thay đổi được thử trên 70 câu build.

- Chọn tập chữ cái trực tiếp bằng grammar, một lượt xuất ngắn.
- Xuất bốn ký tự 0/1 theo A–D, một lượt và chuyển thành tập đáp án trong Python.
- Giữ tối đa hai đoạn có số hiệu bảng/hình được nêu trong câu hỏi. Tổng ngân sách vẫn là bốn đoạn.

Grammar kiểm soát dạng đầu ra. Kết quả được chấm theo tập đáp án chính xác. Phân tích nguồn dựa trên trang PDF của từng đoạn và bộ trang đủ cho ít nhất một tập evidence tối thiểu. Trang có mặt trong top 4 vẫn cần kiểm tra phần nội dung thực tế khi điều tra lỗi. [GBNF tại llama.cpp b12946](https://github.com/ggml-org/llama.cpp/blob/b12946/grammars/README.md) · [Lost in the Middle](https://aclanthology.org/2024.tacl-1.9/) · [RAGChecker](https://proceedings.neurips.cc/paper_files/paper/2024/hash/27245589131d17368cccdfa990cbf16e-Abstract.html)

Tiêu chí chọn nhánh nhiều đáp án trên build là giữ số câu đúng và tối đa một ca đối chứng đang đúng chuyển thành sai. Trong các phương án đạt tiêu chí, ưu tiên p95 thấp hơn. Ưu tiên số hiệu hình/bảng nếu có lãi ròng về số câu đúng trên các ca thay đổi đoạn nguồn. Nếu các phương án đều không qua ngưỡng, chọn biến thể có điểm build tốt nhất để đối chứng nghiên cứu và giữ cấu hình thi hiện tại.

Sau khi khóa cấu hình, chạy chung 15 validation của pilot và 350 câu do đồng đội soạn. Bộ đồng đội dùng cùng PDF, các câu đều `pending_review` và chưa chia split. Kiểm tra đối chiếu chuẩn hóa câu hỏi và tập phương án với 85 câu build/validation nội bộ cho 0 mục trùng. Kiểm tra từ ngữ theo Jaccard ngưỡng 0,65 cũng không có ứng viên. Các bộ có thể dùng cùng kỹ năng hoặc cùng dữ kiện trong sách. Độ bao phủ của bộ đồng đội nghiêng mạnh về câu một đáp án và có 38/39 câu nhiều đáp án cần chọn ba phương án. Gold dùng ở bước chấm offline. Phiên bản nguồn là commit `a31026d385079afbd771d2107c424d498662c9fd`. [Kho câu hỏi đồng đội](https://github.com/nddKhanh/ai4industry-question-bank/tree/a31026d385079afbd771d2107c424d498662c9fd)

## Kết quả đối chứng

| Tập và cấu hình | Đúng | p50 | p95 | Đúng trong 5 s |
| --- | ---: | ---: | ---: | ---: |
| Build · hệ hiện tại | 63/70 | 0,88 s | 11,01 s | 48/70 |
| Validation · hệ hiện tại | 13/15 | 5,54 s | 18,52 s | 7/15 |
| Validation · nhiều đáp án xuất thẳng chữ cái | 12/15 | 0,81 s | 18,52 s | 11/15 |
| Đồng đội · hệ hiện tại | **330/350** | 0,90 s | 10,07 s | 292/350 |
| Đồng đội · nhiều đáp án xuất thẳng chữ cái | **324/350** | 0,87 s | 4,11 s | 318/350 |

| Nhóm trong bộ đồng đội | Hệ hiện tại | Xuất thẳng chữ cái ở nhánh nhiều đáp án | p95 hiện tại |
| --- | ---: | ---: | ---: |
| Một đáp án | 273/286 | 273/286 | 4,42 s |
| Nhiều đáp án | **32/39** | **26/39** | 10,64 s |
| Đúng/sai | 25/25 | 25/25 | 0,92 s |
| Tính toán | 29/35 | 29/35 | 6,79 s |
| L4 | 14/16 | 14/16 | 19,81 s |

Trên 14 câu nhiều đáp án của build, nhánh hiện tại đạt 13/14 với p95 11,28 giây. Xuất thẳng chữ cái đạt 6/14 với p95 0,66 giây. Bốn bit đạt 3/14 với p95 1,22 giây. Ưu tiên số hiệu hình/bảng không thay đoạn nào trên build. Nhánh xuất thẳng chữ cái được khóa làm đối chứng tốc độ cho lần chạy chéo. Nó làm sai thêm 6 câu và cứu 0 câu trên bộ đồng đội. Riêng nhóm nhiều đáp án, p95 giảm từ 10,64 xuống 1,22 giây. Nhánh hiện tại dùng lượt gọi dự phòng ở 19/39 câu của bộ đồng đội và 8/14 câu build.

Mọi câu trong lượt bộ đồng đội hoàn tất trong giới hạn backend, chậm nhất 19,81 giây. Số đo bắt đầu từ truy xuất sau khởi động. Trong phiên mới, nạp llama-server mất khoảng 68 giây và yêu cầu làm nóng đầu mất khoảng 58 giây. Cùng phiên, lần nạp lại mất khoảng 3 giây, làm nóng lần sau mất khoảng 1 giây và đọc chỉ mục 702 đoạn đã lưu mất khoảng 0,08 giây.

## Chẩn đoán và nhánh tính toán

- **Căn cứ.** Top 4 chứa đủ bộ trang evidence tối thiểu ở 329/350 câu. Trong 20 câu sai của đối chứng, 17 câu đã có đủ trang. Cả 6 câu tính sai đều có đủ trang theo nhãn. Hai bộ câu hỏi có bài đọc quy ước Manchester-II cùng bám PDF 94. Đây là một ca trùng kỹ năng và căn cứ dù kiểm tra từ ngữ không đánh dấu trùng.
- **Tính toán xác định.** Thử chọn tốc độ PROFIBUS từ bảng khoảng cách và ngưỡng daisy-chain, cùng tính số bit truyền INTERBUS từ các trường khung và số bit/ký tự. Mã yêu cầu đủ tham số trong đề và các đoạn đã truy xuất mới trả đáp án. Phát lại trên build có hai câu đủ điều kiện, sửa một câu sai và cho cùng đáp án ở câu đối chứng đã làm đúng. Phát lại trên bộ đồng đội, chỉ một câu đủ điều kiện và được sửa đúng. Câu này dùng cùng mẫu công thức INTERBUS với một giá trị payload khác. Từ PDF 214, bài đồng đội có `(20 + 2 + 2 + 2) × (8 + 5) = 338 bit`. Đây là replay trên nguồn đã lấy, chưa là phép đo độ trễ của nhánh mới trong pipeline thi.
- **Chọn câu để rà lại.** Trong 219 câu một đáp án do model chọn trực tiếp, 8 câu có chênh lệch điểm giữa hai phương án đầu dưới 0,5. Nhóm này đúng 4/8 và chứa 4 trong 6 lỗi của đường chọn trực tiếp. Nhóm chênh lệch ít nhất 0,8 đúng 204/206. Số liệu này gợi ý đặt ưu tiên rà, cần xác minh chính sách trên dữ liệu mới trước khi dùng để chốt đáp án.

Rà sáu lỗi tính của đối chứng theo các đoạn OCR đã truy xuất giúp chọn phép tính tiếp theo.

| Bài trong bộ đồng đội | Giá trị kiểm tra | Dữ kiện cần giữ khi lập chỉ mục |
| --- | --- | --- |
| Nhồi bit CAN, PDF 90 | `111110111110` | Quy tắc chèn sau mỗi năm bit 1, kể cả khi nhóm thứ hai kết thúc chuỗi |
| LRC Modbus, PDF 205 | `7E hex` | Tổng là `82 hex`, lấy số đối modulo 256 |
| Chọn chiều dài MBP, PDF 114–115 | 1.300 m | Dòng 209 mA, bộ nguồn IV, cột 250 mA và hàng tiết diện 0,8 mm² |
| Kích thước khung Modbus, PDF 201–202 | ASCII 17 ký tự, RTU 8 byte | ASCII dùng hai ký tự mỗi byte cùng dấu đầu và CRLF. RTU dùng CRC hai byte |
| Số bit INTERBUS, PDF 214 | 338 bit | Cộng đủ overhead trước khi nhân 13 bit mỗi ký tự |
| Số kênh AS-i, PDF 221 | 100 vào và 100 ra | 25 trạm nhân 4 trong mỗi chiều. 124 là mức tối đa của 31 trạm |

LRC và AS-i có dữ kiện then chốt ngay trong đoạn model đã nhận. Bài khung Modbus cần ghép nhiều đoạn, phần bảng trường ASCII trong một đoạn còn bị cắt ở biên. Nên ưu tiên hai thao tác khác nhau ở bước chuẩn bị dữ liệu. Giữ nguyên khối mô tả một cấu trúc khung để truy xuất đủ trường, rồi đưa bài có quy tắc đã xác định sang bộ tính. Các họ phát hiện sau khi xem bộ đồng đội cần câu kiểm tra mới với tham số khác.

## Một lượt đối chiếu ngắn từng lựa chọn

Mỗi dòng A–D có một dữ kiện quyết định và một bit chọn hoặc loại. Grammar giới hạn độ dài dòng và chỉ nhận tập có hai hoặc ba đáp án, đúng phạm vi của các bộ thử lần này. Khi đầu ra không hợp lệ, benchmark gọi nhánh suy luận hiện tại theo thời gian còn lại. Prompt và grammar được khóa trước khi phân tích lỗi cụ thể của bộ đồng đội.

Trong lượt ghép cặp mới trên 14 câu build nhiều đáp án, nhánh đối chiếu ngắn đạt 13/14, p95 3,33 giây. Nhánh hiện tại trong cùng lượt đạt 12/14, p95 12,20 giây. Kết quả qua ngưỡng đưa vào đánh giá chéo đã đặt trước, gồm mất tối đa một câu đúng ròng, tối đa hai ca đang đúng chuyển thành sai và giảm p95. Đối chứng đạt 13/14 ở lượt build trước. Các so sánh tốc độ và điểm của nhánh này dùng đối chứng được chạy ghép cặp.

| Tập nhiều đáp án | Đúng hiện tại → ngắn | p50 hiện tại → ngắn | p95 hiện tại → ngắn | Đúng trong 5 s hiện tại → ngắn | Cứu / làm sai thêm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Build, 14 câu | 12 → 13 | 9,29 → 1,86 s | 12,20 → 3,33 s | 0 → 13 | 2 / 1 |
| Validation nội bộ, 6 câu | 5 → 6 | 9,17 → 2,06 s | 11,43 → 2,84 s | 0 → 6 | 1 / 0 |
| Đồng đội, 39 câu | 32 → 32 | 9,30 → 2,19 s | 10,84 → 4,01 s | 0 → 32 | 3 / 3 |

Cả 59 câu trả về định dạng hợp lệ trong lượt đối chiếu ngắn. Trên bộ đồng đội, cả hai nhánh cùng đúng 32/38 câu có ba phương án đúng và cùng sai câu có hai phương án đúng. Có sáu câu đổi trạng thái đúng/sai giữa hai nhánh dù tổng điểm bằng nhau. Nhánh ngắn phù hợp để thử hiển thị đề xuất sớm và thu thêm số liệu. Chuyển mặc định cần thêm một bộ đánh giá có cân bằng số lựa chọn đúng và có ca phủ định, tổ hợp A/B, phương án đảo thứ tự và đề nhập tay. Giữ nhánh hiện tại là đáp án mặc định trong bản thi đang có.

## Ưu tiên cho bản thi tiếp theo

Luồng thí nghiệm tiếp theo dùng đầu vào chung đã có. Sau khi nhận đề, router xác định dạng câu và truy xuất một lần. Ưu tiên bộ tính khi nhận đủ bằng chứng có đơn vị. Nhánh nhiều đáp án có thể sinh một đề xuất sớm sau khi kiểm tra định dạng. Khi bằng chứng thiếu, xuất hiện phủ định phức tạp hoặc có mâu thuẫn giữa các lựa chọn, tiếp tục rà và ghi riêng thời gian của bản đầu và bản đã rà. Chính sách nhận diện và kế hoạch rà là phần thiết kế cần thử, vì benchmark này cấp sẵn loại câu.

- Làm nóng embedding, chỉ mục và LLM trước khi bắt đầu trận. Lượt đầu có tải GPU khác rõ rệt với lượt sau, nên cần ghi thời gian sẵn sàng riêng với thời gian trả lời. Dành 90 giây cho cả nhập tay và quyết định nộp.
- Giữ cache chỉ mục có chữ ký OCR, model embedding và runtime. Nếu thêm cache kết quả, định danh bằng toàn bộ câu hỏi, các phương án theo thứ tự và phiên bản dữ liệu, model, chính sách suy luận. Đo riêng câu lặp và các cặp chỉ đổi phủ định, số, đơn vị hay vị trí phương án. [Kết quả kiểm tra cache chỉ mục](RAG_CACHE_BENCHMARK.md)
- Đưa bảng, hình và công thức vào chỉ mục dưới dạng dữ kiện có số hiệu, trang, phạm vi và đơn vị. Với bài số, tách đại lượng, điều kiện và gói dữ liệu trước khi gọi các phép tính xác định. Rà lỗi theo đoạn được trích và tính riêng tín hiệu thiếu nguồn với tín hiệu dùng sai nguồn. [OHRBench](https://arxiv.org/abs/2412.02592) · [Program of Thoughts](https://openreview.net/forum?id=YfZ4ZPt8zd)
- Khi thử lại nhánh trả lời sớm, dùng chênh lệch hai lựa chọn dẫn đầu để ưu tiên câu cần rà cùng tín hiệu dạng câu và bằng chứng. Thử nghiệm chính sách rà trên dữ liệu phát triển theo nhóm câu, rồi khóa chính sách trước một bộ độc lập mới. Đo số đáp án được cứu, số đáp án đúng bị đổi sai và độ trễ trên từng nhóm. Các tín hiệu điểm token là đầu vào cho quyết định rà và cần hiệu chỉnh riêng theo định dạng. [Selective Question Answering](https://aclanthology.org/2025.acl-short.50/) · [Nghiên cứu hiệu chỉnh cho câu có nhiều đáp án](https://arxiv.org/abs/2602.07842)

## Lưu kết quả

Gói kết quả gồm dự đoán theo từng câu, độ trễ, thống kê đối chứng, mã và cấu hình từng lần chạy. Manifest ghi phiên bản và mã băm đầu vào để có thể chấm lại với nguồn tương ứng. Đáp án và nguyên văn bộ câu hỏi đồng đội nằm ở kho nguồn. Tập holdout nội bộ được giữ riêng. [Gói kết quả](rag_exam_architecture_2026-12-05.zip) · [Mã benchmark](../../tools/rag_exam_experiment.py) · [Mã chấm](../../tools/score_rag_exam_experiment.py) · [Hai phép tính thử nghiệm](../../tools/rag_numeric_probe.py)

Phiên Kaggle đã được tắt sau khi tải kết quả. API trả HTTP 204 và xác nhận còn 0 session, 0 kernel.
