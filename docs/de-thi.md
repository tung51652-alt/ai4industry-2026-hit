# AI4Industry Challenge 2026 — Tài liệu chung của đội

> Bản phân tích theo điều lệ ban đầu. Tài liệu phổ biến bổ sung nêu các dạng một đáp án, nhiều đáp án và đúng/sai. Xem hai tài liệu của BTC khi xác định quy cách thi và README dự án để xem cấu hình đang thử. [Tài liệu phổ biến](btc/PhoBien_TheLe_AI4Industry_2026.pdf) · [README dự án](../README.md)

**Mục tiêu.** Xây dựng hệ thống RAG chạy offline để chọn một đáp án A/B/C/D cho mỗi tình huống kỹ thuật công nghiệp. LLM sinh đáp án tối đa **7 tỷ tham số**. Theo Điều 6, độ chính xác trên bộ đề riêng chiếm **70%** và hiệu năng, độ ổn định chiếm **15%**. [Thể lệ AI4Industry Challenge 2026](btc/The_le_cuoc_thi_AI_for_Industry_HaUI.pdf)

**Trạng thái dữ liệu.** Đội đang dùng sách Mạng truyền thông công nghiệp do BTC cấp và hai bộ câu hỏi nội bộ để thử nghiệm. Lịch, cấu hình thi và quy cách nộp áp dụng theo thông báo của BTC. [Sách nguồn](btc/Data-AI4I-Hackathon.pdf) · [Điều 4 và 12](btc/The_le_cuoc_thi_AI_for_Industry_HaUI.pdf) · [Bộ câu hỏi và phép đo RAG](../eval/ket_qua/RAG_CACHE_BENCHMARK.md)

## 1. Bài toán và thể thức

| Thành phần | Yêu cầu theo thể lệ |
| --- | --- |
| Đầu vào | Câu hỏi tình huống và bốn phương án. Tình huống có thể kèm triệu chứng, log lỗi, sơ đồ hoặc thông số kỹ thuật. |
| Phạm vi | Chẩn đoán, sửa chữa và vận hành mạng, hệ thống máy tính và thiết bị công nghiệp. Nội dung có thể gồm phần cứng/phần mềm, PLC/SCADA cơ bản và an toàn thông tin công nghiệp. |
| Đầu ra | Một đáp án A, B, C hoặc D cho mỗi câu, qua file hoặc API theo đặc tả được BTC công bố. |
| Bắt buộc dùng RAG | Số hóa, lập chỉ mục và truy xuất kho tri thức. Kết quả truy xuất phải phục vụ việc sinh đáp án. |
| Dữ liệu công khai | BTC cung cấp tài liệu tri thức nền để xây kho tra cứu và bộ câu hỏi mẫu để phát triển, kiểm thử. |
| Bộ đề riêng | Mỗi đội bốc thăm trong ngày thi. Theo thể lệ, bộ đề có cấu trúc, định dạng và mức độ khó tương đương bộ mẫu, với câu hỏi hoặc tình huống khác. |

Nguồn đối chiếu ở [Điều 1, 3 và 5](btc/The_le_cuoc_thi_AI_for_Industry_HaUI.pdf).

Đội gồm 3–5 thành viên cùng trường, một đội trưởng và tối đa một giảng viên cố vấn. Mỗi sinh viên đăng ký một đội. Cố vấn không trực tiếp lập trình trong ngày thi. [Điều 2](btc/The_le_cuoc_thi_AI_for_Industry_HaUI.pdf)

## 2. Lịch, bài nộp và cách chấm

| Mốc ghi trong PDF | Việc tương ứng |
| --- | --- |
| 04/11–01/12/2026 | Đăng ký và giải đáp thắc mắc. |
| 15/11/2026 | Mốc dự kiến công bố tài liệu và câu hỏi mẫu theo PDF. |
| 07–10/12/2026 | Nộp báo cáo kỹ thuật và mã nguồn hoặc hệ thống nháp để BTC kiểm tra tính hợp lệ. |
| 12–13/12/2026 | Triển khai trên hạ tầng BTC, bốc thăm và chạy suy luận tự động. |
| 18–19/12/2026 | Đối chiếu kết quả, phản biện nếu có và trao giải. |

Điều 5 nêu **60–90 phút/đội** như ví dụ. Tương tự, Điều 8 nêu **Docker** như ví dụ về hình thức đóng gói. Đội cần chờ thông số và đặc tả chính thức. Nếu cần khiếu nại, đội có **15 phút** sau khi công bố kết quả sơ bộ để gửi văn bản tới BGK. [Điều 4, 5, 8 và 12](btc/The_le_cuoc_thi_AI_for_Industry_HaUI.pdf)

| Tiêu chí theo Điều 6 | Trọng số | Căn cứ chấm |
| --- | ---: | --- |
| Độ chính xác | 70% | Số câu đúng chia cho tổng số câu của bộ đề riêng. |
| Hiệu năng và độ ổn định | 15% | Thời gian suy luận trung bình mỗi câu và độ ổn định trong phiên thi. |
| Chất lượng kỹ thuật | 10% | Báo cáo, kiến trúc RAG và phần phản biện nếu có. |
| Tuân thủ | 5% | Kiểm tra tính hợp lệ tại checkpoint và trong ngày thi. |

Khi bằng tổng điểm, Điều 6 ưu tiên lần lượt độ chính xác, tổng thời gian xử lý và đánh giá kỹ thuật. Điều 3.3 mô tả thứ hạng dựa hoàn toàn trên độ chính xác. Cách xếp hạng áp dụng cần BTC xác nhận. [Điều 3.3 và 6](btc/The_le_cuoc_thi_AI_for_Industry_HaUI.pdf)

## 3. Tuân thủ và checklist trước khi nộp

| Quy định | Cách kiểm tra trong đội |
| --- | --- |
| **LLM sinh đáp án ≤ 7 tỷ tham số** · Điều 3.2, 7 | Kiểm tra số tham số tổng cộng theo đúng checkpoint. Lượng tử hóa giảm số bit biểu diễn trọng số và giữ nguyên số lượng tham số. |
| **Chạy offline** · Điều 3.2, 5, 8 | Chạy từ môi trường sạch khi đã ngắt mạng. Kiểm tra LLM, embedding, kho vector, reranker nếu có và các bước nạp thư viện, trọng số hoặc tokenizer. Thể lệ cho phép dùng tài nguyên riêng hoặc cloud ở giai đoạn phát triển, huấn luyện. |
| **Trọng số giữ nguyên trong giờ thi** · Điều 3.2, 5 | Có thể fine-tune trước khi thi. Lưu đúng phiên bản đã đăng ký. Trong giờ thi, chỉ vận hành và xử lý sự cố trong phạm vi BTC cho phép. Cấm tra cứu Internet hoặc gọi model bên ngoài. |
| **Tính trung thực** · Điều 7 | Cấm tiếp cận trước bộ đề riêng, can thiệp việc bốc thăm, đưa cứng đáp án mẫu để đối phó và sao chép mã nguồn hoặc hệ thống mà thiếu phần phát triển riêng. |
| **Giấy phép** · Điều 10 | Lưu nguồn và giấy phép của model, thư viện và dữ liệu. Dùng tài nguyên có quyền sử dụng hợp lệ và có thể cung cấp nguồn khi được yêu cầu. |

Vi phạm có thể dẫn đến nhắc nhở và yêu cầu khắc phục, trừ điểm hoặc hủy kết quả, tùy mức độ. [Điều 3, 5, 7, 8 và 10](btc/The_le_cuoc_thi_AI_for_Industry_HaUI.pdf)

**Ví dụ đối chiếu trần 7B.** Model card ghi `Qwen2.5-7B-Instruct` có **7,61B** tham số tổng cộng, vượt mức 7 tỷ nếu áp dụng đúng con số trong PDF, kể cả ở 4-bit. `Qwen3-4B-Instruct-2507` có **4,0B**, nằm trong trần được nêu cho LLM sinh đáp án. Điều 3.2 gắn trần với LLM sinh câu trả lời, nhưng Điều 7 dùng từ “mô hình” rộng hơn. Cách tính embedding và reranker cần được xác nhận riêng. [Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) · [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) · [Tài liệu lượng tử hóa](https://huggingface.co/docs/transformers/quantization/overview)

- [ ] Lưu tên, phiên bản, vai trò, số tham số, định dạng trọng số và giấy phép của từng mô hình.
- [ ] Chạy trọn luồng offline từ đọc đề đến xuất đáp án. Kiểm tra từng câu có đúng một nhãn A/B/C/D.
- [ ] Giữ câu hỏi và đáp án dùng để đánh giá nội bộ ngoài dữ liệu tra cứu của pipeline thi.
- [ ] Chuẩn bị báo cáo kỹ thuật, lưu cấu hình đã nộp và hướng dẫn khởi động lại trên hạ tầng thi.
- [ ] Kiểm tra bài nộp và chạy thử trên cấu hình, giao diện chấm và thời lượng BTC quy định khi có đặc tả.

## 4. Thông tin cần BTC xác nhận

| Câu hỏi | Quyết định phụ thuộc |
| --- | --- |
| Trần 7B được tính thế nào với embedding và reranker? | Chốt danh sách mô hình nộp. |
| Đội có thể đưa tài liệu bổ sung ngoài kho BTC cấp vào chỉ mục hay không? | Chốt nguồn dữ liệu và giấy phép. |
| Khi nào có bộ mẫu? Dữ liệu vào gồm text, ảnh hay cả hai? Đầu ra là file hay API? | Chốt khâu đọc đề, xử lý sơ đồ và xuất đáp án. |
| GPU/VRAM, số câu, thời lượng và quy cách đóng gói cụ thể là gì? | Chọn lượng tử hóa, mức song song và cách kiểm thử tải. |
| BTC áp dụng Điều 3.3 hay công thức tổng hợp ở Điều 6 khi xếp hạng? | Xác định mức ưu tiên giữa độ chính xác và hiệu năng. |

## 5. Giả thuyết về phần khó

Thể lệ xác nhận đề có dạng tình huống. Mức độ phổ biến của từng dạng dưới đây cần kiểm tra lại khi có bộ mẫu. [Điều 3.1 và 3.3](btc/The_le_cuoc_thi_AI_for_Industry_HaUI.pdf)

| Giả thuyết | Dấu hiệu hệ thống mắc lỗi | Ca kiểm thử |
| --- | --- | --- |
| Đáp án nhiễu đều hợp lý nếu bỏ qua yêu cầu của câu | Model chọn biện pháp khắc phục dù đề hỏi bước kiểm tra đầu tiên, hoặc đảo điều kiện trong câu hỏi dạng *ngoại trừ*. | Giữ nguyên tình huống, đổi yêu cầu giữa nguyên nhân, bước kiểm tra tiếp theo và phương án không phù hợp. |
| Mã lỗi hoặc bảng tra cần đúng ngữ cảnh | Tìm đúng mã lỗi nhưng sai dòng thiết bị hay firmware. Đoạn trích mất tên cột, đơn vị hoặc điều kiện áp dụng. | Dùng hai đoạn có cùng từ khóa nhưng khác phiên bản. Kiểm tra đoạn tìm được và đáp án đã chọn. |
| Một số câu cần ghép nhiều bằng chứng | Top-k chứa nhiều đoạn lặp lại cùng một dấu hiệu và thiếu căn cứ thứ hai. | Tạo câu cần hai đoạn nguồn. Đo tỷ lệ tìm đủ cả hai và kết quả khi cấp cả hai cho LLM. |
| Câu hỏi và tài liệu dùng thuật ngữ khác nhau | Bỏ sót đoạn liên quan khi đề dùng mô tả tiếng Việt hoặc viết tắt, còn tài liệu dùng thuật ngữ tiếng Anh. | Dùng nhiều cách diễn đạt cho một tình huống. Thêm các ca yêu cầu khớp chính xác mã lỗi để so sánh BM25 với embedding. |
| Một số dữ kiện có thể nằm trong ảnh hoặc bảng scan | Khâu đọc tài liệu làm mất nhãn cổng, liên kết giữa thiết bị hoặc ô bảng. | Thử với bảng scan và sơ đồ có nhãn. Quyết định cách xử lý ảnh sau khi thấy định dạng đầu vào từ BTC. |

**Ví dụ tự soạn.** Ứng dụng trên máy trạm báo không kết nối được tới máy chủ nội bộ bằng tên. Hai câu có cùng câu hỏi “bước kiểm tra tiếp theo là gì?” và chỉ khác kết quả phân giải tên. Nếu phân giải thất bại, phương án phù hợp có thể là kiểm tra cấu hình phân giải tên. Nếu tên đã phân giải đúng IP, phương án phù hợp có thể là kiểm tra khả năng kết nối tới cổng dịch vụ. Bộ phương án và đoạn căn cứ phải giúp xác định một đáp án duy nhất ở mỗi biến thể.

## 6. Kế hoạch đánh giá trước khi có bộ mẫu

1. **Chuẩn bị bộ câu hỏi có căn cứ.** Lưu đáp án, chủ đề, dạng khó và một hoặc nhiều đoạn nguồn cho mỗi câu. Cho một thành viên khác kiểm tra các câu có hai phương án dễ tranh luận. Giữ một phần câu hỏi để đánh giá sau khi tinh chỉnh.
2. **So sánh truy xuất trong cùng điều kiện.** Chạy LLM đơn lẻ làm đối chứng nội bộ, sau đó chạy lần lượt RAG với BM25, embedding và truy xuất kết hợp. Dùng cùng bộ câu, cùng LLM và cùng mẫu prompt. Với các cấu hình RAG, giữ cùng ngân sách ngữ cảnh. Đo các phiên bản lượng tử hóa trong một lượt riêng để giảm nhiễu khi so sánh.
3. **Đo chất lượng và chi phí.** Báo cáo số câu đúng trên tổng số câu, tỷ lệ câu tìm được đủ đoạn căn cứ trong top-k, thời gian trung bình mỗi câu, tổng thời gian và số câu thiếu hoặc sai định dạng. Ghi cấu hình chạy và thiết bị đo bên cạnh kết quả. Kết quả trên bộ tự soạn dùng để chẩn đoán, chưa thể suy ra điểm trên bộ đề riêng.
4. **Kiểm tra nguyên nhân của câu sai.** Chạy lại với các đoạn căn cứ do người soạn đánh dấu. Nếu model trả lời đúng sau khi thay ngữ cảnh, xem lại khâu đọc tài liệu, chia đoạn và truy xuất. Nếu vẫn sai, kiểm tra tính đầy đủ của căn cứ, độ rõ của câu hỏi, prompt và khả năng phân biệt phương án của LLM.
5. **Cập nhật sau khi nhận bộ mẫu.** Đối chiếu năm giả thuyết với dữ liệu thật và chạy lại các phép so sánh. Chọn thay đổi tiếp theo dựa trên lỗi lặp lại và tác động đo được lên accuracy, thời gian hoặc độ ổn định.
