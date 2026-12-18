# Dán ảnh câu hỏi tiếng Việt

Sao chép ảnh hoặc văn bản của một câu, gồm lời dẫn và toàn bộ phương án. Nhấn Ctrl+V hoặc ⌘V trên trang Bàn trả lời. Ứng dụng thay nội dung ô nhập bằng văn bản nhận dạng, gọi API trả lời và hiển thị đáp án. Có thể sửa đề rồi nhấn Ctrl+Enter. Khi ảnh lỗi, ô nhập cũ được giữ nguyên. Mỗi lần dán sẽ thay toàn bộ đề cũ và tự gửi một lần. Nếu clipboard có cả ảnh lẫn chữ, ứng dụng ưu tiên ảnh. Khi hệ thống đang trả lời, hãy đợi kết quả trước khi dán câu mới.

Ảnh PNG, JPEG hoặc WebP tối đa 8 MiB, 10 triệu pixel và 8.000 pixel mỗi chiều. Nên dùng chữ rõ trên một cột. Kiểm tra số, đơn vị, chỉ số, dấu phủ định và các lựa chọn. OCR không suy luận sơ đồ. Hình ảnh được xử lý trong bộ nhớ. Giao diện lưu bản nháp văn bản trong localStorage như trước.

## Qwen Vision trên GPU

Bản mặc định nạp thêm [mmproj BF16 của Qwen3.5-4B](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF/tree/8d43d974efc48399cb58957ad49c8b26bf5a109c) vào cùng tiến trình llama-server. Mô hình chép lời dẫn, đề và từng phương án theo nhãn. Máy chủ kiểm tra cấu trúc, ghép lại văn bản rồi chuyển cho bộ phân tích và RAG sẵn có. Nếu thiếu phương án hoặc nhận ra nhiều câu, giao diện yêu cầu chụp lại. Khi không có tệp mmproj, hệ thống dùng Tesseract cũ. Kiểm tra nhãn **Qwen Vision** ở đầu trang để xác nhận chế độ đang chạy.

| Thành phần | Số phần tử trọng số |
|---|---:|
| Qwen3.5-4B Q8_0 | 4.205.751.296 |
| Bộ mã hóa ảnh và phép chiếu BF16 | 333.514.240 |
| Vietnamese_Embedding | 567.754.752 |
| **Tổng** | **5.107.020.288** |

Số liệu tính từ tích các chiều của từng tensor trong hai tệp GGUF và tệp safetensors. Phần ngôn ngữ dùng chung giữa nhận dạng và trả lời. Tesseract không chạy cùng lúc với đường xử lý ảnh này.

Trong Docker offline, toàn bộ suy luận diễn ra tại máy chủ cục bộ. Khi kết nối GPU từ xa, ảnh được giải mã, bỏ siêu dữ liệu và gửi dưới dạng PNG tới máy xử lý. Cắt bỏ thông tin cá nhân trước khi dán. Máy chủ sử dụng cùng một hàng xử lý cho ảnh và văn bản, nên chỉ gửi một câu mỗi lần.

## Đóng gói

Image phát hành trên Docker Hub là `trantung2006/ai4industry-rag:v3.0` (đã đóng gói sẵn `mmproj-Qwen3.5-4B-BF16.gguf`, `Pillow`, `tesseract-ocr` và `vie.traineddata` kế thừa trực tiếp từ `v2.0`). Trên máy chủ thi đấu, chỉ cần:

```sh
docker compose pull
docker compose up -d
```

Truy cập http://localhost:9002. Nếu cần tự build lại từ mã nguồn trên máy có mạng:

```sh
docker build -f thi/Dockerfile.ocr -t trantung2006/ai4industry-rag:v3.0 .
```

Khi chạy hoàn toàn offline sau khi đã pull/load image, dùng `docker compose up -d` (`pull_policy: missing` không yêu cầu kết nối mạng).

## Chế độ dự phòng

Khi thiếu mmproj, OCR dùng Tesseract trên CPU, chỉ nạp [vie.traineddata của tessdata_fast](https://github.com/tesseract-ocr/tessdata_fast/blob/main/vie.traineddata) (Apache-2.0). Dockerfile kiểm tra SHA-256. Trọng số LSTM dạng số nguyên dùng ít nhất một byte mỗi hệ số lưu trực tiếp. Lấy toàn bộ 531.275 byte của tệp làm cận trên cho số hệ số đó, kể cả phần từ điển. Cộng 4.773.506.048 tham số Qwen và embedding theo kiểm toán của dự án, cận trên là 4.774.037.323, dưới 7 tỷ. Không nạp đồng thời ba bộ OCR. Không thay đổi chỉ mục, truy xuất, bộ tính hay mô hình trả lời.

## Thử nghiệm Tesseract trên ảnh chữ một cột

Dùng 15 câu validation của question-bank-v1-1 và 10 câu mẫu BTC. Dựng ảnh nền sáng một cột từ văn bản với font Liberation Sans cỡ 16, 20 và 24 px luân phiên. Mỗi ảnh đi qua từng bộ trọng số tiếng Việt. Tesseract chạy CPU, RAG dùng A100 80 GB. Các bản OCR trùng văn bản trong cùng câu dùng chung kết quả RAG. Thời gian dưới đây chỉ gồm giải mã ảnh, tiền xử lý, OCR và làm sạch chữ. Đáp án được so theo tập chữ cái, không tính thứ tự.

| Trọng số | Đúng dạng đề | Đúng đáp án | Trung vị OCR |
|---|---:|---:|---:|
| tessdata_fast | 25/25 | 24/25 | 349 ms |
| tessdata | 24/25 | 23/25 | 647 ms |
| tessdata_best | 25/25 | 23/25 | 738 ms |

Bản fast đạt 14/15 validation và 10/10 mẫu BTC. Câu CDX26R11-Q-000062 về phân xử CAN bị sai cả khi nhập trực tiếp văn bản gốc. Sau phép đo đã bổ sung sửa chữ O đứng riêng sau “Giá trị” khi ba phương án cùng mẫu còn lại đều là số. Đã kiểm tra riêng trường hợp này trong Chrome. Kết quả trên ảnh dựng không đại diện cho ảnh chụp thực tế hoặc bộ đề kín.

[Xem dữ liệu từng lần thử](../../eval/ket_qua/ocr_vie_25.jsonl). Để đo lại, chuẩn bị ba thư mục chứa vie.traineddata tương ứng, Tesseract, fontconfig, Liberation Sans, Pillow, rapidfuzz và requests. Chạy backend ở cổng 18765 rồi chạy từ gốc dự án:

```sh
HIT_SCORE=1 python tools/bench_vie_ocr.py tessdata_fast tessdata tessdata_best > results.jsonl
```

Bỏ HIT_SCORE để chỉ đo OCR và tách đề.

## Dán ảnh slide trong Chrome với Qwen Vision

Đã thử Ctrl+V qua clipboard trong Chrome với 16 slide mô phỏng và 2 ảnh lỗi, dùng máy chủ A100 qua kết nối Colab. Cùng bộ slide được dùng để chỉnh lời nhắc đọc tiêu đề và tách đề nên đây là phép kiểm thử hồi quy. Cả 16 ảnh hợp lệ trả về đáp án, trong đó 15 câu đúng, so với 7 câu đúng của Tesseract. Trung vị từ thao tác dán đến khi hiện đáp án là 3,4 giây ở lượt đầu và 4,1 giây ở lần kiểm tra lại. Cả hai lượt đều đúng 15/16 câu. Cả hai ảnh lỗi đều bị từ chối. Câu 12 thiếu đáp án C dù đã nhập đủ lựa chọn. [Kết quả từng ảnh](../../eval/ket_qua/qwen_vision_slides.csv).

## Kiểm tra trước khi triển khai

Chạy từ thư mục gốc với Python 3.11 trở lên, Pillow có hỗ trợ WebP và Playwright. Kiểm thử trình duyệt dùng Google Chrome nếu có hoặc Chromium do Playwright cài đặt. Bộ này sử dụng máy chủ giả lập trên loopback, không cần tải trọng số.

```sh
python -m unittest discover -s tools
python -m unittest discover -s thi/app
python tools/check_paste_ui.py
docker compose -f compose.yaml config -q
docker compose -f thi/compose.yaml config -q
```

Trước khi thi cần chạy thử với GPU thật, kiểm tra nhãn Qwen Vision, dán cả ảnh lẫn văn bản và đối chiếu đáp án. Khi nhận ảnh thiếu lựa chọn hoặc có hai câu, hệ thống cần báo lỗi thay vì gửi đề đi suy luận.
