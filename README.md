# Hệ thống Trợ lý Tra cứu Tài liệu Kỹ thuật Cục bộ

**Nhóm thực hiện:** `HIT - 3 Claude - 2 Codex`  
**Mô tả ngắn:** Nền tảng hỗ trợ tra cứu và giải đáp câu hỏi trắc nghiệm từ tập tài liệu chuyên ngành chuẩn hóa, vận hành **100% cục bộ không cần mạng**, giữ tổng quy mô mô hình suy luận dưới ngưỡng **7 tỷ tham số** và phản hồi nhanh trong vài giây.

| Chỉ tiêu kỹ thuật (bản khóa ngày 13/12/2026) | Kết quả đo thực tế |
| :--- | :--- |
| **Tổng số tham số nạp khi suy luận** | **4,77 tỷ ≤ 7,00 tỷ** (`4.205.751.296` + `567.754.752`) |
| **Độ chính xác tổng hợp (4 tập · 475 câu · Tesla T4)** | **451 / 475 (94,95%)** — **10/10** bộ mẫu chuẩn, **336/350 (96,0%)** tập mở rộng |
| **Thời gian phản hồi (tập 350 câu)** | Trung vị **0,96 giây** · 95% câu **≤ 4,23 giây** · **93,1%** đúng trong **≤ 5 giây** |
| **Môi trường triển khai** | **Hoàn toàn tách mạng** qua Docker Compose (`internal: true`) |

> **Tài liệu vận hành, kiến trúc & pháp lý:**
> - Hướng dẫn cài đặt và kiểm thử dành cho đơn vị vận hành: [thi/docs/HUONG_DAN_BTC.md](thi/docs/HUONG_DAN_BTC.md)
> - Báo cáo thiết kế kiến trúc & kiểm toán tổng trọng số (PDF): [thi/docs/Kien_Truc_He_Thong_RAG_Doi_HIT.pdf](thi/docs/Kien_Truc_He_Thong_RAG_Doi_HIT.pdf)
> - Khai báo giấy phép mã nguồn mở & tài liệu: [LICENSES.md](LICENSES.md)

---

## 1. Thiết kế kiến trúc tổng thể

Hệ thống tổ chức luồng xử lý theo **ba tầng định tuyến thích ứng**, cân bằng giữa tốc độ phản hồi tức thời và độ tin cậy cao: các bài toán tính toán tường minh được xử lý xác định bằng mã nguồn độc lập; các câu lý thuyết rõ căn cứ được chấm thẳng theo phân phối xác suất đầu ra kết hợp tái sử dụng bộ nhớ đệm ngữ cảnh trên GPU; những tình huống biên độ tin cậy thấp sẽ tự động chuyển sang bước đối chiếu kỹ trước khi trả kết quả.

![Sơ đồ kiến trúc hệ thống — HIT - 3 Claude - 2 Codex](thi/docs/images/kien-truc-rag.png)

### Bốn trụ cột kỹ thuật chính
1. **Kho thẻ dữ liệu cấu trúc (`ocr/structured_cards.jsonl`):** 33 thẻ chuẩn hóa trực tiếp từ bản tài liệu gốc giúp bảo toàn nguyên vẹn cấu trúc bảng nhiều cột và sơ đồ khung kỹ thuật trải nhiều trang, nâng độ chính xác tập thử khó từ **22/30 → 28/30**.
2. **Mô-đun tính toán xác định (`tools/rag_numeric_probe.py`):** Tách các nhóm bài tập có công thức rõ ràng sang xử lý thuần số học trên CPU (đạt **100%** ở nhóm kích hoạt với độ trễ chỉ **30–120 ms**), loại bỏ sai số tính nhẩm của mô hình cỡ nhỏ.
3. **Chấm xác suất nhanh kết hợp bộ nhớ đệm ngữ cảnh (`tools/rag_exam_policy.py`):** Đọc tài liệu nền đúng một lần trên GPU rồi đánh giá nhanh từng lựa chọn, rút ngắn **4,5 lần** thời gian ở dạng nhiều đáp án (`9,73s → 2,15s`) và tự kích hoạt cơ chế dự phòng khi gặp lựa chọn lấp lửng hoặc câu phủ định.
4. **Bộ tiền xử lý đầu vào chịu lỗi (`thi/app/server.py`):** Tự động chuẩn hóa câu hỏi bị thiếu dấu, gõ nhầm kiểu Telex, dính liền đơn vị đo hoặc các phương án nằm chung dòng — đạt **20/20** tỷ lệ tách đề và truy xuất đúng thẻ trên tập kiểm thử nhiễu nặng.

---

## 2. Kiểm toán tổng quy mô tham số (≤ 7 tỷ)

Số liệu dưới đây được đọc trực tiếp từ phần đầu nhị phân (header) của các tệp trọng số lưu cục bộ trong `thi/assets/` (mức lượng tử hóa `Q8_0` chỉ giảm độ rộng lưu trữ từ 16-bit xuống 8-bit, không làm thay đổi số tham số thực tế):

| Vai trò trong hệ thống | Mô hình nguồn mở | Định dạng tệp | Số tham số thực tế | Giấy phép |
| :--- | :--- | :--- | ---: | :--- |
| Mô hình ngôn ngữ suy luận | `Qwen/Qwen3.5-4B` (426 tensor) | GGUF `Q8_0` | **4.205.751.296** (`4,21B`) | Apache-2.0 |
| Mô hình biểu diễn ngữ nghĩa | `AITeamVN/Vietnamese_Embedding` | Safetensors FP16 | **567.754.752** (`0,57B`) | Apache-2.0 |
| Mô hình xếp hạng lại | *Không sử dụng* | — | **0** | — |
| Chỉ mục từ khóa & mô-đun tính | Thuật toán thuần CPU | Python | **0** | Nội bộ |
| **Tổng tham số suy luận** | **Toàn bộ trọng số nạp trên GPU** | **Cục bộ** | **4.773.506.048 (`4,77B`)** | **Đạt (≤ 7,00B)** |

---

## 3. Tổng hợp kết quả kiểm thử (475 câu · NVIDIA Tesla T4)

| Tập dữ liệu đánh giá | Số câu | Phiên bản đầu | Phiên bản khóa | Trung vị (`p50`) | `p95` | Đúng ≤ 5s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bộ mẫu tham chiếu | 10 | 10/10 (31,2s tổng) | **10/10 (100,0%)** | **0,85s** | 10,09s | **9/10** |
| Tập kiểm thử mở rộng (`@a31026d3`) | 350 | 330/350 (94,3%) | **336/350 (96,0%)** | **0,96s** | **4,23s** | **326/350** |
| Tập câu khó (không trùng lặp) | 30 | 22/30 (73,3%) | **28/30 (93,3%)** | **2,05s** | **10,38s** | **24/30** |
| Tập đánh giá nội bộ (70 + 15) | 85 | 76/85 (89,4%) | **77/85 (90,6%)** | **0,94s** | **10,25s** | **72/85** |
| **Tổng cộng (4 tập)** | **475** | — | **451/475 (94,95%)** | — | — | **431/475 (90,7%)** |

Báo cáo phân rã chi tiết theo từng dạng câu hỏi (Một đáp án **96,5%**, Nhiều đáp án **89,7%**, Đúng/Sai **100%**, Tính toán **94,3%**, Mức khó nhất **93,8%**) lưu tại [eval/ket_qua/RAG_JEV_HYBRID_FINAL_BENCHMARK.md](eval/ket_qua/RAG_JEV_HYBRID_FINAL_BENCHMARK.md).

---

## 4. Hướng dẫn triển khai bằng Docker

### Phương án 1: Tải nhanh từ kho mã & Docker Hub (trước khi ngắt mạng)

> Image dựng sẵn `trantung2006/ai4industry-rag:final` đã tích hợp đầy đủ môi trường chạy (Python 3.13, CUDA 12.8, `llama.cpp`), mã nguồn ứng dụng và kho dữ liệu đã số hóa. Kho mã này cung cấp tệp cấu hình `thi/compose.yaml`, script tải trọng số `thi/scripts/prepare_assets.py` và bộ tài liệu hướng dẫn; trọng số mô hình (`thi/assets/`, ~6,4 GB) được tải tách biệt để kiểm tra mã băm SHA-256 độc lập.

```bash
# Bước 1: Sao chép kho mã về máy chủ GPU
git clone https://github.com/tung51652-alt/ai4industry-2026-hit.git
cd ai4industry-2026-hit

# Bước 2: Kéo image dựng sẵn và gắn thẻ khớp với cấu hình Compose
docker pull trantung2006/ai4industry-rag:final
docker tag trantung2006/ai4industry-rag:final ai4industry-rag:offline

# Bước 3: Tải bộ trọng số chuẩn SHA-256 vào thi/assets/
python3 thi/scripts/prepare_assets.py

# Bước 4: Ngắt hoàn toàn kết nối mạng và khởi chạy dịch vụ
cd thi
docker compose up -d
```

### Phương án 2: Khởi chạy trực tiếp từ gói lưu trữ ngoại tuyến (không cần mạng)

```bash
cd thi
docker load -i ai4industry-rag-image.tar.gz
docker compose up -d
```

### Truy cập giao diện & dừng dịch vụ
- Mở trực tiếp trên máy chủ GPU: `http://127.0.0.1:8765`
- Hoặc mở từ máy trạm qua chuyển tiếp cổng SSH:
  ```bash
  ssh -N -L 8765:127.0.0.1:8765 <user>@<ip-server>
  ```
- Dừng dịch vụ và giải phóng bộ nhớ GPU: `docker compose down`

### Tự build lại image từ mã nguồn
```bash
python3 thi/scripts/prepare_assets.py
docker build -t ai4industry-rag:offline -f thi/Dockerfile .
docker save ai4industry-rag:offline | gzip -1 > thi/ai4industry-rag-image.tar.gz
```

---

## 5. Cấu trúc thư mục

| Vị trí | Mô tả |
| :--- | :--- |
| [`thi/`](thi/README.md) | Gói triển khai hoàn chỉnh: `compose.yaml`, `Dockerfile`, `app/` (giao diện & API), `scripts/prepare_assets.py` và `docs/`. |
| [`tools/`](tools/) | Thành phần truy xuất kết hợp, chính sách suy luận nhiều tầng, mô-đun tính toán xác định và công cụ đo kiểm. |
| [`ocr/`](ocr/) | Kho dữ liệu văn bản đã số hóa (`book_ghep.jsonl`) và 33 thẻ cấu trúc (`structured_cards.jsonl`). |
| [`eval/`](eval/) | Các tập kiểm thử chất lượng và báo cáo tổng hợp tại [`eval/ket_qua/`](eval/ket_qua/). |
| [`docs/`](docs/) | Tài liệu quy chuẩn, phân tích yêu cầu và ghi chép quá trình xây dựng. |
| [`LICENSES.md`](LICENSES.md) | Danh mục giấy phép nguồn mở của mô hình, runtime và thư viện sử dụng. |

---

## 6. Giấy phép

Toàn bộ mô hình và thư viện đi kèm tuân thủ giấy phép mã nguồn mở (**Apache-2.0**, **MIT**, **BSD-3-Clause**, **PSF-2.0**). Chi tiết phiên bản, commit cố định và lưu ý bản quyền tài liệu xem tại [LICENSES.md](LICENSES.md).
