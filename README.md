# AI4Industry Challenge 2026 — Hệ thống RAG Offline

**Đội thi:** `HIT - 3 Claude - 2 Codex` (Trường CNTT&TT, Đại học Công nghiệp Hà Nội)  
**Mục tiêu:** Trợ lý tra cứu & suy luận trắc nghiệm *Mạng truyền thông công nghiệp* vận hành **100% offline** trong giới hạn **≤ 7 tỷ tham số** và **≤ 90 giây/câu**.

| Chỉ số khóa thi (13/12/2026) | Kết quả xác thực |
| :--- | :--- |
| **Tổng tham số suy luận (LLM + Embedding)** | **4,77 tỷ ≤ 7,00 tỷ** (`4.205.751.296` + `567.754.752`) |
| **Độ chính xác tổng (4 bộ · 475 câu · Tesla T4)** | **451 / 475 (94,95%)** — **10/10 mẫu BTC**, **336/350 (96,0%)** bộ đồng đội |
| **Tốc độ phản hồi (bộ 350 câu)** | Trung vị **0,96 giây** · 95% câu **≤ 4,23 giây** · **93,1%** đúng trong **≤ 5 giây** |
| **Chế độ vận hành** | **100% Offline** bằng Docker Compose (`internal: true`, không Internet) |

> **Tài liệu nộp BTC & kiểm toán:**
> - Hướng dẫn cài đặt & vận hành cho BTC: [thi/docs/HUONG_DAN_BTC.md](thi/docs/HUONG_DAN_BTC.md)
> - Báo cáo kiến trúc hệ thống & kiểm toán ≤ 7B (PDF): [thi/docs/Kien_Truc_He_Thong_RAG_Doi_HIT.pdf](thi/docs/Kien_Truc_He_Thong_RAG_Doi_HIT.pdf)
> - Danh mục giấy phép sử dụng: [LICENSES.md](LICENSES.md)

---

## 1. Kiến trúc tổng thể hệ thống (RAG JEV-Hybrid)

Hệ thống được thiết kế theo mô hình **định tuyến 3 tầng** tối ưu đồng thời tốc độ và độ an toàn trong thi đối kháng (trả lời sai chuyển lượt): ưu tiên giải xác định bằng Python cho bài toán có công thức rõ ràng, chấm thẳng xác suất 1-token tận dụng bộ nhớ đệm ngữ cảnh GPU (KV Prefix Cache) cho câu rõ ràng, và tự động kiểm tra chéo / suy luận sâu khi gặp câu lấp lửng.

![Kiến trúc Hệ thống RAG Offline (JEV-Hybrid) — Đội HIT - 3 Claude - 2 Codex](thi/docs/images/kien-truc-rag.png)

### Bốn thành phần kỹ thuật cốt lõi
1. **33 thẻ tri thức cấu trúc (`ocr/structured_cards.jsonl`):** Chuẩn hóa thủ công từng ô từ bản scan PDF gốc cho các bảng nhiều cột và sơ đồ khung truyền trải hai trang (Modbus, MBP, PROFIBUS, CAN, DeviceNet, INTERBUS, AS-i, Foundation Fieldbus, Ethernet, RS-232/422/485, cáp AWG/quang, PLC IEC 61131), nâng điểm `stress-test-v2` từ **22/30 → 28/30**.
2. **Bộ tính xác định Python (`tools/rag_numeric_probe.py`):** Giải chính xác **100%** trong **30–120 ms** các họ bài tính tường minh (khung Modbus ASCII/RTU & LRC-8, PROFIBUS tốc độ & SD2/UART 11-bit, CAN nhồi bit & độ dài khung, cáp MBP, INTERBUS lớp 1, số kênh AS-i, tỷ số truyền $T_S/T_B$).
3. **Chấm xác suất 1-token + KV Prefix Cache (`tools/rag_exam_policy.py`):** Giảm thời gian câu nhiều đáp án **4,5 lần** (`9,73s → 2,15s`) nhờ giữ ngữ cảnh trên GPU đọc đúng 1 lần, đi kèm cổng an toàn tự chuyển sang suy luận kỹ ở các câu lấp lửng (như `BTC-02`) hoặc phủ định / tham chiếu A/B.
4. **Gia cố độ bền nhập đề thực chiến (`thi/app/server.py`):** Chuẩn hóa bỏ dấu, bóc tiền tố đề, chấp nhận lỗi gõ Telex (`chojn taats car`), đơn vị dính số (`180m`, `12mA`, `0,8mm2`) và phương án trên cùng một dòng — đạt **20/20** parser & truy xuất thẻ trên bộ thử gõ lỗi nặng.

---

## 2. Kiểm toán tổng tham số suy luận (≤ 7 tỷ tham số)

Đọc trực tiếp từ phần header nhị phân của tệp trọng số đóng gói trong `thi/assets/` (lượng tử hóa `Q8_0` chỉ giảm độ rộng lưu trữ 16-bit → 8-bit, không làm thay đổi số tham số gốc):

| Vai trò lúc suy luận | Mô hình công khai | Định dạng | Số tham số thực tế | Giấy phép |
| :--- | :--- | :--- | ---: | :--- |
| LLM suy luận & chấm đáp án | `Qwen/Qwen3.5-4B` (426 tensor) | GGUF `Q8_0` | **4.205.751.296** (`4,21B`) | Apache-2.0 |
| Mô hình tìm kiếm ngữ nghĩa | `AITeamVN/Vietnamese_Embedding` | Safetensors FP16 | **567.754.752** (`0,57B`) | Apache-2.0 |
| Reranker | *Không sử dụng* | — | **0** | — |
| BM25 & Bộ tính Python | Thuật toán thuần CPU | Python | **0** | Tự phát triển |
| **Tổng tham số suy luận** | **Toàn bộ mô hình trên GPU** | **Offline** | **4.773.506.048 (`4,77B`)** | **Đạt (≤ 7,00B)** |

---

## 3. Kết quả thực nghiệm trên 475 câu hỏi (NVIDIA Tesla T4)

| Bộ đề kiểm thử | Số câu | Bản ban đầu | Bản hoàn thiện | Trung vị (`p50`) | `p95` | Đúng ≤ 5s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mẫu chính thức BTC | 10 | 10/10 (31,2s tổng) | **10/10 (100,0%)** | **0,85s** | 10,09s | **9/10** |
| Bộ đồng đội (`@a31026d3`) | 350 | 330/350 (94,3%) | **336/350 (96,0%)** | **0,96s** | **4,23s** | **326/350** |
| Stress-test-v2 (khó, 0 trùng lặp) | 30 | 22/30 (73,3%) | **28/30 (93,3%)** | **2,05s** | **10,38s** | **24/30** |
| Pilot nội bộ (70 build + 15 val) | 85 | 76/85 (89,4%) | **77/85 (90,6%)** | **0,94s** | **10,25s** | **72/85** |
| **Tổng cộng (4 bộ đề)** | **475** | — | **451/475 (94,95%)** | — | — | **431/475 (90,7%)** |

Chi tiết phân rã từng dạng câu (Một đáp án **96,5%**, Nhiều đáp án **89,7%**, Đúng/Sai **100%**, Tính toán **94,3%**, Level 4 **93,8%**) xem tại [eval/ket_qua/RAG_JEV_HYBRID_FINAL_BENCHMARK.md](eval/ket_qua/RAG_JEV_HYBRID_FINAL_BENCHMARK.md).

---

## 4. Triển khai thi đấu Offline bằng Docker

### Cách 1: Cài nhanh từ GitHub + Docker Hub (trước giờ ngắt mạng)

> Docker image `trantung2006/ai4industry-rag:final` đã đóng gói sẵn môi trường (Python 3.13, CUDA 12.8, `llama.cpp`), mã nguồn ứng dụng, dữ liệu OCR và 33 thẻ cấu trúc. Repo GitHub cung cấp `thi/compose.yaml`, script `thi/scripts/prepare_assets.py` và tài liệu BTC; trọng số mô hình (`thi/assets/`, ~6,4 GB) được tải tách biệt để kiểm tra SHA-256 độc lập.

```bash
# Bước 1: Clone kho mã nguồn về máy chủ GPU
git clone https://github.com/tung51652-alt/ai4industry-2026-hit.git
cd ai4industry-2026-hit

# Bước 2: Kéo Docker image dựng sẵn từ Docker Hub và gắn thẻ khớp compose.yaml
docker pull trantung2006/ai4industry-rag:final
docker tag trantung2006/ai4industry-rag:final ai4industry-rag:offline

# Bước 3: Tải trọng số mô hình chuẩn SHA-256 vào thi/assets/
python3 thi/scripts/prepare_assets.py

# Bước 4: Ngắt hoàn toàn Internet và khởi chạy hệ thống
cd thi
docker compose up -d
```

### Cách 2: Cài trực tiếp từ gói USB (không cần Internet ngay từ đầu)

```bash
cd thi
docker load -i ai4industry-rag-image.tar.gz
docker compose up -d
```

### Mở giao diện & dừng hệ thống
- Mở giao diện trực tiếp trên máy chủ GPU: `http://127.0.0.1:8765`
- Hoặc kết nối từ laptop của đội qua SSH tunnel (dùng trực tiếp GPU máy BTC):
  ```bash
  ssh -N -L 8765:127.0.0.1:8765 <user>@<ip-server-btc>
  ```
- Dừng phiên và giải phóng GPU: `docker compose down`

### Tái tạo Docker image từ đầu (nếu muốn tự build lại)
```bash
python3 thi/scripts/prepare_assets.py
docker build -t ai4industry-rag:offline -f thi/Dockerfile .
docker save ai4industry-rag:offline | gzip -1 > thi/ai4industry-rag-image.tar.gz
```

---

## 5. Cấu trúc kho mã nguồn

| Thư mục / Tệp | Vai trò |
| :--- | :--- |
| [`thi/`](thi/README.md) | Gói triển khai thi đấu offline: `compose.yaml`, `Dockerfile`, `app/` (Web UI + API), `scripts/prepare_assets.py` và `docs/` (tài liệu BTC + báo cáo kiến trúc PDF). |
| [`tools/`](tools/) | Lõi truy xuất Hybrid (`rag_cache_index.py`, `rag_cache_eval.py`), chính sách suy luận JEV-Hybrid (`rag_exam_policy.py`), bộ tính Python (`rag_numeric_probe.py`, `calc_rag_rules.py`) và các script đo kiểm. |
| [`ocr/`](ocr/) | Dữ liệu số hóa giáo trình (`book_ghep.jsonl` — 256 trang) và 33 thẻ tri thức cấu trúc đối chiếu PDF gốc (`structured_cards.jsonl`). |
| [`eval/`](eval/) | Bộ câu hỏi kiểm thử (`question-bank-v1-1/`, `stress-test-v2/`, `typo-stress-v1/`, `btc-sample-10/`) và toàn bộ báo cáo kết quả tại [`eval/ket_qua/`](eval/ket_qua/). |
| [`docs/`](docs/) | Hồ sơ thể lệ BTC, phân tích cấu trúc đề thi và quy chuẩn sinh câu hỏi. |
| [`LICENSES.md`](LICENSES.md) | Khai báo đầy đủ giấy phép mã nguồn mở của tất cả mô hình, runtime và thư viện đã sử dụng. |

---

## 6. Giấy phép & Bản quyền

Toàn bộ mô hình suy luận (`Qwen3.5-4B`, `Vietnamese_Embedding`) và các thư viện đóng gói đều tuân thủ giấy phép mã nguồn mở (**Apache-2.0**, **MIT**, **BSD-3-Clause**, **PSF-2.0**). Chi tiết commit, phiên bản và quy định sử dụng tài liệu BTC được liệt kê đầy đủ tại [LICENSES.md](LICENSES.md).
