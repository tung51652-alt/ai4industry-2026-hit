# Hướng dẫn triển khai & sử dụng hệ thống RAG Offline — Đội HIT - 3 Claude - 2 Codex

Tài liệu dành cho Ban Tổ chức (BTC) và Ban Giám khảo (BGK) cuộc thi **AI4Industry Challenge 2026** (HaUI).

---

## 1. Thành phần triển khai

Hệ thống được đóng gói **trọn gói (all-in-one)** trong Docker image `trantung2006/ai4industry-rag:final` (đã tích hợp sẵn môi trường CUDA 12.8, `llama.cpp b12946`, mã nguồn, dữ liệu OCR 256 trang, 33 thẻ cấu trúc và **cả hai tệp trọng số mô hình** trong `/assets`):

| Thành phần | Vai trò & mã kiểm tra SHA-256 |
| :--- | :--- |
| `compose.yaml` (gốc repo & `thi/compose.yaml`) | Khởi động một service `rag` dùng GPU NVIDIA. Cùng một container phục vụ giao diện và API trên cổng **`9002`** (`9002:8765`) và thực hiện suy luận. |
| Image `trantung2006/ai4industry-rag:final` | Đóng gói đầy đủ môi trường + mã nguồn + dữ liệu + trọng số trong `/assets` để chạy ngay bằng đúng 1 lệnh `docker compose up -d`. |
| `/assets/Qwen3.5-4B-Q8_0.gguf` (4,2 GB) | Trọng số LLM `Qwen3.5-4B` lượng tử hóa `Q8_0`.<br>SHA-256: `1b19cef95f45262988c3a82319cc0018022ef4a930ee11182425023587cd2ca5` |
| `/assets/models/Vietnamese_Embedding/` (2,2 GB) | Trọng số `AITeamVN/Vietnamese_Embedding` (nạp FP16).<br>`model.safetensors` SHA-256: `1f2debafdf03659e8273022a3e902b94deec73cd20c2b7262ab7e21630163f6d` |
| `/assets/models/Qwen3.5-4B/` (~11 MB) | Tokenizer & chat template của `Qwen3.5-4B` (chạy offline). |
| `thi/docs/HUONG_DAN_BTC.md` | Tài liệu hướng dẫn triển khai & sử dụng này. |
| `thi/docs/Kien_Truc_He_Thong_RAG_Doi_HIT.pdf` | Báo cáo kiến trúc hệ thống, kiểm toán tổng tham số ≤ 7B và số liệu đo đạc. |
| `thi/docs/LICENSES.md` | Danh mục giấy phép mã nguồn mở đầy đủ của mô hình và thư viện. |

Báo cáo PDF lưu kiến trúc của bản khóa ngày 13/12. Cấu hình triển khai hiện tại dùng một service theo hướng dẫn này.

---

## 2. Khai báo mô hình & tuân thủ giới hạn ≤ 7 tỷ tham số

Toàn bộ mô hình sử dụng khi suy luận đều là **open-weight**, có giấy phép hợp lệ (**Apache-2.0**), vận hành **100% offline**, và có tổng số tham số **nhỏ hơn rất nhiều so với ngưỡng 7 tỷ tham số** (kể cả khi cộng gộp toàn bộ LLM + Embedding):

| Vai trò khi suy luận | Mô hình & Nguồn | Định dạng | Số tham số thực tế (đọc từ header trọng số) | Giấy phép |
| :--- | :--- | :--- | ---: | :--- |
| LLM suy luận & chọn đáp án | `Qwen/Qwen3.5-4B` (`ggml-org/Qwen3.5-4B-GGUF`) | GGUF `Q8_0` | **4.205.751.296** (`4,21B`) | Apache-2.0 |
| Mô hình nhúng (Embedding) | `AITeamVN/Vietnamese_Embedding` (từ `BAAI/bge-m3`) | Safetensors (FP16) | **567.754.752** (`0,57B`) | Apache-2.0 |
| Reranker | *Không sử dụng* | — | **0** | — |
| BM25 & Bộ tính Python | Thuật toán thuần CPU | Python | **0** | Tự phát triển |
| **Tổng tham số suy luận** | **LLM + Embedding** | — | **4.773.506.048 (`4,77B`) ≤ `7,00B`** | **Hợp lệ** |

- **Vận hành offline.** Docker image chứa sẵn trọng số, tokenizer và dữ liệu. Service bật `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` và `HF_HUB_DISABLE_TELEMETRY=1`. Docker dùng mạng bridge mặc định để mở cổng `9002` cho máy trạm. Khi cần cô lập Internet, BTC ngắt đường ra Internet của máy chủ GPU ở cấp mạng phòng thi và giữ kết nối LAN.
- **Dữ liệu tri thức:** Chỉ sử dụng duy nhất *Giáo trình Mạng truyền thông công nghiệp* (Hoàng Minh Sơn, NXB KH&KT, 2006) do BTC cung cấp (`book_ghep.jsonl` + 33 thẻ cấu trúc đối chiếu từ chính PDF gốc). Không chứa bộ câu hỏi hay đáp án mẫu trong chỉ mục.

---

## 3. Yêu cầu hạ tầng máy thi

- Hệ điều hành: **Linux x86_64**.
- GPU: **01 GPU NVIDIA** (VRAM ≥ 12 GB, đã kiểm thử ổn định trên Tesla T4 15 GB), driver tương thích **CUDA 12.8**.
- Phần mềm: **Docker Engine**, **Docker Compose v2**, và **NVIDIA Container Toolkit** (container có thể nhận GPU).

---

## 4. Hướng dẫn cài đặt & khởi chạy (cổng `9002`)

### Cách A: Triển khai nhanh bằng 1 lệnh từ GitHub + Docker Hub (khuyên dùng)

Image `trantung2006/ai4industry-rag:final` đã đóng gói **trọn bộ** môi trường CUDA 12.8, `llama.cpp`, mã nguồn, dữ liệu OCR, 33 thẻ cấu trúc **và cả hai tệp trọng số mô hình** trong `/assets` (không cần cài Python hay tải thêm tệp rời trên máy chủ):

```bash
# Bước 1: Kiểm tra máy nhận GPU NVIDIA
nvidia-smi

# Bước 2: Clone repo và khởi chạy ngay dịch vụ trên cổng 9002
git clone https://github.com/tung51652-alt/ai4industry-2026-hit.git
cd ai4industry-2026-hit
docker compose up -d
```

*(Sau khi máy đã kéo xong image ở lần đầu, BTC có thể ngắt hoàn toàn Internet — mọi lần `docker compose up -d` tiếp theo đều chạy 100% offline. Có thể chạy `docker compose up -d` ở thư mục gốc repo hoặc trong `thi/`.)*

Nếu máy đã chạy cấu hình hai service, dùng `docker compose up -d --remove-orphans` một lần để dọn container `ui` cũ và giải phóng cổng `9002`.

### Cách B: Từ tệp nén image ngoại tuyến (không cần Internet ngay từ đầu)

```bash
docker load -i thi/ai4industry-rag-image.tar.gz
docker tag ai4industry-rag:offline trantung2006/ai4industry-rag:final
docker compose up -d
```

Theo dõi quá trình nạp mô hình, dựng/nạp cache chỉ mục và làm nóng GPU:

```bash
docker compose logs -f rag
```

- Lần khởi động đầu tiên mất khoảng **1–2 phút** để dựng chỉ mục vào volume `/cache/corpus_index.zip` và chạy 1 câu làm nóng GPU. Các lần khởi động sau chỉ nạp lại cache chỉ mục (~0,08 giây).
- Kiểm tra nhanh bằng lệnh hoặc trình duyệt:
  ```bash
  curl -i http://127.0.0.1:9002/api/ready
  ```
  Khi hệ thống trả **HTTP 200** với `"state": "ready"` là đã sẵn sàng thi đấu.

---

## 5. Cách sử dụng giao diện thi & kết nối từ máy trạm

### 5.1 Mở giao diện nhập đề (cổng `9002`)
- **Truy cập trực tiếp trên máy chủ GPU hoặc mạng phòng thi (LAN):** Mở trình duyệt tại `http://<ip-server-btc>:9002` (hoặc `http://127.0.0.1:9002`).
- **Hoặc kết nối từ laptop của đội qua SSH tunnel:**
  ```bash
  ssh -N -L 9002:127.0.0.1:9002 <user>@<ip-server-btc>
  ```
  Sau đó mở trình duyệt trên laptop tại `http://127.0.0.1:9002`.

### 5.2 Thao tác nhập đề
- Đợi góc giao diện hiển thị trạng thái **GPU sẵn sàng**.
- Dán hoặc gõ câu hỏi kèm các phương án vào ô nhập (hỗ trợ cả 3 dạng: **1 đáp án**, **nhiều đáp án**, **đúng/sai**; parser tự nhận diện loại câu, giữ nguyên thứ tự A–D và chịu được lỗi gõ nhanh/thiếu dấu/phương án cùng dòng).
- Phím tắt: **`Ctrl+Enter`** (hoặc `Cmd+Enter`) để gửi đề; **`Alt+N`** để xóa nhanh và nhập câu mới.

### 5.3 Giao tiếp HTTP API (nếu BTC chấm tự động)
- `GET http://<ip-server-btc>:9002/api/ready` — Trả `200` khi GPU đã sẵn sàng, `503` khi đang khởi động.
- `POST http://<ip-server-btc>:9002/api/answer` (`Content-Type: application/json`):
  - Nhập văn bản thô: `{"text": "Câu 1. ...\nA. ...\nB. ...\nC. ...\nD. ..."}`
  - Hoặc JSON có cấu trúc: `{"id": "Q1", "question": "...", "question_type": "single_choice", "options": {"A": "...", "B": "...", "C": "...", "D": "..."}}`
  - Phản hồi JSON gồm `answers` (danh sách chữ cái đã chọn), `answer_texts`, `question_type`, `path`, `pages` (trang PDF căn cứ), `retrieval_ms` và `rag_ms`.

---

## 6. Kiểm tra cô lập mạng & dừng hệ thống

- **Kiểm tra suy luận offline.** Sau khi ngắt đường ra Internet của máy chủ GPU, đợi `/api/ready` trả HTTP 200 rồi gửi một câu hỏi từ giao diện.
- **Dừng phiên và giải phóng GPU:**
  ```bash
  docker compose down
  ```
