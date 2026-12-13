# Hướng dẫn triển khai & sử dụng hệ thống RAG Offline — Đội HIT - 3 Claude - 2 Codex

Tài liệu dành cho Ban Tổ chức (BTC) và Ban Giám khảo (BGK) cuộc thi **AI4Industry Challenge 2026** (HaUI).

---

## 1. Thành phần gói nộp (thư mục `thi/`)

Gói triển khai offline nằm trọn trong thư mục `thi/` (tổng dung lượng **~10,6 GB**):

| Tệp / Thư mục | Dung lượng | Vai trò & mã kiểm tra SHA-256 |
| :--- | ---: | :--- |
| `ai4industry-rag-image.tar.gz` | 4,2 GB | Docker image `ai4industry-rag:offline` đóng gói sẵn Python 3.13, PyTorch CUDA 12.8, `llama.cpp b12946`, toàn bộ mã nguồn, OCR 256 trang và 33 thẻ cấu trúc.<br>SHA-256: `3bc47f31bf1c9996294cb83cabe36cb75bf5b1ac5bcdaa3b5f7caa9780712c3e` |
| `compose.yaml` | 1,2 KB | Cấu hình Docker Compose tách 2 container: `ui` (loopback `127.0.0.1:8765`) và `rag` (GPU, mạng nội bộ `internal: true` không kết nối Internet). |
| `assets/Qwen3.5-4B-Q8_0.gguf` | 4,2 GB | Trọng số LLM sinh đáp án `Qwen3.5-4B` lượng tử hóa `Q8_0`.<br>SHA-256: `1b19cef95f45262988c3a82319cc0018022ef4a930ee11182425023587cd2ca5` |
| `assets/models/Vietnamese_Embedding/` | 2,2 GB | Trọng số mô hình nhúng `AITeamVN/Vietnamese_Embedding` (nạp FP16).<br>`model.safetensors` SHA-256: `1f2debafdf03659e8273022a3e902b94deec73cd20c2b7262ab7e21630163f6d` |
| `assets/models/Qwen3.5-4B/` | ~11 MB | Tokenizer & chat template của `Qwen3.5-4B` (chạy offline). |
| `docs/HUONG_DAN_BTC.md` | — | Tài liệu hướng dẫn triển khai & sử dụng này. |
| `docs/Kien_Truc_He_Thong_RAG_Doi_HIT.pdf` | — | Báo cáo kiến trúc hệ thống, kiểm toán tổng tham số ≤ 7B và số liệu đo đạc. |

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

- **Vận hành offline:** Biến môi trường `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`; container `rag` gắn duy nhất vào mạng Docker nội bộ `offline` (`internal: true`), không có tuyến định tuyến ra Internet.
- **Dữ liệu tri thức:** Chỉ sử dụng duy nhất *Giáo trình Mạng truyền thông công nghiệp* (Hoàng Minh Sơn, NXB KH&KT, 2006) do BTC cung cấp (`book_ghep.jsonl` + 33 thẻ cấu trúc đối chiếu từ chính PDF gốc). Không chứa bộ câu hỏi hay đáp án mẫu trong chỉ mục.

---

## 3. Yêu cầu hạ tầng máy thi

- Hệ điều hành: **Linux x86_64**.
- GPU: **01 GPU NVIDIA** (VRAM ≥ 12 GB, đã kiểm thử ổn định trên Tesla T4 15 GB), driver tương thích **CUDA 12.8**.
- Phần mềm: **Docker Engine**, **Docker Compose v2**, và **NVIDIA Container Toolkit** (container có thể nhận GPU).

---

## 4. Hướng dẫn cài đặt & khởi chạy offline

### Cách A: Từ gói USB offline (không cần Internet ngay từ đầu)

Chép thư mục `thi/` lên máy chủ GPU của BTC (đã ngắt Internet), sau đó thực hiện:

```bash
# Bước 1: Kiểm tra máy nhận GPU NVIDIA
nvidia-smi

# Bước 2: Nạp Docker image từ tệp nén (chỉ cần chạy 1 lần)
cd thi
docker load -i ai4industry-rag-image.tar.gz

# Bước 3: Khởi động hệ thống
docker compose up -d
```

### Cách B: Từ GitHub + Docker Hub (nếu cài đặt trước khi ngắt mạng)

Image `trantung2006/ai4industry-rag:final` đã đóng gói sẵn môi trường CUDA, `llama.cpp`, mã nguồn, dữ liệu OCR và 33 thẻ cấu trúc. Trên máy chủ GPU (trước khi ngắt mạng):

```bash
# Bước 1: Clone repo để lấy thi/compose.yaml, script tải trọng số và tài liệu
git clone https://github.com/tung51652-alt/ai4industry-2026-hit.git
cd ai4industry-2026-hit

# Bước 2: Kéo image dựng sẵn từ Docker Hub và gắn thẻ khớp compose.yaml
docker pull trantung2006/ai4industry-rag:final
docker tag trantung2006/ai4industry-rag:final ai4industry-rag:offline

# Bước 3: Tải trọng số mô hình chuẩn SHA-256 vào thi/assets/
python3 thi/scripts/prepare_assets.py

# Bước 4: Ngắt hoàn toàn Internet rồi khởi động
cd thi
docker compose up -d
```

Theo dõi quá trình nạp mô hình, dựng/nạp cache chỉ mục và làm nóng GPU:

```bash
docker compose logs -f rag
```

- Lần khởi động đầu tiên mất khoảng **1–2 phút** để dựng chỉ mục vào volume `/cache/corpus_index.zip` và chạy 1 câu làm nóng GPU. Các lần khởi động sau chỉ nạp lại cache chỉ mục (~0,08 giây).
- Kiểm tra nhanh bằng lệnh hoặc trình duyệt:
  ```bash
  curl -i http://127.0.0.1:8765/api/ready
  ```
  Khi hệ thống trả **HTTP 200** với `"state": "ready"` là đã sẵn sàng thi đấu.

---

## 5. Cách sử dụng giao diện thi & kết nối từ máy trạm

### 5.1 Mở giao diện nhập đề
- **Ngồi trực tiếp trên máy chủ GPU:** Mở trình duyệt truy cập `http://127.0.0.1:8765`.
- **Dùng laptop của đội kết nối sang server GPU của BTC qua SSH:**
  Trên laptop, chạy 1 lệnh chuyển tiếp cổng (không cần mở firewall trên server BTC):
  ```bash
  ssh -N -L 8765:127.0.0.1:8765 <user>@<ip-server-btc>
  ```
  Sau đó mở trình duyệt trên laptop tại `http://127.0.0.1:8765`.
- **Nếu mở qua mạng LAN phòng thi (không dùng SSH):** Sửa dòng `- "127.0.0.1:8765:8765"` trong `compose.yaml` thành `- "0.0.0.0:8765:8765"` rồi chạy lại `docker compose up -d`.

### 5.2 Thao tác nhập đề
- Đợi góc giao diện hiển thị trạng thái **GPU sẵn sàng**.
- Dán hoặc gõ câu hỏi kèm các phương án vào ô nhập (hỗ trợ cả 3 dạng: **1 đáp án**, **nhiều đáp án**, **đúng/sai**; parser tự nhận diện loại câu, giữ nguyên thứ tự A–D và chịu được lỗi gõ nhanh/thiếu dấu/phương án cùng dòng).
- Phím tắt: **`Ctrl+Enter`** (hoặc `Cmd+Enter`) để gửi đề; **`Alt+N`** để xóa nhanh và nhập câu mới.

### 5.3 Giao tiếp HTTP API (nếu BTC chấm tự động)
- `GET http://127.0.0.1:8765/api/ready` — Trả `200` khi GPU đã sẵn sàng, `503` khi đang khởi động.
- `POST http://127.0.0.1:8765/api/answer` (`Content-Type: application/json`):
  - Nhập văn bản thô: `{"text": "Câu 1. ...\nA. ...\nB. ...\nC. ...\nD. ..."}`
  - Hoặc JSON có cấu trúc: `{"id": "Q1", "question": "...", "question_type": "single_choice", "options": {"A": "...", "B": "...", "C": "...", "D": "..."}}`
  - Phản hồi JSON gồm `answers` (danh sách chữ cái đã chọn), `answer_texts`, `question_type`, `path`, `pages` (trang PDF căn cứ), `retrieval_ms` và `rag_ms`.

---

## 6. Kiểm tra cô lập mạng & dừng hệ thống

- **Kiểm chứng container `rag` không có Internet:**
  ```bash
  docker compose exec rag python -c "import urllib.request; urllib.request.urlopen('https://1.1.1.1', timeout=3)"
  ```
  Lệnh trên phải báo lỗi không thể kết nối mạng.
- **Dừng phiên và giải phóng GPU:**
  ```bash
  docker compose down
  ```
