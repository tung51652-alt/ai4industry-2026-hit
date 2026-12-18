# Gói triển khai thi đấu Offline — AI4Industry Challenge 2026 (Đội HIT - 3 Claude - 2 Codex)

**Qwen Vision · 5,107 tỷ tham số (`v3.0`)** — [Cách đóng gói và dùng Ctrl+V để tự trả lời](docs/OCR_VI.md). Image Docker Hub: `trantung2006/ai4industry-rag:v3.0`. Các số liệu 4,77B bên dưới mô tả bản text-only (`v2.0`).

Hệ thống RAG trả lời trắc nghiệm **Mạng truyền thông công nghiệp** vận hành **100% offline** bằng Docker Compose, sử dụng kiến trúc **JEV-Hybrid + 33 Structured Cards + Bộ tính xác định Python**, với tổng tham số suy luận **4,77B ≤ 7,00B** (`Qwen3.5-4B` `Q8_0` 4,21B + `Vietnamese_Embedding` 0,57B).

![Giao diện thi đấu](docs/images/giao-dien.png)

> **Tài liệu dành cho BTC / BGK:**
> - Hướng dẫn cài đặt & sử dụng chi tiết: [docs/HUONG_DAN_BTC.md](docs/HUONG_DAN_BTC.md)
> - Báo cáo kiến trúc hệ thống & kiểm toán tổng trọng số ≤ 7B: [docs/Kien_Truc_He_Thong_RAG_Doi_HIT.pdf](docs/Kien_Truc_He_Thong_RAG_Doi_HIT.pdf)

---

## Cấu trúc thư mục `thi/`

```text
thi/
├── README.md                          # Tổng quan & hướng dẫn nhanh
├── compose.yaml                       # Một service rag chạy giao diện và suy luận offline
├── Dockerfile                         # Build Docker image offline (Python 3.13 + CUDA 12.8 + llama.cpp)
├── Dockerfile.dockerignore            # Lọc ngữ cảnh build Docker
├── .gitignore                         # Bỏ qua trọng số (>6 GB) & file .tar.gz (>4 GB) khi đẩy GitHub
│
├── app/                               # Mã nguồn dịch vụ Web UI & Backend RAG
│   ├── server.py                      # HTTP server, parser chịu lỗi Telex/gõ nhanh, REST API
│   ├── live_rag.py                    # Backend RAG thường trú trên GPU (KV cache + JEV-Hybrid)
│   ├── bridge.py                      # Bridge kết nối thử nghiệm sang worker Kaggle
│   └── web/                           # Giao diện tĩnh offline (HTML/CSS/JS + logo CLB HIT)
│
├── scripts/                           # Script chuẩn bị tài nguyên offline
│   └── prepare_assets.py              # Tải trọng số cố định commit + xác thực SHA-256 vào thi/assets/
│
├── docs/                              # Tài liệu nộp BTC & hình minh họa
│   ├── HUONG_DAN_BTC.md               # Hướng dẫn triển khai & vận hành cho BTC
│   ├── Kien_Truc_He_Thong_RAG_Doi_HIT.pdf  # Báo cáo kiến trúc & kiểm toán ≤ 7B tham số
│   └── images/giao-dien.png           # Ảnh chụp giao diện
│
├── assets/                            # [Không đẩy lên GitHub] Trọng số offline (~6,4 GB)
└── ai4industry-rag-image.tar.gz       # [Không đẩy lên GitHub] Image Docker xuất sẵn (~4,2 GB)
```

---

## Khởi chạy gói thi đấu trên máy chủ GPU (cổng `9002`)

### Cách 1: Chạy trực tiếp 1 lệnh từ GitHub + Docker Hub (khuyên dùng)

Image `trantung2006/ai4industry-rag:final` đã đóng gói **trọn bộ** môi trường CUDA, `llama.cpp`, mã nguồn, dữ liệu OCR, 33 thẻ cấu trúc **và cả hai tệp trọng số mô hình** trong `/assets`:

```bash
# 1. Clone repo về máy chủ GPU
git clone https://github.com/tung51652-alt/ai4industry-2026-hit.git
cd ai4industry-2026-hit

# 2. Khởi chạy dịch vụ trên cổng 9002 (tự kéo image nếu máy chưa có)
docker compose up -d
```

*(Có thể chạy `docker compose up -d` từ thư mục gốc repo hoặc bên trong thư mục `thi/`. Sau lần tải image đầu tiên, ngắt hoàn toàn Internet hệ thống vẫn chạy 100% offline.)*

### Cách 2: Cài từ tệp image ngoại tuyến (không cần Internet ngay từ đầu)

```bash
cd thi
docker load -i ai4industry-rag-image.tar.gz
docker tag ai4industry-rag:offline trantung2006/ai4industry-rag:final
docker compose up -d
```

Theo dõi trạng thái làm nóng GPU và mở giao diện:

```bash
docker compose logs -f rag
curl -i http://127.0.0.1:9002/api/ready
```

- Mở trực tiếp trên server BTC hoặc qua LAN: `http://<ip-server-btc>:9002` (hoặc `http://127.0.0.1:9002`)
- Hoặc mở từ laptop qua SSH tunnel: `ssh -N -L 9002:127.0.0.1:9002 <user>@<ip-server-btc>` rồi truy cập `http://127.0.0.1:9002`
- Dừng phiên: `docker compose down`

## Thao tác nhanh trên giao diện

| Thao tác | Phím tắt |
| :--- | :--- |
| Gửi câu hỏi | `Ctrl+Enter` (hoặc `Cmd+Enter`) |
| Xóa nhanh để nhập câu mới | `Alt+N` |

- Dán hoặc gõ trực tiếp câu hỏi và các phương án vào một ô duy nhất; backend tự nhận diện 3 dạng câu (`single_choice`, `multiple_choice`, `true_false`), giữ nguyên chữ cái A–D và chịu lỗi gõ nhanh / Telex / thiếu dấu / phương án cùng dòng.
- Chế độ suy luận mặc định cho câu nhiều đáp án là `--multiple-mode logit_hybrid` (có thể chọn `legacy | balanced | focused | logit_hybrid`). Xem số liệu đo đạc đầy đủ trên 475 câu hỏi tại [RAG_JEV_HYBRID_FINAL_BENCHMARK.md](../eval/ket_qua/RAG_JEV_HYBRID_FINAL_BENCHMARK.md).

---

## Tái tạo gói offline từ mã nguồn (trên máy có mạng)

Vì `assets/` (~6,4 GB) và `ai4industry-rag-image.tar.gz` (~4,2 GB) được bỏ qua bởi `.gitignore` để giữ kho GitHub gọn nhẹ, khi clone repo mới chỉ cần chạy 3 lệnh từ thư mục gốc dự án:

```bash
# 1. Tải trọng số chuẩn (đã pin commit & kiểm tra SHA-256) vào thi/assets/
python3 thi/scripts/prepare_assets.py

# 2. Build Docker image offline (Linux x86_64, CUDA 12.8)
docker build -t ai4industry-rag:offline -f thi/Dockerfile .

# 3. Xuất image thành 1 tệp nén để mang đi thi offline
docker save ai4industry-rag:offline | gzip -1 > thi/ai4industry-rag-image.tar.gz
```

## Xem thử giao diện (không cần GPU)

```bash
python3 thi/app/server.py --preview --port 8767
```

Mở `http://127.0.0.1:8767` để kiểm tra luồng nhập đề, phím tắt và bộ phân tích câu hỏi.
