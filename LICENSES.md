# Danh mục Giấy phép Sử dụng (Third-Party Licenses)

**Đội thi:** `HIT - 3 Claude - 2 Codex` (Trường CNTT&TT, ĐH Công nghiệp Hà Nội)  
**Cuộc thi:** AI4Industry Challenge 2026  
**Cập nhật:** 13/12/2026

Toàn bộ mô hình suy luận, công cụ runtime và thư viện phần mềm đóng gói trong hệ thống RAG offline đều là **mã nguồn mở / trọng số mở** có giấy phép hợp lệ, không sử dụng API thương mại và không kết nối Internet khi thi đấu.

---

## 1. Mô hình tham gia suy luận lúc thi (Tổng 4,77 tỷ ≤ 7,00 tỷ tham số)

| Thành phần | Mô hình & Nguồn Hugging Face | Commit cố định | Số tham số thực tế | Giấy phép |
| :--- | :--- | :--- | ---: | :--- |
| LLM sinh & chấm đáp án | [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) (GGUF [`ggml-org/Qwen3.5-4B-GGUF`](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF), `Q8_0`) | `851bf6e8...` / `8d43d974...` | 4.205.751.296 (`4,21B`) | **Apache-2.0** |
| Mô hình nhúng (Embedding) | [`AITeamVN/Vietnamese_Embedding`](https://huggingface.co/AITeamVN/Vietnamese_Embedding) (từ [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) — MIT) | `dea33aa1...` | 567.754.752 (`0,57B`) | **Apache-2.0** |
| **Tổng cộng suy luận** | **Nạp cục bộ trên GPU (Offline)** | — | **4.773.506.048 (`4,77B`)** | **Hợp lệ (≤ 7B)** |

> Lưu ý: Trọng số `Qwen3.5-4B-Q8_0.gguf` đi kèm tệp `LICENSE` gốc (`Apache-2.0`) trong `thi/assets/models/Qwen3.5-4B/LICENSE`. Hệ thống không sử dụng Reranker lúc suy luận.

---

## 2. Runtime & Thư viện phần mềm (đóng gói trong `thi/Dockerfile`)

| Công cụ / Thư viện | Phiên bản đóng gói | Vai trò | Giấy phép |
| :--- | :--- | :--- | :--- |
| [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (`llama-server`) | `b12946` (CUDA 12.8 x64) | Máy chủ suy luận GGUF & KV Prefix Cache | **MIT** |
| [Python](https://www.python.org/) (`python:3.13-slim-trixie`) | `3.13` | Ngôn ngữ chạy backend, parser và bộ tính | **PSF-2.0** |
| [PyTorch](https://pytorch.org/) | `2.11.0+cu128` | Thực thi embedding trên GPU CUDA 12.8 | **BSD-3-Clause** |
| [NumPy](https://numpy.org/) | `2.1.3` | Tính toán ma trận vector và chỉ mục | **BSD-3-Clause** |
| [Hugging Face Transformers](https://github.com/huggingface/transformers) | `5.20.2` | Nạp tokenizer & chat template offline | **Apache-2.0** |
| [Sentence-Transformers](https://github.com/UKPLab/sentence-transformers) | `5.7.0` | Nạp mô hình `Vietnamese_Embedding` FP16 | **Apache-2.0** |
| [Requests](https://github.com/psf/requests) | `2.32.5` | Giao tiếp HTTP nội bộ tới `llama-server` | **Apache-2.0** |
| [SentencePiece](https://github.com/google/sentencepiece) | Bản pip đi kèm | Bộ tách từ đa ngôn ngữ cho embedding | **Apache-2.0** |
| [Protobuf](https://github.com/protocolbuffers/protobuf) | Bản pip đi kèm | Tuần tự hóa cấu hình tokenizer | **BSD-3-Clause** |

---

## 3. Mô hình số hóa tài liệu (chỉ dùng ở giai đoạn chuẩn bị OCR, không nạp lúc thi)

| Mô hình (Hugging Face) | Commit | Giấy phép |
| :--- | :--- | :--- |
| [`PaddlePaddle/PaddleOCR-VL-1.6`](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6) | `132c45f5...` | **Apache-2.0** |
| [`PaddlePaddle/PP-DocLayoutV3`](https://huggingface.co/PaddlePaddle/PP-DocLayoutV3) / `V2` / `_plus-L` | `241f8bdf...` | **Apache-2.0** |
| [`PaddlePaddle/PP-OCRv5`](https://huggingface.co/PaddlePaddle/PP-OCRv5_server_det) / `PP-OCRv6` / `latin_PP-OCRv5_mobile_rec` | `ca867c89...` | **Apache-2.0** |
| [`asterxlabs/asternet-vietnamese-ocr`](https://huggingface.co/asterxlabs/asternet-vietnamese-ocr) | `aec29ab0...` | **MIT** |
| [`zai-org/GLM-OCR`](https://huggingface.co/zai-org/GLM-OCR) | `2e85a628...` | **MIT** |

> Các mô hình chưa minh bạch giấy phép hoặc yêu cầu xin quyền riêng (như `VietOCR`, `PP-OCRv6-Vietnamese-Rec`) đã bị loại bỏ khỏi quy trình nghiên cứu của đội.

---

## 4. Quy định bản quyền đối với tài liệu nguồn của BTC

- **Tài liệu:** *Giáo trình Mạng truyền thông công nghiệp* — Hoàng Minh Sơn (NXB Khoa học và Kỹ thuật, 2006, 271 trang PDF do Ban Tổ chức AI4Industry Challenge 2026 cung cấp).
- **Trạng thái bản quyền:** Tài liệu **không thuộc mã nguồn mở**. Đội chỉ sử dụng phục vụ thi đấu theo đúng thể lệ cuộc thi và không phát tán công khai tệp PDF gốc trên kho mã công cộng.
