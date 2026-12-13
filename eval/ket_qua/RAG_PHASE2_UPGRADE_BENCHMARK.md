# Báo cáo nâng cấp kiến trúc RAG — Structured Cards, Bộ tính khung & Selective Verification

Ngày 05/12/2026. Báo cáo tổng hợp vòng nâng cấp kiến trúc phối hợp giữa **Antigravity** (nguồn cấu trúc đối chiếu PDF gốc, bộ stress-test v2) và **Codex** (chỉ mục thẻ, bộ tính khung xác định, selective verification, runner A/B và tích hợp backend thi). Tất cả phép đo GPU chạy trên **2 × Tesla T4** với cùng OCR [book_ghep.jsonl](../../ocr/book_ghep.jsonl), `Vietnamese_Embedding` FP16 + BM25 RRF top 4 và `Qwen3.5-4B-Q8_0` qua `llama.cpp b12946`.

---

## 1. Dữ liệu và thành phần nâng cấp

1. **26 Structured Cards đối chiếu trực tiếp PDF gốc** ([structured_cards.jsonl](../../ocr/structured_cards.jsonl)):
   - **Cụm 1 (20 thẻ):** Khung truyền và bảng trọng yếu ở Chương 2 & 4 — Modbus ASCII/RTU/LRC/CRC/ngoại lệ (Hình 4.17–4.18, tr. 201–205), MBP IEC 1158-2 (Bảng 2.5–2.7, tr. 114–115), PROFIBUS RS-485 & FDL & UART (Bảng 4.1–4.2, Hình 4.4, tr. 152–158), CAN khung dữ liệu & khung lỗi (Hình 4.11, tr. 180–181), DeviceNet ID (Bảng 4.5, tr. 193), INTERBUS lớp 1 & lớp 2 (Hình 4.24–4.25, tr. 214–215), AS-i dung lượng & bức điện 9 lệnh (Hình 4.29–4.30, tr. 221–223), Foundation Fieldbus cáp điện (Bảng 4.9, tr. 229), Ethernet & Fast Ethernet (Bảng 4.10–4.11, Hình 4.43, tr. 240–248).
   - **Cụm 2 (6 thẻ):** Bảng nhiều cột/ô gộp dễ lỗi OCR — RS-232/422/485 (Bảng 2.2–2.4, tr. 102–106), Cáp STP AWG (Bảng 3.1, tr. 120), Sợi thủy tinh (Bảng 3.2, tr. 125), Bảng mã hàm Modbus Modicon (Bảng 4.8, tr. 204).
   - Mỗi thẻ có SHA-256 trong chữ ký chỉ mục cache, giữ nguyên **top 4 đoạn** và trần ngữ cảnh tương đương baseline.

2. **3 bộ tính khung truyền xác định trong Python** ([rag_numeric_probe.py](../../tools/rag_numeric_probe.py), [test_rag_numeric_probe.py](../../tools/test_rag_numeric_probe.py)):
   - **Modbus ASCII / RTU frame size** (`9 + 2k` ký tự ASCII, `4 + k` byte RTU; hỗ trợ đơn chế độ và cặp hai chế độ).
   - **PROFIBUS SD2 + UART 11-bit** (`(9 + DU) × 11` bit khi bỏ qua thời gian rỗi 33 bit trước khung).
   - **CAN standard / extended frame bits** (`44 + 8k` bit chuẩn, `64 + 8k` bit mở rộng; chỉ kích hoạt khi đề loại rõ bit nhồi và khoảng cách giữa hai khung).
   - Tất cả đều yêu cầu đủ căn cứ trong đoạn truy xuất, đúng đơn vị và khớp duy nhất 1 phương án; vượt qua 8/8 unit test mới và 6/6 test hồi quy CPU.

3. **Selective Verification cho `single_choice`** ([rag_exam_policy.py](../../tools/rag_exam_policy.py)):
   - Chỉ kích hoạt ở nhánh `direct` khi chênh lệch xác suất top-2 `margin < 0.5`.
   - Giữ nguyên prefix context đã render để tái sử dụng **KV/prefix cache** của `llama.cpp`; chỉ đổi sang lựa chọn thứ hai khi trích đoạn dẫn chứng khớp đoạn `E<n>` chỉ định.

4. **Bộ đánh giá khó độc lập `stress-test-v2`** ([manifest.json](../stress-test-v2/manifest.json)):
   - 30 câu đối chiếu trực tiếp PDF gốc (`12 single_choice`, `12 multiple_choice` cân bằng 2 vs 3 đáp án với cặp phủ định và tham chiếu A/B, `6 true_false`).
   - Đã kiểm tra **0 trùng lặp** (Jaccard < 0,55) với toàn bộ 111 câu của `question-bank-v1-1` (`build`, `validation`, `holdout_candidate`). Tập holdout tiếp tục được giữ nguyên riêng.

---

## 2. Kết quả A/B tách từng thành phần (Giai đoạn 1)

### 2.1 Trên `stress-test-v2` (30 câu khó)

| Cấu hình | Đúng | Cứu / Đổi sai | `p50` | `p95` | `mean` | Đúng ≤ 5s | Đúng ≤ 10s | Ghi chú |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Baseline | `22/30` | — | `6,00s` | `16,00s` | `6,88s` | `12` | `16` | single `7/12`, calc `4/8`, multi `9/12` (omit 3, extra 1), TF `6/6` |
| `exp_a_cards` (+20 thẻ Cụm 1) | **`28/30`** | **`+6 / 0`** | **`4,79s`** | **`11,60s`** | **`5,91s`** | **`16`** | **`24`** | single `11/12`, calc `7/8`, multi `11/12` (omit 1, extra 0), TF `6/6` |
| `exp_b_verify` (`margin < 0.5`) | `22/30` | `0 / 0` | `6,45s` | `16,52s` | `6,88s` | `11` | `17` | 11/12 câu single vào nhánh `reason` nên `direct` verify kích hoạt 0 lần |
| `exp_c_evidence_mc` (`evidence`) | `22/30` | `0 / 0` | `6,95s` | `17,77s` | `8,43s` | `12` | `13` | 12/12 fallback về `legacy` (`unverified_verdicts: 6–8`) → **tạm dừng** |

### 2.2 Trên `build + validation` (85 câu pilot)

| Cấu hình | Đúng | Cứu / Đổi sai | `p50` | `p95` | `mean` | Đúng ≤ 5s | Ghi chú |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | :--- |
| Baseline | `76/85` | — | `0,89s` | `11,84s` | `3,86s` | `56` | — |
| `bv_cards` (+20 thẻ Cụm 1) | **`77/85`** | **`+1 / 0`** | `0,92s` | **`11,30s`** | **`3,52s`** | **`59`** | Cứu `CDX26R11-Q-000072`, giảm `mean` 9% |
| `bv_verify` (`margin < 0.5`) | **`77/85`** | **`+1 / 0`** | `0,94s` | `10,68s` | `3,86s` | **`57`** | Kích hoạt 6/85 (`kept=5, switched=1`), KV cache tái sử dụng `p50 = 647` token, `p95` giữ nguyên `0,00s` |

---

## 3. Kết quả Giai đoạn 2 (26 thẻ + 3 bộ tính khung + Selective Verification `0.5`)

| Tập đánh giá | Baseline | Cấu hình nâng cấp | Cứu / Đổi sai | `p50` | `p95` | `mean` | Đúng ≤ 1s | Đúng ≤ 5s |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `stress-test-v2` (chỉ 26 thẻ) | `22/30` | **`28/30`** | **`+6 / 0`** | `5,47 → 4,41s` | `15,77 → 10,74s` | `6,72 → 5,70s` | `6 → 7` | `11 → 16` |
| `stress-test-v2` (full) | `22/30` | **`28/30`** | **`+6 / 0`** | `6,55 → 4,59s` (**-30%**) | `18,52 → 11,37s` (**-38,6%**) | `7,15 → 5,45s` (**-23,8%**) | **`6 → 11`** | **`11 → 16`** |
| `build + validation` (full, 85q) | `76/85` | **`78/85`** | **`+2 / 0`** | `0,90 → 0,94s` | `11,48 → 11,22s` | `3,94 → 3,56s` (**-9,6%**) | `46 → 47` | **`56 → 60`** |
| **Tổng hợp 115 câu** | **`98/115` (85,2%)** | **`106/115` (92,2%)** | **`+8 / 0`** | — | — | — | **`52 → 58`** | **`67 → 76`** |

- Trên 27 câu của `build + validation` có ngữ cảnh thay đổi do thẻ/bộ tính: điểm tăng `21/27 → 23/27`, **`p95` giảm từ `18,72s → 10,59s` (-43,5%)**, `mean` giảm `4,78s → 3,42s` (-28,4%).
- Trên `stress-test-v2` full: 4 câu khung truyền đi thẳng vào `calculator_grounded` (< 0,1 giây/câu thay vì 5–18 giây), đẩy số câu trả đúng trong **1 giây** gần gấp đôi (`6 → 11`).

---

## 4. Quyết định chốt cho bản thi offline

- **Tích hợp mặc định:** 26 thẻ [structured_cards.jsonl](../../ocr/structured_cards.jsonl) + bộ tính khung truyền trong [rag_numeric_probe.py](../../tools/rag_numeric_probe.py) + Selective Verification `margin < 0.5` cho `single_choice`.
- **Giữ nguyên mặc định an toàn:** `multiple_mode = legacy` cho câu nhiều đáp án (tạm dừng `evidence_mc` ở vòng này).
- **Bước tiếp theo trước ngày nộp 16/12:** Build lại Docker image từ [Dockerfile](../../thi/Dockerfile), chạy smoke test khởi động offline 100% khi ngắt mạng trên GPU thi, rồi đo điểm khóa phiên bản trên tập holdout sau khi duyệt nhãn.
