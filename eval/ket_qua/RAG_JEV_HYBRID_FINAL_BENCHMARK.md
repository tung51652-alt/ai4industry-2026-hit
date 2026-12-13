# Báo cáo tổng kết bản Final — Kiến trúc RAG JEV-Hybrid & 33 Structured Cards

Ngày 13/12/2026. Báo cáo chốt hiệu năng và độ chính xác của phiên bản thi đấu cuối cùng (đã đóng gói vào image `ai4industry-rag:offline`) trên tổng cộng **475 câu hỏi** chạy trực tiếp trên **Tesla T4** (Colab GPU), dùng cùng kho sách [book_ghep.jsonl](../../ocr/book_ghep.jsonl), **33 thẻ cấu trúc đối chiếu PDF gốc** ([structured_cards.jsonl](../../ocr/structured_cards.jsonl)), `Vietnamese_Embedding` FP16 + BM25 RRF top 4 và `Qwen3.5-4B-Q8_0` qua `llama.cpp b12946`.

---

## 1. Các thành phần chính trong bản Final

1. **Kho tri thức có cấu trúc (33 Structured Cards):** Phủ trọn 3 cụm bảng, hình, khung truyền và công thức trọng yếu của 5 chương (Modbus ASCII/RTU/LRC/CRC/Bảng 4.8, MBP Bảng 2.5–2.7, PROFIBUS RS-485/FDL/UART/FMS Bảng 4.1–4.4 & Hình 4.4, CAN Hình 4.11 & khung lỗi, DeviceNet Bảng 4.5–4.7, INTERBUS Hình 4.24–4.25, AS-i Hình 4.29–4.30, Foundation Fieldbus Bảng 4.9, Ethernet/Fast/Industrial Ethernet Bảng 4.10–4.12 & Hình 4.43, RS-232/422/485 Bảng 2.2–2.4, Cáp AWG & sợi thủy tinh Bảng 3.1–3.2, PLC IEC 61131 & CFB Bảng 5.1–5.2). Giữ đúng trần top-4 & giới hạn token của baseline.
2. **Bộ tính xác định trước LLM** ([rag_numeric_probe.py](../../tools/rag_numeric_probe.py), [calc_rag_rules.py](../../tools/calc_rag_rules.py)): Giải trong **~30–120 ms** khi đủ căn cứ và khớp duy nhất 1 phương án (Modbus ASCII/RTU frame & LRC8, PROFIBUS tốc độ & SD2+UART, CAN nhồi bit & khung chuẩn/mở rộng, MBP chiều dài cáp, INTERBUS, AS-i, tỷ số lan truyền tín hiệu $T_S/T_B$).
3. **Chấm xác suất 1-token kiểu JEV + KV Prefix Cache** ([rag_exam_policy.py](../../tools/rag_exam_policy.py), [rag_pilot_eval.py](../../tools/rag_pilot_eval.py)):
   - `single_choice`: 1-token logit trên `A/B/C/D` (bóc tiền tố `Câu N. (Chọn 1 đáp án)` để không nhảy nhầm vào `reason`), kèm Selective Verification khi `margin < 0,5` tái sử dụng KV cache.
   - `true_false`: 1-token logit `P(A)/P(B)` (`true_false_logit`, nhanh gấp 2,1× so với constrained generation).
   - `multiple_choice` (`logit_hybrid`, mặc định): Prefill ngữ cảnh + đề 1 lần vào KV cache (đặt chữ cái `{L}` ở cuối prompt để 3 lượt B/C/D hit 100% prefix cache), đọc xác suất nhị phân `1/0` cho từng phương án; chỉ chốt nhanh khi `len ∈ {2, 3}` và `min_margin ≥ 0,35`, còn câu phủ định, tham chiếu A/B hoặc độ tự tin thấp tự chuyển về `legacy`.
4. **Gia cố nhập đề nhanh / Telex / mất dấu:** Parser [server.py](../../thi/app/server.py) và router chịu lỗi Telex (`chojn taats car`), thiếu dấu tiếng Việt, thiếu dấu cách (`A.xxx`, `180m`, `12mA`, `0,8mm2`) và phương án cùng dòng (`a) b) c) d)`).

---

## 2. Kết quả tổng hợp trên 475 câu (Tesla T4)

| Bộ đánh giá | Số câu | Baseline cũ | **Bản Final JEV-Hybrid** | `p50` | `p95` | `mean` | Đúng ≤ 5s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Mẫu chính thức BTC** ([raw_cases.jsonl](../btc-sample-10/raw_cases.jsonl)) | 10 | `10/10` (`31,2s` tổng) | **`10/10` (100%)** | **`0,85s`** | `10,09s` | **`1,93s`** | **`9/10`** |
| **Bộ đồng đội** (`nddKhanh/ai4industry-question-bank@a31026d3`) | 350 | `330/350` (94,3%, `p95=10,07s`) | **`336/350` (96,0%)** | **`0,96s`** | **`4,23s` (-58%)** | **`1,75s`** | **`326/350` (93,1%)** |
| **Stress-test-v2** ([manifest.json](../stress-test-v2/manifest.json)) | 30 | `22/30` (73,3%, `p95=18,52s`) | **`28/30` (93,3%)** | **`2,05s` (-69%)** | **`10,38s` (-44%)** | **`3,38s`** | **`24/30` (80,0%)** |
| **Pilot v1.1** (`70 build + 15 validation`) | 85 | `76/85` (89,4%, `p95=11,48s`) | **`77/85` (90,6%)** | **`0,94s`** | **`10,25s`** | **`2,36s` (-40%)** | **`72/85` (84,7%)** |
| **Tổng cộng** | **475** | — | **`451/475` (94,95%)** | — | — | — | **`431/475` (90,7%)** |

### Phân tích chi tiết trên bộ lớn nhất (350 câu đồng đội)
- **Một đáp án:** `276/286` (**96,5%**), `p50 = 0,95s`, `p95 = 3,89s`, `mean = 1,53s`.
- **Nhiều đáp án:** `35/39` (**89,7%**, tăng +3 câu so với `32/39` của `legacy`), `p50` giảm từ **`9,73s → 2,15s` (nhanh gấp 4,5×)**. Riêng 31 câu đi qua nhánh nhanh `multiple_logit_fast` đạt `29/31` (`93,5%`) với `p50 = 2,12s`, `p95 = 2,27s`.
- **Đúng/Sai:** `25/25` (**100%**), `p50 = 0,84s`, `p95 = 1,09s`.
- **Tính toán:** `33/35` (**94,3%**, tăng +4 câu so với `29/35`), `p95` giảm `6,79s → 5,12s`; 6/6 câu vào `calculator_grounded` đúng **100%** ở `p50 = 0,07s`.
- **Level 4 (khó nhất):** `15/16` (**93,8%**), `p95` giảm mạnh từ **`19,81s → 5,00s` (nhanh gấp 4×)**.
