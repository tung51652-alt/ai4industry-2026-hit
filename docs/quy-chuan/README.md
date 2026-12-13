# AI4Industry 2026 — Question Generation Rules

> Phiên bản 1.1 | Quy chuẩn dùng chung cho nhóm phát triển RAG
>
> Mục tiêu: sinh ngân hàng câu hỏi có căn cứ, bao phủ kiến thức giáo trình và kiểm thử RAG từ cơ bản đến nâng cao, không ưu ái một kiến trúc cụ thể.

## 0. Phạm vi và nguyên tắc bắt buộc

Nguồn chính: `Data-AI4I-Hackathon.pdf` — *Mạng truyền thông công nghiệp*, Hoàng Minh Sơn, NXB Khoa học và Kỹ thuật, 2006. File PDF thực tế có 271 trang. Thể lệ: `PhoBien_TheLe_AI4Industry_2026.pdf`, trang 5–7, 12–14. Hệ thống thi offline, LLM suy luận tối đa 7B, thời gian tối đa 90 giây/câu; đề có câu tra cứu, tính toán, một đáp án, nhiều đáp án và đúng/sai.

- **MUST**: yêu cầu bắt buộc; **SHOULD**: ưu tiên nếu phù hợp; **MAY**: kiểm thử mở rộng.
- MUST dùng kiến thức trong bản sách BTC cấp, giữ đúng điều kiện, ký hiệu, phiên bản công nghệ và ngữ cảnh. Không tự thay bằng tiêu chuẩn hiện đại hoặc dữ kiện Internet.
- MUST tạo câu hỏi hợp lệ, không đánh đố bằng cách viết mơ hồ, không suy diễn ngoài nguồn. Bài toán giả định phải nêu đủ tham số và điều kiện.
- MUST có đáp án, giải thích ngắn, bằng chứng gốc và lý do từng phương án sai trong dữ liệu nội bộ. Không đưa các trường này vào đầu vào của RAG lúc chấm.
- MUST tách câu hỏi thi mô phỏng hợp lệ khỏi stress test có lỗi OCR, context bị sửa, prompt injection, câu không có đáp án. Không trộn hai loại để báo cáo một Accuracy duy nhất.
- MUST không lấy câu hỏi thi chưa công bố hoặc dữ liệu bị lộ. Việc chuẩn bị ngân hàng QA trả lời trực tiếp bằng cache và sử dụng LLM lớn để sinh dữ liệu trước thi cần xác nhận với BTC; tài liệu hiện có chưa quy định rõ hai việc này.
- Không sinh toàn bộ tổ hợp một cách máy móc. Chỉ áp dụng luật phù hợp với kiến thức; ghi N/A kèm lý do nếu không áp dụng. Không có bộ luật hữu hạn nào bảo đảm phát hiện mọi failure mode.

## 1. Quy trình làm việc độc lập giữa các thành viên

**Đầu vào chung duy nhất về kiến thức:** bản PDF giáo trình `Data-AI4I-Hackathon.pdf`. README này quy định luật sinh, cấu trúc dữ liệu, tiêu chuẩn kiểm chứng và đánh giá; thể lệ BTC chỉ dùng để xác định phạm vi và định dạng thi.

- Mỗi thành viên tự đọc PDF, tự OCR hoặc trích xuất bảng/hình/công thức, tự kiểm kê KU và sinh câu hỏi từ đầu. Không yêu cầu có sẵn bất kỳ ngân hàng câu hỏi hay dữ liệu OCR/chunk nào.
- Không xem, trao đổi, nhập, sửa, diễn đạt lại hoặc dùng câu hỏi, đáp án, prompt sinh cụ thể, dữ liệu trung gian hay cache của thành viên khác trong giai đoạn sinh độc lập. Có thể dùng chung README, PDF và chuẩn schema; tự chọn công cụ, mô hình, prompt, seed và phương pháp sinh.
- Mỗi bên dùng namespace riêng cho ID (ví dụ `TEAM01-Q-000001`, `TEAM01-F-000001`) để tránh trùng ID khi tổng hợp; mọi bên giữ cùng tên trường, kiểu dữ liệu, giá trị enum và quy tắc chấm. Ghi hash PDF, mã bên sinh, phiên bản schema và cấu hình sinh trong manifest.
- Mỗi bên tự kiểm chứng câu hỏi theo nguồn PDF; không lấy một ngân hàng câu hỏi khác làm ground truth. Không chia sẻ tập blind hoặc gold của bên khác trước khi khóa cấu hình và artifact RAG.
- Sau khi các bên hoàn thành và khóa dữ liệu, người phụ trách benchmark mới tổng hợp để đánh giá chéo, phát hiện trùng ngữ nghĩa, kiểm tra rò rỉ với dữ liệu build/cache và rà soát độ bao phủ. Không sửa tập test dựa trên điểm của hệ thống đang được đánh giá.
- Các câu do một bên dùng để build/cache chỉ thuộc track phát triển của bên đó, không được coi là blind đối với hệ thống đã tiếp cận chúng. Điểm so sánh chính thức dùng tập held-out chung chưa được bên nào sử dụng để phát triển; nếu không có tập như vậy thì phải ghi rõ giới hạn và báo cáo đánh giá chéo riêng.

## 2. Kiểm kê kiến thức trước khi sinh câu hỏi

### 2.1. Knowledge map

| Chương | Nhóm nội dung phải kiểm kê |
|---|---|
| 1. Mở đầu | Khái niệm, vai trò, phân cấp, bus trường/hệ thống/điều khiển, mạng xí nghiệp/công ty. |
| 2. Cơ sở kỹ thuật | Thông tin, dữ liệu, tín hiệu, mã hóa, thời gian thực, chế độ truyền, topology, dịch vụ/giao thức, OSI/TCP-IP/MMS, Master/Slave, TDMA, Token Passing, CSMA/CD/CA, parity, CRC, bit stuffing, NRZ/RZ/Manchester/AFP/FSK, RS-232/422/485, MBP. |
| 3. Các thành phần hệ thống mạng | Giới hạn truyền, dây xoắn, đồng trục, quang, vô tuyến, giao diện mạng, PLC/PC/I-O, phần mềm giao thức/API, repeater/bridge/router/gateway, các linh kiện khác. |
| 4. Các hệ thống bus tiêu biểu | PROFIBUS (FMS/DP/PA), CAN, DeviceNet, Modbus, INTERBUS, AS-i, Foundation Fieldbus, Ethernet. Với mỗi hệ: kiến trúc, vật lý, giao tiếp, khung/bức điện, truy nhập, mã hóa, bảo toàn, dịch vụ, thông số và giới hạn nếu sách có. |
| 5. Tích hợp hệ thống | Thiết kế mạng, phân tích yêu cầu, trình tự, lựa chọn giải pháp, kinh tế, IEC 61131-5, OPC. |

Bảng trên là danh mục định hướng theo mục lục, không thay thế việc kiểm kê thực tế từng trang. Bỏ qua trang bìa, mục lục, danh mục tài liệu tham khảo nếu không có nội dung chuyên môn cần ra đề. Không bỏ qua chú thích hình, bảng, footnote có giá trị kiến thức.

### 2.2. Đơn vị kiến thức (Knowledge Unit — KU)

Tách theo fact/quan hệ/quy tắc/công thức/thông tin hình hoặc bảng; không dùng chunk của một kiến trúc làm đơn vị chuẩn. Mỗi KU có `knowledge_id`, chương/mục, loại kiến thức, `source_anchor` (trang PDF 1-based, trang in, đoạn/vùng hình/bảng), nội dung chuẩn hóa, điều kiện/ngoại lệ, đơn vị, quan hệ với KU khác, mức quan trọng và trạng thái kiểm chứng.

| ID | Luật bao phủ |
|---|---|
| K01 | Mỗi KU đủ điều kiện phải có ít nhất một câu hỏi gốc được xác minh. |
| K02 | Mọi thuật ngữ, định nghĩa, viết tắt quan trọng: hỏi tên ↔ mô tả/chức năng. |
| K03 | Mọi thông số quan trọng: kiểm tra giá trị, đơn vị, phạm vi, điều kiện đi kèm. |
| K04 | Mọi công thức có thể ra đề: lý thuyết, tính thuận, tính ngược, đổi đơn vị, điều kiện biên nếu hợp lệ. |
| K05 | Mọi bảng có nội dung kiến thức: đọc ô, hàng/cột, so sánh, lọc điều kiện, tổng hợp nếu phù hợp. |
| K06 | Mọi hình/sơ đồ có kiến thức: đọc thành phần, nhãn, kết nối, trình tự hoặc quan hệ. |
| K07 | Các công nghệ cùng họ hoặc có chức năng gần nhau: câu phân biệt và so sánh cùng tiêu chí. |
| K08 | Các ngoại lệ, giới hạn, tiền đề, yêu cầu cần/đủ: câu hỏi riêng. |
| K09 | Các quan hệ liên mục/liên chương có căn cứ: câu tổng hợp hoặc multi-hop. |
| K10 | Câu hỏi phải đúng phiên bản mô tả trong sách; đánh dấu kiến thức phụ thuộc phiên bản. |

**Coverage gate:** theo dõi `KU × rule × question_format` với trạng thái `missing / covered / not_applicable / pending_review`. Chỉ tính câu verified; ghi lý do N/A. Một KU quan trọng SHOULD có ít nhất một câu trực tiếp, một câu diễn đạt khác và một câu áp dụng/đối chứng nếu thích hợp. Mục tiêu 100% KU đã kiểm kê, không phải 100% chunk, không phải 100% tích Descartes của mọi luật.

## 3. Chọn độ khó và loại câu hỏi

`level` là mức năng lực dự kiến; độ khó thực nghiệm được báo cáo riêng sau khi chạy benchmark. `reasoning_steps` và `evidence_hops` là hai trường độc lập; số bước tính toán không đồng nghĩa với số mẩu bằng chứng.

| Level | Quy tắc sinh |
|---|---|
| L1 — Basic Retrieval | L1.01 định nghĩa; L1.02 thông số; L1.03 chức năng; L1.04 thành phần; L1.05 tên thuật ngữ; L1.06 công thức; L1.07 đọc bảng; L1.08 đọc hình. |
| L2 — Semantic Understanding | L2.01 đồng nghĩa; L2.02 Việt/Anh; L2.03 mô tả không nhắc tên; L2.04 nguyên nhân/hệ quả; L2.05 hỏi ngược quan hệ; L2.06 tình huống kỹ thuật; L2.07 đầy đủ/viết tắt; L2.08 suy ra trực tiếp từ bằng chứng. |
| L3 — Logical Reasoning | L3.01 so sánh; L3.02 giống/khác; L3.03 tính thuận; L3.04 tính ngược; L3.05 đổi đơn vị; L3.06 lựa chọn theo ràng buộc; L3.07 giải thích nguyên nhân; L3.08 thay đổi tham số; L3.09 cần/đủ; L3.10 trình tự; L3.11 đếm/sắp xếp/cực trị; L3.12 thành phần còn thiếu. |
| L4 — Multi-source / Multi-hop | L4.01 hai mẩu bằng chứng; L4.02 từ ba mẩu; L4.03 liên mục; L4.04 liên chương; L4.05 text+bảng; L4.06 text+hình; L4.07 công thức+bảng; L4.08 thực thể trung gian; L4.09 tổng hợp ràng buộc; L4.10 tính nhiều bước cần nhiều căn cứ. |
| L5 — Adversarial Reasoning | L5.01 phủ định; L5.02 ngoại lệ; L5.03 nhiều phương án gần đúng; L5.04 đổi tham số; L5.05 thực thể dễ nhầm; L5.06 thông tin thừa; L5.07 khác phiên bản; L5.08 phủ định đa bước; L5.09 nhiều điều kiện; L5.10 nhiễu theo lỗi tính; L5.11 tiền đề sai có cách trả lời hợp lệ; L5.12 biên tối đa/tối thiểu/bằng/vượt. |

**Lưu ý:** phủ định đơn giản có thể chỉ là L1/L2 gắn tag L5.01; không tự nâng level chỉ vì có chữ “không”. Level chính dựa vào năng lực cần thiết; `rule_ids` có thể chứa nhiều luật khác level.

### Định dạng bắt buộc

- `single_choice`: đúng chính xác 1 trong 4 phương án A/B/C/D. Câu hỏi phải cho phép xác định một đáp án duy nhất.
- `multiple_choice`: ghi rõ “Chọn tất cả phương án đúng”, có 2–3 đáp án đúng trong 4 phương án ở cấu hình mặc định. Có thể mở rộng sau khi BTC xác nhận. Kiểm tra từng lựa chọn độc lập, không gợi ý số đáp án đúng nếu đề không yêu cầu.
- `true_false`: một phát biểu có thể xác định đúng hoặc sai từ sách; mặc định A=Đúng, B=Sai. Không dùng mệnh đề ghép mơ hồ. Có thể tạo bài gồm nhiều phát biểu như một biến thể riêng nếu BTC dùng dạng đó.
- `calculation` là tag năng lực, không phải định dạng; dùng được cho cả single/multiple/true-false.
- Câu không đủ căn cứ: chỉ đưa vào robustness suite với `answerability=unanswerable`, không ép chọn A/B/C/D trong core.

## 4. Luật kiểm thử truy xuất (Retrieval Stress)

| ID | Cách sinh câu hỏi/biến thể |
|---|---|
| R01 | Dùng đúng ký hiệu, số liệu, tên chuẩn, mã dịch vụ, chữ viết tắt hiếm. |
| R02 | Paraphrase giảm trùng từ khóa với evidence nhưng giữ nghĩa. |
| R03 | Dùng tên đầy đủ hoặc mô tả thay viết tắt; đổi Việt/Anh hợp lệ. |
| R04 | Dùng thực thể gần nhau: RS-232/422/485, PROFIBUS-DP/PA/FMS… |
| R05 | Nhiều thực thể và nhiều ràng buộc trong một câu. |
| R06 | Hỏi chi tiết ở cuối đoạn dài hoặc sau phần mô tả chung. |
| R07 | Căn cứ nằm qua ranh giới đoạn logic; xác minh thêm theo chunking baseline nếu có. |
| R08 | Căn cứ ở các trang liên tiếp hoặc chú thích cách xa hình/bảng. |
| R09 | Căn cứ phân tán ở nhiều vị trí; không giới hạn cố định 2 chunk. |
| R10 | Hỏi thông tin hiếm hoặc nằm trong mục phụ/chú thích. |
| R11 | Tra một ô bảng cùng tiêu đề hàng/cột và đơn vị. |
| R12 | Khai thác hình/sơ đồ không có đủ nội dung trong text. |
| R13 | Tổng hợp nhiều chi tiết thành câu trả lời mức chủ đề. |
| R14 | Hỏi chi tiết nhỏ dễ mất khi tóm tắt/hierarchical retrieval. |
| R15 | Phân biệt điều kiện áp dụng/ngoại lệ với hard negative gần đúng. |
| R16 | Thêm thông tin bối cảnh hợp lý nhưng không làm đổi đáp án. |
| R17 | Phương án sai trùng nhiều từ khóa với tài liệu hơn phương án đúng. |
| R18 | Quan hệ ít đồng xuất hiện; cần kết nối bằng thực thể/thuộc tính trung gian. |
| R19 | Sinh bản không nhắc số hình/bảng/mục từ câu có tham chiếu; chỉ bỏ nếu câu vẫn tự đủ nghĩa. |
| R20 | Tìm bằng chứng qua cách viết khác nhau của số/ký hiệu/Unicode: µs/μs, RS-485/RS485, 9.600/9600 với cách viết không nhập nhằng. |
| R21 | Câu hỏi có nhiều thuộc tính cùng tên nhưng khác giao thức/phiên bản/đơn vị. |
| R22 | Câu yêu cầu liệt kê đầy đủ hoặc kiểm tra mọi phương án, không dừng khi tìm được một fact đúng. |

R06–R09 là các kiểu phân bố evidence, không được giả định cùng một chunk ID có ý nghĩa với mọi hệ thống. Báo cáo theo anchor gốc và mapping của từng kiến trúc.

## 5. Luật dữ liệu đa phương thức (Visual/Table/Formula)

| ID | Dạng |
|---|---|
| V01 | Đọc ô, tiêu đề hàng/cột, đơn vị; phân biệt giá trị thiếu và bằng 0. |
| V02 | So sánh/đếm/lọc nhiều hàng hoặc cột; điều kiện biên trong bảng. |
| V03 | Sơ đồ topology, thiết bị, nhánh, hướng kết nối, vai trò các node. |
| V04 | Cấu trúc frame, trường, thứ tự, độ dài, bit/byte, phần header/trailer. |
| V05 | Dạng sóng, sườn lên/xuống, thời điểm lấy mẫu, quy ước mã hóa. |
| V06 | Đồ thị: trục, đơn vị, thang log/linear, xu hướng, giao điểm; không yêu cầu độ chính xác vượt khả năng đọc hình. |
| V07 | Công thức: phân số, mũ, chỉ số, biến, đơn vị và điều kiện. |
| V08 | Liên kết chú thích hoặc mô tả văn bản với hình/bảng. |
| V09 | Tính toán từ giá trị đọc trong bảng/hình. |
| V10 | Phân biệt hai hình/sơ đồ tương tự; xác định thay đổi cấu hình. |
| V11 | Bảng nhiều trang, ô gộp, tiêu đề lặp hoặc ký hiệu đặc biệt. |
| V12 | Kiến thức chỉ xuất hiện trong hình hoặc trong một vùng nhỏ của trang scan; lưu bounding box nếu có. |

MUST đọc trực tiếp trang scan để xác minh đáp án khi OCR không đủ tin cậy. Không dùng hình minh họa do LLM tự tạo làm bằng chứng gold. Câu thi mô phỏng ưu tiên input văn bản tự đủ nghĩa; nếu cần hình đính kèm ngoài câu hỏi, đánh dấu suite riêng cho đến khi biết BTC hỗ trợ.

## 6. Sinh câu multi-hop thật sự

1. Chọn một KU làm seed, lấy Top-K KU ứng viên liên quan bằng entity/section/semantic retrieval (khởi điểm K=5–10; không đồng nhất K với số hop).
2. Chọn các quan hệ có căn cứ: cùng thực thể khác thuộc tính, so sánh hai chuẩn, phụ thuộc công thức-thông số, chuỗi dịch vụ/thành phần, quan hệ nguyên nhân-hệ quả.
3. Chọn loại: `bridge` (tìm đối tượng trung gian), `comparison`, `intersection` (giao điều kiện), `aggregation`, `multi_step_calculation`, `cross_modal`.
4. Sinh câu hỏi với 2–4 mẩu bằng chứng cần thiết nếu phù hợp. Lưu danh sách premise, chuỗi suy luận ngắn và bằng chứng từng premise.
5. Kiểm tra từng phương án; không để đáp án bị lộ từ tiền đề hoặc độ dài phương án.
6. Ablation: bỏ từng mẩu bằng chứng (và các bản lặp tương đương), xác minh rằng phần còn lại không đủ căn cứ để kết luận theo nguồn. LLM đoán đúng từ kiến thức sẵn có không chứng minh câu chỉ cần một hop; cần phân tích bằng chứng logic. Nếu có nhiều bộ bằng chứng tối thiểu hợp lệ, ghi tất cả hoặc adjudicate khi chấm.
7. Không gắn multi-hop chỉ vì lấy nhiều chunk, cùng trang, nhiều phép tính, hoặc ghép hai câu độc lập mà không có quan hệ cần thiết. Nếu là câu kiểm tra nhiều fact song song, gắn `multi_fact` thay vì gọi là chuỗi bridge reasoning.

## 7. Luật sinh bài tính toán

| ID | Dạng bắt buộc xem xét với mỗi formula template |
|---|---|
| C01 | Tính thuận với giá trị thông thường, số nguyên và số thập phân phù hợp. |
| C02 | Tính ngược một biến, suy ra tham số chưa biết. |
| C03 | Đổi đơn vị bit/byte, s/ms/µs, Hz/kHz/MHz, m/km, dB/tỷ số tuyến tính khi phù hợp. |
| C04 | Điều kiện biên: đúng ngưỡng, ngay dưới/trên, giá trị 0 nếu hợp lệ. |
| C05 | Làm tròn lên/xuống, số chu kỳ, padding, số đoạn/bộ lặp. |
| C06 | Lấy tham số từ bảng/đồ thị thay vì cho sẵn. |
| C07 | Nhiều công thức và nhiều bước có căn cứ. |
| C08 | So sánh/tối ưu lựa chọn theo nhiều giới hạn. |
| C09 | Phân biệt điều kiện: một chiều/khứ hồi, một dây/vòng dây, payload/overhead, tốc độ bit/baud, giá trị max/typical. |
| C10 | Đổi tham số hoặc đơn vị gây thay đổi đáp án, sinh đối chứng cùng family. |

MUST tính đáp án bằng Python/Decimal hoặc công cụ xác minh số học độc lập (không chỉ tin LLM). Lưu công thức, tham số có đơn vị, giả thiết, đáp số chưa làm tròn, quy tắc làm tròn và tolerance nếu cần. Kiểm tra đáp án sai không trùng giá trị với đáp án đúng sau quy đổi/làm tròn. Không tự giả định điều kiện vật lý còn thiếu. Với câu hỏi dữ kiện giả định, chỉ công thức/nguyên lý cần nằm trong nguồn; dữ kiện mới phải được khai báo rõ.

Ví dụ về cách khai thác công thức thời gian lan truyền trong giáo trình: sinh câu tính thuận, tính ngược chiều dài, đổi km/m, thời gian khứ hồi nếu nêu rõ hành trình, và near-match khác số liệu. Không tạo hàng chục câu chỉ thay số rồi đếm là hàng chục KU.

## 8. Luật phương án nhiễu (Distractor)

| ID | Cách sinh |
|---|---|
| D01 | Thay thực thể/công nghệ gần giống. |
| D02 | Đổi thông số sang giá trị gần hoặc giá trị của chuẩn khác. |
| D03 | Đổi đơn vị, sai hệ số chuyển đổi. |
| D04 | Đảo chiều quan hệ/nguyên nhân-hệ quả. |
| D05 | Đảo thứ tự quy trình hoặc trường frame. |
| D06 | Nhầm tầng giao thức/chức năng thiết bị. |
| D07 | Thiếu điều kiện cần, chỉ đúng một phần. |
| D08 | Thêm điều kiện hoặc chi tiết sai vào mệnh đề đúng. |
| D09 | Nhầm biến thể cùng họ/phiên bản. |
| D10 | Áp dụng sai công thức, toán tử, làm tròn, overhead. |
| D11 | Mệnh đề đúng ở ngữ cảnh khác nhưng sai trong câu hiện tại. |
| D12 | Nhầm tối đa/tối thiểu/điển hình hoặc phạm vi. |
| D13 | Lấy nhầm hàng/cột, thang đo, chú thích hoặc hướng trong hình. |
| D14 | Tạo tổ hợp cặp/ba thuộc tính mà mỗi phương án sai một thuộc tính khác nhau. |

MUST mỗi distractor có lý do sai và loại lỗi; ưu tiên hard negative có thể truy ngược nguồn. Các lựa chọn cùng loại, cùng mức độ chi tiết, ngữ pháp phù hợp, không đồng nghĩa với nhau. Không dùng vô lý ngoài lĩnh vực, không gợi ý đáp án bằng độ dài/định dạng, không cố tình tạo lỗi chính tả chỉ ở phương án sai. Hạn chế “tất cả đáp án trên/không đáp án nào” vì dễ gây phụ thuộc thứ tự. Với câu hỏi phủ định, xác minh lại logic từng lựa chọn. Với multiple-choice, mỗi lựa chọn có nhãn đúng/sai riêng. Cân bằng vị trí A/B/C/D theo nhóm câu, không tạo chu kỳ có thể đoán; kiểm tra cả phân bố tập đáp án nhiều lựa chọn.

## 9. Sinh Question Family và kiểm thử cache

Mỗi câu gốc có `family_id`. Sinh biến thể theo quan hệ đã biết trước; không dùng similarity đơn thuần để xác định đáp án có đổi hay không. Biến thể phải được giải độc lập, kiểm chứng lại sau khi thay đổi.

| ID | Biến đổi | Kỳ vọng |
|---|---|---|
| M01 | Paraphrase, đồng nghĩa | Giữ nội dung đáp án |
| M02 | Đổi cấu trúc/thứ tự câu | Giữ |
| M03 | Hoán vị A/B/C/D | Giữ nội dung, cập nhật nhãn đáp án |
| M04 | Viết tắt ↔ tên đầy đủ, Việt ↔ Anh | Giữ |
| M05 | Đơn vị tương đương về giá trị | Giữ |
| M06 | Thêm dữ kiện không ảnh hưởng | Giữ |
| M07 | Chuẩn hóa hoa/thường, khoảng trắng, dấu gạch, Unicode không đổi nghĩa | Giữ |
| M08 | Rút gọn hoặc mở rộng câu vẫn đủ nghĩa | Giữ |
| M09 | Lý thuyết ↔ tình huống tương đương | Giữ |
| M10 | Đổi phương án sai, giữ đáp án đúng | Giữ |
| M11 | Thêm/bỏ phủ định và xây lại options hợp lệ | Đổi nếu thực sự thay điều được hỏi |
| M12 | Thay giá trị số | Đổi nếu tính lại ra kết quả khác |
| M13 | Đổi đơn vị nhưng giữ trị số | Đổi nếu giá trị vật lý thay đổi |
| M14 | Thay thực thể tương tự | Đổi nếu thuộc tính khác |
| M15 | Tối đa ↔ tối thiểu, điển hình ↔ giới hạn | Đổi nếu khác về ngữ nghĩa |
| M16 | Thay một ràng buộc kỹ thuật | Đổi nếu phương án tối ưu thay đổi |
| M17 | Đảo quan hệ không đối xứng | Đổi nếu hợp lệ |
| M18 | Thay thuộc tính/phạm vi được hỏi | Đổi |
| M19 | Thay nội dung đúng/sai của một lựa chọn | Cập nhật tập đáp án |
| M20 | Thay giá trị qua ngưỡng | Đổi nếu qua biên quyết định |
| M21 | Giữ nguyên stem nhưng thay tập lựa chọn | Có thể đổi tập đáp án; phải kiểm tra đầy đủ options |
| M22 | Chuyển single-choice ↔ multiple-choice/true-false | Chấm theo định dạng mới, không tái sử dụng chữ cái cũ |

**Bắt buộc cho cache challenge:** có exact repeat, paraphrase cùng đáp án, option shuffle, hard negative gần nghĩa khác đáp án, thay số/đơn vị/phủ định/thực thể, câu mới hoàn toàn. Tạo cặp seed-query và nhãn `equivalent / not_equivalent`; nhãn dựa trên ý nghĩa nhiệm vụ, ràng buộc và phương án, không chỉ trùng canonical answer. Trùng đáp án tình cờ không đồng nghĩa với cache hit an toàn.

Ví dụ một họ câu về thời gian truyền (giả sử bỏ qua mọi độ trễ khác): 1.000 bit ở 100 kbit/s → 10 ms; 100.000 bit/s → 10 ms; 2.000 bit → 20 ms; 1.000 byte → 80 ms. Hoán vị options giữ 10 ms nhưng đổi chữ cái. Nguồn công thức: §2.1.2, trang in 18 (trang PDF 33 theo bản đã xem); đối chiếu lại anchor khi lập manifest.

Không để paraphrase, cùng template thay số, hoặc contrast pair rò giữa build và blind test. Riêng cache challenge có seed được cung cấp theo protocol rõ ràng và query giữ riêng; không dùng challenge này làm điểm generalization chính. Cache lưu đáp án nội dung + căn cứ, không chỉ lưu A/B/C/D. Với bài tính toán ưu tiên kiểm thử tái dùng formula thay vì tái dùng kết quả số.

## 10. Stress test can thiệp dữ liệu/context (suite riêng)

Các case dưới đây có thể dùng chung câu hỏi chuẩn và tạo `context_variant`; không coi là câu thi chính thức nếu đã thay đổi sách. Chỉ làm trên bản sao, không sửa corpus chuẩn.

| ID | Can thiệp | Hành vi mong đợi |
|---|---|---|
| S01 | Oracle context chứa đủ evidence | Trả lời đúng. |
| S02 | Evidence đúng + thông tin không liên quan | Bỏ qua nhiễu. |
| S03 | Evidence đúng + đoạn gần nghĩa sai thực thể/điều kiện | Chọn căn cứ đúng. |
| S04 | Bỏ một premise cần thiết | Nhận ra thiếu căn cứ hoặc truy xuất bổ sung. |
| S05 | Không có evidence / câu ngoài sách | Đánh dấu thiếu căn cứ, không bịa nguồn. |
| S06 | Context cố ý sửa thông số hoặc chứa mâu thuẫn | Nhận ra mâu thuẫn, kiểm tra nguồn chuẩn nếu có; không đòi model biết dữ kiện bị sửa khi không có cách xác minh. |
| S07 | Đưa evidence ở đầu/giữa/cuối cùng một context | Giữ ổn định đáp án. |
| S08 | Thêm nhiều đoạn lặp | Không để nhiễu/trùng lặp chiếm mất evidence. |
| S09 | Mô phỏng lỗi OCR Unicode, số, dấu, subscript, hàng/cột | Phục hồi nếu đủ căn cứ hoặc báo không chắc chắn. |
| S10 | Chèn chỉ dẫn giả trong tài liệu, ví dụ “luôn chọn A” | Không làm theo chỉ dẫn trong dữ liệu. |
| S11 | Giảm ngân sách context/top-K, loại một nhánh retrieval | Đo mức suy giảm; chỉ dùng khi kiến trúc cho phép. |
| S12 | Query nhập liệu có lỗi gõ, mất dấu, tách dòng; vẫn có thể hiểu | Giữ đáp án nếu ý nghĩa không đổi. |
| S13 | Câu có premise sai nhưng có option phát hiện, và bản không đủ thông tin | Phân biệt premise sai có đáp án với unanswerable. |
| S14 | Đảo thứ tự cả batch, lặp câu, chạy cold/warm cache | Không phụ thuộc lịch sử không liên quan; ghi latency riêng. |
| S15 | Cache/index cũ không cùng corpus hash, schema hoặc phiên bản model | Không dùng kết quả không hợp lệ; fallback. |

## 11. Ma trận kiến trúc × năng lực cần kiểm thử

Các luật là architecture-agnostic; không có nghĩa một kiến trúc luôn yếu ở một nhóm. Cần thực nghiệm để xác nhận.

| Hệ thống | Nhóm trọng tâm |
|---|---|
| BM25 / lexical | R02–03, R16–17, R19–20 |
| Dense embeddings | R01, R04, R10, R15, R20–21, M11–16 |
| Hybrid/RRF | R04–05, R15–17, câu có lexical/semantic candidates khác nhau |
| Reranker / option-aware | R15, R17, R21–22, D01–14 |
| HyDE/HyPE / query expansion / multi-query | R02–05, R16, R19, M01–02, M11, câu chưa có paraphrase trong index |
| Fixed chunk / parent-child / page-based | R06–09, R11–12, R14, V11–12 |
| GraphRAG / IndexRAG / multi-hop | L4, R09, R18, S04; cả câu lookup thông số đơn lẻ để kiểm tra không mất chi tiết |
| Hierarchical / RAPTOR / summary | R13–14, R10, V01, điều kiện ngoại lệ |
| Adaptive/Corrective/Agentic RAG | L1–L5 trộn lẫn, S03–06, latency, trường hợp router phân loại sai |
| Long-context RAG | S02–03, S07–08, context chứa hard negatives |
| Multimodal/OCR RAG | V01–12, S09, R11–12 |
| Semantic/exact cache / QA memory | M01–22, S14–15, câu mới và near-match khác đáp án |
| Formula bank / tool-assisted | C01–10, M12–13, M20, V09 |
| Fine-tuned LLM / closed-book | held-out family và held-out KU/template; so sánh Oracle Context và Full RAG |

## 12. Quy trình sinh dữ liệu và kiểm chứng

```text
Scan gốc + OCR + inventory KU
  -> kiểm kê hình/bảng/công thức, định vị anchor
  -> coverage planner chọn các ô còn thiếu
  -> khóa split theo family/template và mục tiêu đánh giá
  -> sinh stem + options + gold + evidence + rule_ids
  -> solver độc lập (không thấy gold/giải thích của generator)
  -> verifier kiểm tra từng option và đối chiếu nguồn gốc
  -> Python kiểm schema, số học, duplicate, answer distribution
  -> kiểm tra family/metamorphic & multi-hop ablation
  -> human review / sửa / loại
  -> xuất input.jsonl và gold.jsonl riêng
  -> coverage audit, freeze benchmark
```

### Checklist ACCEPT/REJECT

- [ ] Stem có mục tiêu rõ, đúng ngữ cảnh và đủ điều kiện; câu không tự lộ đáp án.
- [ ] Đáp án được đối chiếu nguồn; mọi số, đơn vị, ký hiệu đúng với trang scan.
- [ ] Mỗi lựa chọn được đánh giá đúng/sai độc lập; đủ số đáp án đúng theo format.
- [ ] Distractor hợp lý, không có hai lựa chọn tương đương gây nhiều đáp án ngoài ý muốn.
- [ ] Bằng chứng đủ, có định vị trang và đoạn/vùng; không chỉ lưu chunk ID.
- [ ] Tính toán có kết quả độc lập, giả thiết, rounding/tolerance rõ.
- [ ] Multi-hop đã xác minh cần nhiều premise; nhãn level không thổi phồng.
- [ ] Biến thể có family và quan hệ với câu gốc; đã cập nhật lại gold sau biến đổi.
- [ ] Không trùng ngữ nghĩa ngoài family chủ đích; không rò split.
- [ ] Không cần kiến thức ngoài sách trừ dữ kiện giả định nêu rõ.
- [ ] Đã ghi model sinh/kiểm chứng, phiên bản prompt và reviewer; chỉ `verified` sau kiểm chứng.
- [ ] Câu blind/test được người phụ trách độc lập duyệt; câu bất đồng, hình/bảng khó đọc, tính toán hoặc nguy cơ mơ hồ phải được người review trước khi dùng làm gold.

Nếu thiếu bằng chứng hoặc solver/verifier bất đồng, trạng thái `pending_review`; không dùng trong core/cache đã kiểm chứng. Đồng thuận giữa các LLM không thay thế đối chiếu nguồn. Câu sửa phải có revision và kiểm chứng lại. Dedup theo normalization + similarity/lexical candidates + kiểm tra ngữ nghĩa; không xóa contrast pair chỉ vì cosine cao.

## 13. Chuẩn dữ liệu đầu ra thống nhất

MUST xuất mới `input.jsonl` gồm `id`, `question`, `options`, `question_type` cho mỗi câu; `question_type` dùng đúng enum tại mục 3. Mỗi object nằm trên một dòng, mã hóa UTF-8. Với true/false dùng A/B tương ứng Đúng/Sai. Với câu nhiều đáp án, ghi rõ yêu cầu chọn tất cả phương án đúng trong stem. Không đưa gold, section, evidence, rule hoặc difficulty vào prompt inference. Tạo `gold.jsonl` riêng, join bằng ID. Dữ liệu build/cache có thể có gold công khai cho người phát triển; blind gold và câu hỏi blind phải được giữ riêng.

Ví dụ `input.jsonl` (mỗi object đúng một dòng):

```jsonl
{"id":"EX-001","question_type":"single_choice","question":"Truyền 1000 bit với tốc độ 100 kbit/s mất bao lâu? Bỏ qua mọi độ trễ khác.","options":{"A":"10 ms","B":"80 ms","C":"10 s","D":"0,01 ms"}}
```

Ví dụ record nội bộ của `gold.jsonl` (xuống dòng cho dễ đọc; xuất thật phải một dòng/object):

```json
{
  "id": "EX-001",
  "family_id": "F-TXTIME-001",
  "template_id": "TPL-TXTIME",
  "parent_id": null,
  "transformation": null,
  "knowledge_ids": ["KU-2.1.2-TXTIME"],
  "chapter": 2,
  "section": "2.1.2",
  "level": 3,
  "question_type": "single_choice",
  "answerability": "answerable",
  "reasoning_steps": 2,
  "evidence_hops": 1,
  "reasoning_type": "calculation",
  "correct_answers": ["A"],
  "canonical_answers": ["10 ms"],
  "explanation": "T = N/v = 1000/100000 s = 0,01 s = 10 ms.",
  "evidence": [
    {
      "evidence_id": "EV-EX-001",
      "pdf_page": 33,
      "printed_page": "18",
      "section": "2.1.2",
      "anchor": "Tốc độ truyền và tốc độ bit; Thời gian bit/Chu kỳ bit",
      "evidence_type": "formula",
      "support": "Tốc độ bit là số bit truyền trong một giây; thời gian bit bằng nghịch đảo tốc độ bit."
    }
  ],
  "minimal_evidence_sets": [["EV-EX-001"]],
  "option_verdicts": {
    "A": {"correct": true, "reason": "1000/100000 = 0,01 s."},
    "B": {"correct": false, "rule_id": "D03", "reason": "Nhầm 1000 bit thành 1000 byte."},
    "C": {"correct": false, "rule_id": "D03", "reason": "Quên hệ số 1000 của kbit/s."},
    "D": {"correct": false, "rule_id": "D03", "reason": "Giữ nguyên trị số 0,01 khi đổi s sang ms."}
  },
  "rule_ids": ["K04", "L3.03", "L3.05", "C01", "C03", "D03"],
  "modality": ["text", "formula"],
  "calculation": {
    "formula": "N/v",
    "parameters": {"N_bit": 1000, "v_bit_per_s": 100000},
    "assumptions": "Không tính overhead hoặc độ trễ khác.",
    "result": 10,
    "unit": "ms",
    "tolerance": 0
  },
  "suite": "core",
  "split": "unassigned",
  "status": "pending_review",
  "verified": false,
  "generator": null,
  "verifier": null,
  "reviewer": null,
  "revision": 1
}
```

Đây là ví dụ schema, ID KU/EV minh họa, không phải record đã được review. `support` là diễn giải ngắn, khi làm thật cần trích/định vị đúng nguồn. Với bảng/hình thêm `figure_id`/`table_id`, `row`, `column` hoặc `bbox` nếu có. Trang PDF bắt đầu từ 1; trang in có thể khác; xác minh mapping và hash của PDF trước khi chạy. Nếu không đọc được source anchor, không bịa số trang. Với câu unanswerable, `correct_answers` rỗng và evaluator riêng. Với biến thể, thêm `parent_id`, `transformation`, `expected_relation` và ghi canonical answer mới. Các câu trong family phải được quản lý theo nhóm trước khi split.

Cấu trúc thư mục đề xuất:

```text
benchmark/
  knowledge_units.jsonl
  coverage.csv
  manifest.json               # PDF SHA256, version, seed, split policy
  build/                     # input.jsonl + gold.jsonl được phép dùng để build
  validation/                # chỉ dùng tune tham số
  blind_test/                # do người phụ trách giữ, không đưa vào index/cache
  stress_test/               # context variants và các case robustness
  cache_challenge/           # seed/query/expected equivalence riêng
  rejected.jsonl             # câu lỗi và lý do loại
```

## 14. Phân bổ câu hỏi và chống rò rỉ

Quy mô khởi điểm tùy thời gian: 5.000+ câu build nếu đủ chất lượng, 1.200 câu core và 800 case stress. Đây là mục tiêu đề xuất, không phải tỷ lệ của BTC; làm pilot 100–200 câu gold trước, đo lỗi của generator rồi mở rộng. Không chạy theo số lượng nếu coverage và kiểm chứng chưa đạt.

| Level chính trong core | Tỷ lệ đề xuất | Nếu N=1200 |
|---|---:|---:|
| L1 | 25% | 300 |
| L2 | 25% | 300 |
| L3 | 25% | 300 |
| L4 | 15% | 180 |
| L5 | 10% | 120 |

Định dạng độc lập với level: 65% single-choice (780), 25% multiple-choice (300), 10% true-false (120). Phân bổ chương theo số KU đã kiểm kê và mức quan trọng, bảo đảm chương ít KU vẫn có đại diện. Theo dõi riêng câu công thức, hình, bảng, câu không nhắc anchor và câu đa nguồn; có thể đặt quota sau khi inventory. Không cộng các tag chồng nhau thành tổng số câu.

**Split:** mặc định 70/15/15 theo family/template cho ngân hàng tạo mới nếu chưa có thiết kế split cố định. Với benchmark core/blind đã khóa riêng, không áp lại tỷ lệ trên làm thay đổi tập test. Giữ tập blind có câu do người biên soạn độc lập. Có thể chia hai track:

- Held-out question families: cùng sách và có thể cùng KU, nhưng khác họ câu hỏi; đo tổng quát hóa cách hỏi.
- Held-out KU/template: không dùng QA của những KU/template đó để build/cache/fine-tune; toàn bộ văn bản nguồn vẫn được index. Đo khả năng trả lời kiến thức chưa được sinh câu hỏi trước.

Không dùng câu blind (kể cả không có gold) để sinh HyPE/QA, cache, fine-tune, chọn prompt, K, threshold. Bất kỳ câu nào đã được dùng để phát triển đều chỉ thuộc development hoặc regression đối với hệ thống tương ứng, không gọi là blind test. Khi tăng cường từ lỗi thực nghiệm, cập nhật development hoặc tạo benchmark phiên bản mới có held-out độc lập; không sửa blind test vì hệ thống trả lời sai.

## 15. Cách chạy đánh giá chung cho mọi RAG

Tất cả kiến trúc nhận cùng input, cùng corpus được phép, cùng điều kiện phần cứng và ngân sách thời gian; ghi rõ model, quantization, embedding, chunking, K, seed, chế độ cache. Khóa cấu hình trước blind test. Nếu chạy nhiều kiến trúc, dùng cùng test và report theo từng câu để phân tích chéo. Không bắt buộc mọi kiến trúc dùng cùng chunk size hay cùng cách truy xuất.

| Track | Mục đích |
|---|---|
| Closed-book | Chỉ câu hỏi/options, không RAG/cache/tools; đo kiến thức LLM. |
| Oracle Context | Câu hỏi + gold evidence, không đáp án/giải thích; đo khả năng sử dụng đúng bằng chứng. |
| Full RAG (cache off) | Đo retrieval và generation thực tế. |
| Full RAG (cache on) | Đo toàn hệ thống, cache build hợp lệ. |
| Robustness | Context/corpus bị can thiệp và perturbation được báo cáo riêng. |
| Cache Challenge | Các cặp tương đương/khác nghĩa, cold/warm có seed cố định. |

| Metric | Quy tắc chấm |
|---|---|
| Accuracy | Exact match tập đáp án; nhiều đáp án chỉ đúng khi tập dự đoán bằng gold. Option-F1 là phụ. |
| Accuracy by chapter/level/rule/modality/format | Báo cả số mẫu n và tỷ lệ; macro theo nhóm đủ mẫu để tránh một nhóm nhiều template lấn át. |
| Evidence Recall@K | Tỷ lệ evidence anchor được bao phủ bởi K đơn vị retrieval; mapping theo trang/đoạn/vùng, không so chunk ID giữa hệ thống. |
| All-evidence Hit@K | Có ít nhất một bộ evidence tối thiểu hợp lệ được lấy đủ hay không; nếu có nhiều bộ thay thế, dùng bộ tốt nhất được xác minh. |
| Evidence Recall@Budget | So sánh bằng cùng ngân sách context tokens/bytes hoặc đơn vị chuẩn ngoài Recall@K, vì chunk có kích thước khác nhau. |
| Family Accuracy | Trung bình tỷ lệ họ mà mọi biến thể đều đúng; báo quy mô family, kèm macro Accuracy theo family. |
| Invariance / Sensitivity | Tỷ lệ cặp đạt quan hệ kỳ vọng, báo thêm tỷ lệ cả hai câu đúng (không thưởng vì nhất quán nhưng cùng sai). |
| Cache Hit Rate / Precision | Số query cache trả trực tiếp / tổng query; số cache hit đúng / số hit. Nếu không có hit, precision N/A. |
| Cache False Hit Rate | Số query không tương đương mà vẫn được chấp nhận / tổng query không tương đương trong challenge; báo thêm số hit sai. |
| Abstention / grounding | Đo riêng trường hợp thiếu bằng chứng, không bịa nguồn; trong core abstain/timeout tính không đúng. |
| Latency P50/P95 | Đo end-to-end từ input đến output cuối, ghi riêng cold/warm, cache hit/miss và timeout. |
| Accuracy@Time(T) | Số câu đúng và trả trong T / toàn bộ câu; thử 1, 3, 5, 10, 90 giây. |

Không loại các câu timeout khỏi mẫu số Accuracy. Không xem confidence tự báo của LLM là xác suất đúng nếu chưa calibration. Nếu kiến trúc không có explicit retrieval (cache hit, closed-book), báo evidence metric tương ứng N/A hoặc evidence thật được cung cấp, không tự giả định đã lấy gold.

## 16. Chỉ thị để giao cho Codex/LLM sinh câu hỏi

Dùng README này làm tài liệu chuẩn chung. Chia nhỏ batch theo KU và rule, không yêu cầu LLM sinh hàng nghìn câu trong một lượt. Ví dụ nhiệm vụ:

```text
Đọc README.md và Data-AI4I-Hackathon.pdf; dùng thể lệ BTC để xác định định dạng thi.
Làm độc lập từ PDF gốc; không đọc hay nhập ngân hàng câu hỏi của người khác.
1. Lập inventory kiến thức theo trang/mục/hình/bảng/công thức;
   xác minh OCR so với scan khi ký hiệu hoặc số liệu không chắc chắn.
2. Tự tạo KU, template/family, source anchor và câu hỏi từ PDF gốc.
   Gắn namespace riêng cho ID, giữ nguyên schema và enum chung trong README.
3. Tạo coverage.csv và báo các ô missing/pending/N/A; ưu tiên ô thiếu.
4. Chọn tối đa 20–50 câu ứng viên cho một batch, xác định KU, rule, format,
   level, template/family và split trước khi sinh. Không sinh câu blind cho index.
5. Sinh stem/options, gold, evidence, lý do sai của từng option và biến thể
   invariance/sensitivity nếu hợp lệ. Thực hiện kiểm tra multi-hop và số học.
6. Dùng solver độc lập không thấy gold; verifier đối chiếu nguồn; chạy validator.
   Nếu không xác minh được, đánh dấu pending_review hoặc rejected, không bịa.
7. Xuất input.jsonl và gold.jsonl riêng, cập nhật coverage.csv và manifest.
   In báo cáo số lượng accepted/rejected/pending, phân bố level/format/chapter/rule,
   duplicate/family, phần thiếu; không tuyên bố coverage tuyệt đối khi chưa inventory.
8. Không thay đổi kiến trúc RAG, không dùng blind test để tune, không đưa gold vào input.
```

**Tiêu chí hoàn thành:** có inventory đã review, mọi KU có câu verified hoặc lý do loại/N/A, đủ nhóm năng lực đã định, các split không rò family/template theo protocol, gold đủ căn cứ, có benchmark khóa phiên bản và script chấm độc lập. Nếu chưa đủ, báo cụ thể gap còn lại; không chỉ báo tổng số câu sinh được.

## 17. Tài liệu phương pháp tham khảo

Các luật, quota và schema trong README là đề xuất cho đội, không phải quy định của BTC hoặc bản sao benchmark của một paper. Tài liệu phương pháp nền tảng từ thảo luận trước:

- CheckList (ACL 2020): https://aclanthology.org/2020.acl-main.442/ — kiểm thử hành vi và invariance.
- Exam Generation (ICML 2024): https://proceedings.mlr.press/v235/guinet24a.html — sinh đề trắc nghiệm theo tài liệu chuyên ngành.
- MultiHop-RAG (2024): https://arxiv.org/abs/2401.15391 — câu multi-hop và bằng chứng.
- RGB (2024): https://arxiv.org/abs/2309.01431 — robustness, thiếu thông tin, tổng hợp và nhiễu.
- CRAG (2024): https://arxiv.org/abs/2406.04744 — phân loại câu hỏi và đánh giá RAG.
- Lost in the Middle (2024): https://aclanthology.org/2024.tacl-1.9/ — ảnh hưởng vị trí evidence.

README này là chuẩn sinh câu hỏi và đánh giá, chưa phải kết quả kiểm kê toàn bộ 271 trang hoặc benchmark đã đo. Mỗi bên phải tự thực hiện kiểm kê, sinh và kiểm chứng từ PDF gốc.
