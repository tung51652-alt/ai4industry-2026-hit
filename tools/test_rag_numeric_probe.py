"""CPU tests for source-grounded frame sizes with synthetic evidence."""

import unittest

from rag_numeric_probe import solve_exam_numeric


def fragment(key, text, page):
    return {"key": key, "text": text, "pdf": page, "kind": "frame"}


ASCII = fragment("ascii", "Khung Modbus ASCII. Tổng độ dài 9 + 2k ký tự.", 201)
RTU = fragment("rtu", "Khung Modbus RTU. Tổng phần byte truyền 4 + n byte.", 202)
SD2 = fragment(
    "sd2", "Khung PROFIBUS: SD2(68H) | LE | LEr | SD2(68H) | DA | SA | FC | DU | FCS | ED(16H). "
    "Các ô trừ DU đều dài 8 bit (1 byte).", 157,
)
UART = fragment("uart", "PROFIBUS: Mỗi byte được chuyển thành một ký tự UART dài 11 bit.", 158)
CAN = fragment("can", "Khung dữ liệu CAN bỏ nhồi bit: khung chuẩn = 44 bit, khung mở rộng = 64 bit.", 180)


def solve(stem, contexts, *options):
    question = {"question_type": "single_choice", "question": stem, "options": dict(zip("ABCD", options, strict=True))}
    return solve_exam_numeric(question, contexts)


class FrameSizeTests(unittest.TestCase):
    def test_modbus_one_mode_change_payload(self):
        for size, length in [(0, 9), (13, 35)]:
            with self.subTest(size=size):
                question = f"Khung Modbus ASCII mang {size} byte dữ liệu. Toàn khung dài bao nhiêu ký tự?"
                self.assertEqual(solve(question, [ASCII], "4 byte", f"{length} ký tự", "22 ký tự", "11 ký tự").choice, "B")
        rtu = "Khung Modbus RTU có phần dữ liệu dài 13 byte. Tổng số byte truyền là bao nhiêu?"
        self.assertEqual(solve(rtu, [RTU], "17 byte", "17 ký tự", "37 byte", "13 byte").choice, "A")

    def test_modbus_pair_requires_both_modes_and_correct_units(self):
        question = (
            "Một thông báo Modbus mang 6 byte dữ liệu (không tính địa chỉ, mã hàm, kiểm lỗi). "
            "Độ dài đầy đủ của khung ASCII và phần byte truyền của khung RTU (không tính khoảng trống yên lặng) "
            "lần lượt là bao nhiêu?"
        )
        options = ("21 byte và 10 ký tự", "21 ký tự (ASCII) và 10 byte (RTU)",
                   "21 ký tự và 9 byte", "21 ký tự (RTU) và 10 byte (ASCII)")
        result = solve(question, [ASCII, RTU], *options)
        self.assertEqual((result.choice, result.basis), ("B", "ascii, rtu"))
        self.assertIsNone(solve(question, [ASCII], *options))
        self.assertIsNone(solve(question, [RTU], *options))
        self.assertIsNone(solve(question, [ASCII, RTU], *options[:3], "ASCII: 021 ký tự; RTU: 10 byte"))

    def test_modbus_does_not_measure_gap_or_just_checksum(self):
        for question in (
            "Khung Modbus RTU mang 4 byte dữ liệu. Độ dài khung tính cả khoảng lặng là bao nhiêu byte?",
            "Khung Modbus ASCII mang 4 byte dữ liệu. Mã LRC chiếm bao nhiêu ký tự?",
            "Khung Modbus ASCII mang 4 byte dữ liệu. Bỏ qua địa chỉ, khung dài bao nhiêu ký tự?",
            "Khung Modbus ASCII mang 4 byte dữ liệu. Khung dài bao nhiêu byte?",
            "Khung Modbus ASCII mang 4 byte dữ liệu. Phần cố định của khung dài bao nhiêu ký tự?",
        ):
            with self.subTest(question=question):
                self.assertIsNone(solve(question, [ASCII, RTU], "8 byte", "17 ký tự", "2 ký tự", "4 byte"))

    def test_modbus_accepts_complete_ocr_layout(self):
        text = ("Mỗi byte trong thông báo được truyền đi bằng hai ký tự ASCII. "
                "1 Ký tự 2 Ký tự 2 Ký tự n Ký tự 2 Ký tự 2 Ký tự CR + LF "
                "Hinh 4.17: Khung thông báo Modbus chế độ ASCII")
        question = "Khung Modbus ASCII mang 8 byte dữ liệu. Độ dài toàn khung là bao nhiêu ký tự?"
        options = ("21 ký tự", "25 ký tự", "13 ký tự", "25 byte")
        self.assertEqual(solve(question, [fragment("ocr", text, 201)], *options).choice, "B")
        self.assertIsNone(solve(question, [fragment("ocr", text.replace("n Ký tự", ""), 201)], *options))

    def test_profibus_uses_sd2_and_uart_with_changed_payload(self):
        question = (
            "Bức điện PROFIBUS-DP dùng SD2 với DU = 7 byte. Sau khi mã hóa toàn bộ sang UART "
            "(bỏ qua thời gian rỗi 33 bit trước khung), tổng số bit cần truyền là bao nhiêu?"
        )
        options = ("128 bit", "176 bit", "143 bit", "176 byte")
        result = solve(question, [SD2, UART], *options)
        self.assertEqual((result.choice, result.basis), ("B", "sd2, uart"))
        self.assertIsNone(solve(question, [SD2], *options))
        self.assertIsNone(solve(question, [UART], *options))
        self.assertIsNone(solve(question, [SD2, UART], *options[:3], "176 bit"))

    def test_profibus_rejects_wrong_link_frame_and_partial_counts(self):
        stem = ("Khung PROFIBUS SD2 mang 7 byte dữ liệu sử dụng, truyền bằng UART. "
                "Bỏ qua thời gian rỗi 33 bit. Tổng số bit cần truyền là bao nhiêu?")
        variants = [
            stem.replace("Bỏ qua", "Tính cả"),
            stem.replace("33 bit", "30 bit"),
            stem.replace("UART.", "UART 10 bit."),
            stem.replace("SD2", "SD3"),
            stem.replace("PROFIBUS", "PROFIBUS và CAN"),
            stem.replace("7 byte", "247 byte"),
            stem.replace("Tổng số bit", "Chỉ tính số bit"),
            stem.replace("Tổng số bit", "Bỏ qua cả FCS. Tổng số bit"),
        ]
        for question in variants:
            with self.subTest(question=question):
                self.assertIsNone(solve(question, [SD2, UART], "176 bit", "2816 bit", "209 bit", "160 bit"))

    def test_can_standard_extended_and_pair(self):
        scope = "Bỏ qua nhồi bit và khoảng cách giữa hai khung."
        for mode, size, length in [("chuẩn", 3, 68), ("mở rộng", 8, 128)]:
            with self.subTest(mode=mode):
                question = f"Khung dữ liệu CAN {mode} mang {size} byte dữ liệu. {scope} Tổng số bit của khung là bao nhiêu?"
                self.assertEqual(solve(question, [CAN], "49 bit", "69 bit", "57 bit", f"{length} bit").choice, "D")
        pair = f"Khung dữ liệu CAN mang 2 byte dữ liệu. {scope} Độ dài khung mở rộng và khung chuẩn lần lượt là bao nhiêu?"
        options = ("60 bit và 80 bit", "80 bit (mở rộng) và 60 bit (chuẩn)", "80 byte và 60 byte", "60 bit")
        self.assertEqual(solve(pair, [CAN], *options).choice, "B")
        self.assertIsNone(solve(pair, [], *options))
        incomplete = dict(CAN, text="Khung dữ liệu CAN. Khung chuẩn = 44 bit.")
        self.assertIsNone(solve(pair, [incomplete], *options))
        self.assertIsNone(solve(pair, [CAN], *options[:3], "80 bit và 60 bit"))

    def test_can_rejects_stuffing_gap_fragments_and_out_of_range_payload(self):
        stem = ("Khung dữ liệu CAN chuẩn mang 5 byte dữ liệu. Bỏ qua nhồi bit và khoảng cách giữa hai khung. "
                "Tổng số bit của khung là bao nhiêu?")
        variants = [
            stem.replace("Bỏ qua nhồi bit và", "Tính cả nhồi bit, bỏ qua"),
            stem.replace(" và khoảng cách giữa hai khung", ""),
            stem.replace("nhồi bit và ", ""),
            stem.replace("Bỏ qua", "Không được bỏ qua"),
            stem.replace("Tổng số bit của khung", "Tổng số bit của Data+ACK+EOF"),
            stem.replace("Tổng số bit của khung", "Tổng số bit của Data, ACK và EOF"),
            stem.replace("Tổng số bit của khung", "Tổng số bit từ trường Data đến EOF"),
            stem.replace("Tổng số bit của khung", "Số bit ACK chiếm bao nhiêu bit, tổng số bit"),
            stem.replace("Tổng số bit của khung", "Bỏ qua CRC. Tổng số bit của khung"),
            stem.replace("5 byte", "9 byte"),
            stem.replace("CAN chuẩn", "CAN"),
        ]
        for question in variants:
            with self.subTest(question=question):
                self.assertIsNone(solve(question, [CAN], "84 bit", "116 bit", "49 bit", "77 bit"))


if __name__ == "__main__":
    unittest.main()
