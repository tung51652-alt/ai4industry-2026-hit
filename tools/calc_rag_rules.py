"""Calculation routing and source-grounded arithmetic for Vietnamese MCQs."""

from dataclasses import dataclass
from decimal import Decimal, localcontext
import re
import unicodedata


NUMBER = r"[+-]?\d+(?:[.,]\d+)?"
TIME_UNIT = r"ns|μs|us|ms|s|giây"
RATE_UNIT = r"[kmg]?bit/s|[kmg]?bps"
TIME_SCALE = {"ns": Decimal("1e-9"), "μs": Decimal("1e-6"), "us": Decimal("1e-6"),
              "ms": Decimal("1e-3"), "s": Decimal(1), "giây": Decimal(1)}
RATE_SCALE = {"": Decimal(1), "k": Decimal(1000), "m": Decimal(1000000), "g": Decimal(1000000000)}
TRANS = str.maketrans({"−": "-", "–": "-", "—": "-", "µ": "μ"})


@dataclass(frozen=True)
class Answer:
    operation: str
    choice: str
    value: str
    basis: str


def norm(text):
    return unicodedata.normalize("NFC", text).lower().translate(TRANS)


def fold_vi(text):
    folded = "".join(ch for ch in unicodedata.normalize("NFD", text) if unicodedata.category(ch) != "Mn")
    return folded.replace("đ", "d").replace("Đ", "D").lower().translate(TRANS)


def number(value):
    return Decimal(value.replace(",", "."))


QUESTION_PREFIX = re.compile(
    r"^\s*(?:cau\s*\d+\s*[.:)\-]\s*)?(?:\(\s*(?:chon\s*(?:1|mot|nhieu)\s*dap\s*an|dung\s*/\s*sai|mot\s*dap\s*an|nhieu\s*dap\s*an)\s*\)\s*)?",
    re.I,
)


def strip_question_prefix(text):
    return QUESTION_PREFIX.sub("", fold_vi(text)).strip()


def old_route(question):
    body = strip_question_prefix(question)
    raw_body = re.sub(r"^\s*(?:câu\s*\d+\s*[.:)\-]\s*)?(?:\([^)]{0,35}\)\s*)?", "", question.lower()).strip()
    return bool(re.search(r"\d", body) and (
        re.search(r"\b(?:bao nhie{1,2}u|tinh|may|toi da|toi thieu)\b", body)
        or re.search(r"\bbằng\b", raw_body)
    ))


RATIO_CALC_RE = re.compile(
    r"\b(?:giam|tang|gap)\s+(?:dung\s+)?(?:trong\s+khoang\s+)?\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?\s*lan\b",
    re.I,
)


def extended_route(question, options):
    if old_route(question):
        return True
    text = strip_question_prefix(question)
    if RATIO_CALC_RE.search(text):
        return True
    numeric_answers = sum(
        bool(re.match(rf"^\s*(?:{NUMBER}(?:\s|$|%|[a-zμΩ]|[-x×])|[0-9a-f]{{2,4}}\s*hex\b)", fold_vi(s)))
        for s in options.values()
    )
    if not re.search(r"\d", text) or numeric_answers < 2:
        return False
    return bool(re.search(
        r"khoang nay|bao lau|chuoi|day|checksum|crc|lrc|parity|nhoi bit|gia tri logic|trang thai logic|"
        r"logic la|lan luot la|nho nhat|lon nhat|thoi gian|cong.{0,28}nhan|tich toc do|ma ham.{0,35}\(hex\)",
        text,
    ))


def unique_option(options, matches):
    found = [key for key, value in options.items() if matches(norm(value).strip())]
    return found[0] if len(found) == 1 else None


def match_literal(options, operation, value, basis="question"):
    choice = unique_option(options, lambda s: s == value.lower())
    return Answer(operation, choice, value, basis) if choice else None


def match_time(options, operation, seconds, basis="question"):
    def matches(text):
        if len(seconds) == 1:
            match = re.fullmatch(rf"({NUMBER})\s*({TIME_UNIT})", text)
            return match and number(match[1]) * TIME_SCALE[match[2]] == seconds[0]
        match = re.fullmatch(rf"({NUMBER})\s*(?:-|đến|tới)\s*({NUMBER})\s*({TIME_UNIT})", text)
        return match and tuple(number(match[i]) * TIME_SCALE[match[3]] for i in (1, 2)) == seconds

    choice = unique_option(options, matches)
    return Answer(operation, choice, "–".join(f"{x:f}" for x in seconds) + " s", basis) if choice else None


def crc_remainder(payload, polynomial):
    degree = len(polynomial) - 1
    remainder = int(payload, 2) << degree
    divisor = int(polynomial, 2)
    while remainder.bit_length() > degree:
        remainder ^= divisor << (remainder.bit_length() - len(polynomial))
    return f"{remainder:0{degree}b}"


def stuff_bits(payload, limit, ones_only):
    previous, streak, result = None, 0, []
    for bit in payload:
        streak = streak + 1 if bit == previous else 1
        previous = bit
        result.append(bit)
        if streak == limit and (bit == "1" or not ones_only):
            previous = "0" if bit == "1" else "1"
            streak = 1
            result.append(previous)
    return "".join(result)


def bit_operation(text, options):
    if "crc" in text and "đa thức" in text:
        g = re.search(r"\bg\s*=\s*(1[01]{1,31})\b", text)
        payload = re.search(r"\bi\s*=\s*([01]{1,256})\b", text)
        if g and payload and g[1].endswith("1"):
            return match_literal(options, "crc_remainder", crc_remainder(payload[1], g[1]))
    if "lrc" in text and "hex" in text and not re.search(r"\bxor\b|bù một", text):
        match = re.search(r"\bbyte\s+([0-9a-f]{2}(?:\s*[,;]\s*[0-9a-f]{2}){1,120})\s*\(hex\)", text)
        if match:
            values = [int(s.strip(), 16) for s in re.split(r"[,;]", match[1])]
            basis = "question" if "bù hai" in text else "conventional LRC-8"
            return match_literal(options, "lrc8", f"{(-sum(values)) % 256:02X}", basis)
    mode = re.search(r"\bparity\s+(chẵn|lẻ)", text)
    if mode:
        payload = re.search(r"\bdãy(?:\s+bit)?(?:\s+(?:nguyên bản|nguồn|gốc|dữ liệu))?(?:\s+là)?\s+([01]{3,256})\b", text)
        if payload and re.search(r"gửi|truyền", text):
            bit = (payload[1].count("1") % 2) ^ (mode[1] == "lẻ")
            return match_literal(options, "append_parity", payload[1] + str(bit))
    if "nhồi bit" in text and re.search(r"gửi|truyền", text) and not re.search(r"bên nhận|nhận được", text):
        payload = re.search(r"\bdãy(?:\s+nguồn)?\s+([01]{3,256})\b", text)
        if payload and re.search(r"\bcan\b", text):
            return match_literal(options, "can_bit_stuffing", stuff_bits(payload[1], 5, ones_only=False), "CAN stuffing rule")
        n = re.search(r"\bn\s*=\s*([2-8])\b", text)
        if payload and n:
            return match_literal(options, "ones_bit_stuffing", stuff_bits(payload[1], int(n[1]), ones_only=True), "ones-stuffing rule")
    return None


def time_operation(text, options):
    duration = re.search(rf"(?:mỗi bit|thời gian bit(?: là)?)\s*({NUMBER})\s*({TIME_UNIT})\b", text)
    interval = re.search(r"\b(\d+)\s*(?:-|đến|tới)\s*(\d+)\s*(?:thời gian bit|chu kỳ bit)\b", text)
    if duration and interval and "khoảng" in text:
        step = number(duration[1]) * TIME_SCALE[duration[2]]
        if step > 0 and int(interval[1]) <= int(interval[2]):
            return match_time(options, "bit_interval", tuple(Decimal(interval[i]) * step for i in (1, 2)))

    stage = re.search(r"lần xung đột thứ\s+(\d+)\b", text)
    if stage and "khe thời gian" in text and 1 <= int(stage[1]) <= 10:
        max_slots = 2 ** int(stage[1]) - 1
        slot = re.search(rf"khe thời gian(?: cơ bản| là)?\s*({NUMBER})\s*({TIME_UNIT})\b", text)
        if slot and re.search(r"lâu nhất|tối đa", text):
            return match_time(options, "backoff_time", (max_slots * number(slot[1]) * TIME_SCALE[slot[2]],), "binary exponential backoff")
        if "khoảng nào" in text:
            return match_literal(options, "backoff_slots", f"0 đến {max_slots}", "binary exponential backoff")

    rate = re.search(rf"({NUMBER})\s*({RATE_UNIT})\b", text)
    if rate:
        prefix = re.sub(r"(?:bit/s|bps)$", "", rate[2])
        bits_per_second = number(rate[1]) * RATE_SCALE[prefix]
        if bits_per_second <= 0:
            return None
        if re.search(r"\bthời gian bit\b", text) and not re.search(r"khung|ký tự|thời gian rỗi|khoảng nghỉ", text):
            return match_time(options, "bit_duration", (Decimal(1) / bits_per_second,))
        frame = re.search(r"(?:truyền|khung tối thiểu)\s+(\d+)\s+byte\b", text)
        if frame and re.search(r"mất bao lâu|thời gian truyền", text):
            return match_time(options, "byte_transmission_time", (Decimal(frame[1]) * 8 / bits_per_second,))
        frame = re.search(r"\b(?:truyền\s+)?(\d+)\s+ký tự\b|\bkhung\s+rtu\s+(\d+)\s+byte\b", text)
        size = re.search(r"\bmỗi ký tự(?: dùng bức điện)?\s+(\d+)\s+bit\b", text)
        if frame and size and re.search(r"không có khoảng nghỉ|không tính khoảng lặng|không tính thời gian rỗi", text):
            seconds = Decimal(frame[1] or frame[2]) * Decimal(size[1]) / bits_per_second
            return match_time(options, "character_transmission_time", (seconds,))
    return None


def table_or_formula_operation(text, options, contexts):
    voltage = re.search(rf"(?:đo được|nhận điện áp(?: chênh lệch)?)\s*({NUMBER})\s*v\b", text)
    if voltage and "rs-232" in text and "logic" in text:
        volts = number(voltage[1])
        interval = rf"({NUMBER})\s*v\s*(?:tới|đến)\s*({NUMBER})\s*v"
        for ctx in contexts:
            source = norm(ctx["text"])
            if "rs-232" not in source:
                continue
            bands = re.findall(interval + r"\s*ứng với giá trị logic\s*([01])", source)
            for start, end, logic in bands:
                if number(start) < volts < number(end):
                    return match_literal(options, "voltage_band", logic, ctx["key"])
            neutral = re.search(interval + r"\s*là phạm vi không được định nghĩa", source)
            if neutral and number(neutral[1]) < volts < number(neutral[2]):
                choice = unique_option(options, lambda s: s in {"không xác định", "không được định nghĩa"})
                if choice:
                    return Answer("voltage_band", choice, "Không được định nghĩa", ctx["key"])

    if "csma/cd" in text and re.search(r"chiều dài dây phải nhỏ hơn|dây phải ngắn hơn", text):
        payload = re.search(r"\bdài\s+(\d+)\s+bit\b", text)
        rate = re.search(rf"({NUMBER})\s*({RATE_UNIT})\b", text)
        if payload and rate:
            for ctx in contexts:
                source = re.sub(r"\s+|\\[()]|\$", "", norm(ctx["text"]))
                if re.search(r"lv<100[.,]000[.,]000n", source):
                    prefix = re.sub(r"(?:bit/s|bps)$", "", rate[2])
                    speed = number(rate[1]) * RATE_SCALE[prefix]
                    if speed <= 0:
                        break
                    meters = Decimal(100000000) * int(payload[1]) / speed
                    choice = unique_option(options, lambda s: bool(m := re.fullmatch(rf"({NUMBER})\s*m", s)) and number(m[1]) == meters)
                    if choice:
                        return Answer("csma_cd_length_bound", choice, f"{meters:f} m", ctx["key"])
    return None


def solve(question, options, contexts):
    text = norm(question)
    with localcontext() as ctx:
        ctx.prec = 40
        answer = bit_operation(text, options) or time_operation(text, options)
        if answer:
            return answer
        if "tổ hợp" in text and not re.search(r"hợp lệ|dành riêng|dự trữ|loại trừ|dùng được", text):
            match = re.search(r"\b([a-z])(\d{1,2})\s*-\s*\1(\d{1,2})\b", text)
            if match and abs(int(match[2]) - int(match[3])) <= 31:
                return match_literal(options, "bit_combinations", str(2 ** (abs(int(match[2]) - int(match[3])) + 1)))
        return table_or_formula_operation(text, options, contexts)


def mbp_cable_length(text, options, contexts):
    if not re.search(r"\bmbp\b|iec\s+1158-2", text) or "chiều dài" not in text:
        return None
    station = re.search(
        rf"\b(\d+)\s+(?:trạm|thiết bị trường)\b.{{0,45}}\bmỗi (?:trạm|thiết bị)"
        rf"(?: tiêu thụ| tiêu hao)?\s*({NUMBER})\s*ma\b",
        text,
    )
    cable = re.search(rf"\b(?:cáp|tiết diện)\s*(?:tiết diện\s*)?({NUMBER})\s*mm²", text)
    supply = re.search(r"\bkiểu\s+(iv|iii|ii|i)\b", text)
    reserve = re.search(rf"({NUMBER})\s*ma\s*(?:cho|dự trữ cho)\s*(?:thiết bị ngắt lỗi\s+)?fde\b", text)
    if not all((station, cable, supply, reserve)):
        return None
    current = int(station[1]) * number(station[2]) + number(reserve[1])
    if int(station[1]) <= 0 or number(station[2]) <= 0 or number(reserve[1]) < 0:
        return None
    for ctx in contexts:
        if ctx["kind"] != "table" or "1158-2" not in ctx["text"]:
            continue
        source = re.sub(r"\\[()]", "", norm(ctx["text"]))
        rows = [[cell.strip() for cell in line.split("|")] for line in source.splitlines() if "|" in line]
        header = next((row for row in rows if re.match(r"bộ cung cấp nguồn", row[0])), [])
        limits = next((row for row in rows if re.match(r"tổng dòng tiêu hao tối đ", row[0])), [])
        lengths = []
        for row in rows:
            label = re.search(rf"^chiều dài tối đa.*tiết diện\s*({NUMBER})\s*mm", row[0])
            if label and number(label[1]) == number(cable[1]):
                lengths = row
                break
        if len(header) != len(limits) or len(limits) != len(lengths):
            continue
        candidates = []
        for kind, limit, length in zip(header[1:], limits[1:], lengths[1:]):
            if kind not in {f"kiểu {supply[1]}", f"kỉểu {supply[1]}"}:
                continue
            if re.fullmatch(NUMBER, limit) and re.fullmatch(NUMBER, length) and number(limit) >= current:
                candidates.append((number(limit), number(length)))
        if not candidates:
            continue
        capacity = min(limit for limit, _ in candidates)
        lengths_at_capacity = {length for limit, length in candidates if limit == capacity}
        if len(lengths_at_capacity) == 1:
            distance = lengths_at_capacity.pop()
            choice = unique_option(options, lambda s: bool(m := re.fullmatch(rf"({NUMBER})\s*m", s)) and number(m[1]) == distance)
            if choice:
                return Answer("mbp_current_and_table", choice, f"{current} mA → {capacity} mA → {distance} m", ctx["key"])
    return None


def frame_length(text, options, contexts):
    payload = re.search(r"\bmang\s+(\d+)\s+byte\b", text)
    if not payload:
        return None
    mode = re.search(r"\bcan\s+(chuẩn|mở rộng)\b", text)
    can_length = mode and "từ sof" in text and "eof" in text and "chưa tính bit nhồi" in text
    profibus_scope = re.search(r"\ble\s*\(([a-z, ]+)\)", text) if "sd2" in text else None
    for ctx in contexts:
        source = norm(ctx["text"])
        if can_length and "cấu trúc khung dữ liệu ở can" in source:
            nums = re.search(r"số bit\s+(\d+)\s+(\d+)\s+hoặc\s+(\d+)\s+(\d+)\s+0\.{2,3}(\d+)\s+((?:\d+\s+){5})", source)
            if not nums or 8 * int(payload[1]) > int(nums[5]):
                continue
            arbitration = int(nums[2] if mode[1] == "chuẩn" else nums[3])
            bits = int(nums[1]) + arbitration + int(nums[4]) + 8 * int(payload[1]) + sum(map(int, nums[6].split()))
            rate = re.search(rf"({NUMBER})\s*({RATE_UNIT})\b", text)
            if re.search(r"mất bao lâu|thời gian", text):
                if not rate:
                    continue
                speed = number(rate[1]) * RATE_SCALE[re.sub(r"(?:bit/s|bps)$", "", rate[2])]
                if speed > 0:
                    return match_time(options, "can_frame_time", (Decimal(bits) / speed,), ctx["key"])
                continue
            choice = unique_option(options, lambda s: re.fullmatch(rf"{bits}(?:\s*bit)?", s))
            if choice:
                return Answer("can_frame_length", choice, f"{bits} bit", ctx["key"])
        if profibus_scope:
            defined = re.search(r"các ô\s+([a-zà, ]+)\s*\(nếu có\)\s+được coi là phần mang thông tin", source)
            fixed_size = re.search(r"trừ ô du, mỗi ô còn lại.{0,70}chiều dài (\d+) bit", source)
            if not defined or not fixed_size or int(fixed_size[1]) % 8:
                continue
            scope = set(re.findall(r"\b[a-z]+\b", profibus_scope[1]))
            fields = set(re.findall(r"\b[a-z]+\b", defined[1].replace(" và ", ", ")))
            if scope != fields or "du" not in scope:
                continue
            size = (len(scope) - 1) * (int(fixed_size[1]) // 8) + int(payload[1])
            choice = unique_option(options, lambda s: re.fullmatch(rf"{size}(?:\s*byte)?", s))
            if choice:
                return Answer("profibus_declared_length", choice, f"{size} byte", ctx["key"])
    return None


def link_rate_product(text, options):
    mode = re.search(r"tích tốc độ\s*[x×*]\s*chiều dài.{0,12}(nhỏ nhất|lớn nhất)", text)
    if not mode:
        return None
    pair = rf"({NUMBER})\s*([kmg])\s*(?:bit/s|bps)?\s*-\s*({NUMBER})\s*m\b"
    keys = [(number(rate) * RATE_SCALE[prefix], number(length)) for rate, prefix, length in re.findall(pair, text)]
    if len(keys) < 2 or len(set(keys)) != len(keys):
        return None
    products = [(rate * length, (rate, length)) for rate, length in keys]
    target = (min if mode[1] == "nhỏ nhất" else max)(value for value, _ in products)
    winner = [key for value, key in products if value == target]
    if len(winner) != 1:
        return None

    def matches(option):
        match = re.fullmatch(pair, option)
        return match and (number(match[1]) * RATE_SCALE[match[2]], number(match[3])) == winner[0]

    choice = unique_option(options, matches)
    return Answer("rate_distance_product", choice, f"{target:f} bit·m/s", "question") if choice else None


def solve_structured(question, options, contexts):
    text = norm(question)
    return (mbp_cable_length(text, options, contexts) or frame_length(text, options, contexts)
            or link_rate_product(text, options))
