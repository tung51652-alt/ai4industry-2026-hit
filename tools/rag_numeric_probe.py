"""Evidence-bound calculations for industrial bus questions."""

from collections import defaultdict
from decimal import Decimal, localcontext
import re

from calc_rag_rules import (
    Answer, NUMBER, RATE_SCALE, RATE_UNIT, TIME_SCALE, TIME_UNIT,
    fold_vi, match_literal, match_time, mbp_cable_length, norm, number, stuff_bits, unique_option,
)

PAYLOAD = re.compile(
    r"(?<![\w.,+-])([0-9]{1,3})\s*byte\s+(?:dữ liệu(?: sử dụng| hữu ích)?|payload)\b"
    r"|\b(?:du|payload|(?:trường |phần )?dữ liệu)\s*(?:dài|là|=|gồm)\s*([0-9]{1,3})\s*byte\b"
)
OMIT = r"(?:bỏ qua|không (?:được )?tính(?: đến)?|chưa tính|loại trừ)"
STUFFING = r"(?:nhồi bit|bit nhồi|bit stuffing)"
CAN_GAP = r"(?:khoảng cách giữa (?:hai|2|các) khung|khoảng (?:nghỉ|cách) liên khung|interframe space|intermission)"
PARTIAL_FRAME = re.compile(
    r"\b(?:chỉ (?:tính|hỏi|xét|gồm)|riêng|phần cố định|ngoài dữ liệu|(?:ba|3) (?:trường|ô)|"
    r"(?:data|dữ liệu|ack|eof|crc|sof|fcs)\s*\+|"
    r"(?:data|ack|eof|crc|sof|fcs)\s*(?:,|và\b)\s*(?:data|ack|eof|crc|sof|fcs)\b|"
    r"(?:data|ack|eof|crc|sof|fcs)\s+(?:dài|chiếm|có)\s+bao nhiêu|"
    r"(?:số bit|độ dài|chiều dài)\s+(?:(?:của|phần|các)\s+)*(?:trường|ô)\b)"
)
FRAME_SIZE = re.compile(r"\b(?:tổng(?: cộng)? số (?:bit|byte|ký tự)|độ dài|chiều dài|dài bao nhiêu|bao nhiêu (?:bit|byte|ký tự))\b")
REQUESTED_UNIT = re.compile(r"\b(?:bao nhiêu|tổng(?: cộng)? số|tính theo)\s+(bit|byte|ký tự)\b")
CONTRADICTORY_OMISSION = re.compile(r"\b(?:không (?:được )?(?:bỏ qua|loại trừ)|(?:phải|cần) tính cả)\b")


def frame_payload(stem):
    matches = list(PAYLOAD.finditer(stem))
    if len(matches) != 1 or not FRAME_SIZE.search(stem) or CONTRADICTORY_OMISSION.search(stem):
        return None
    match = matches[0]
    # A scope note immediately after the payload can define what the payload excludes.
    suffix = re.sub(
        r"^\s*\((?:không tính|chưa tính) (?:địa chỉ|mã hàm|kiểm lỗi)[^)]*\)", "", stem[match.end():],
    )
    scope = stem[:match.end()] + suffix
    if PARTIAL_FRAME.search(scope) or re.search(r"\b(?:thời gian truyền|mất bao lâu|tốc độ truyền|so với|chênh lệch)\b", scope):
        return None
    return int(match[1] or match[2]), scope


def frame_choice(options, operation, parts, sources):
    patterns = []
    for label, length, unit in parts:
        amount = rf"0*{length}\s*{unit}"
        patterns.append(rf"(?:{label}\s*:\s*{amount}|{amount}(?:\s*\({label}\))?)" if label else amount)
    pattern = r"\s*(?:,|;|/|và)\s*".join(patterns)
    choice = unique_option(options, lambda text: re.fullmatch(pattern, " ".join(text.split())))
    if choice:
        value = "; ".join(f"{label.upper()}: {length} {unit}" if label else f"{length} {unit}"
                          for label, length, unit in parts)
        return Answer(operation, choice, value, ", ".join(dict.fromkeys(sources)))
    return None


def modbus_frame_size(stem, options, sources):
    if "modbus" not in stem or "khung" not in stem or re.search(r"modbus plus|tcp|mbap", stem):
        return None
    modes = list(dict.fromkeys(re.findall(r"\b(?:ascii|rtu)\b", stem)))
    payload = frame_payload(stem)
    if not modes or payload is None:
        return None
    size, scope = payload
    if re.search(r"\b(?:tính cả|bao gồm|kể cả)\s+(?:khoảng|thời gian rỗi)", scope):
        return None
    # RTU measures transmitted bytes. The silent interval is a boundary, not a field.
    scope = re.sub(rf"\b{OMIT}\s+(?:khoảng (?:trống )?yên lặng|khoảng lặng|thời gian rỗi)\b", "", scope)
    if re.search(rf"\b{OMIT}\b", scope):
        return None
    if re.search(r"(?:mã lrc|mã crc|trường dữ liệu|mã hàm|địa chỉ)\s+(?:dài|chiếm|có)\s+bao nhiêu", scope):
        return None
    lengths = {"ascii": (9 + 2 * size, "ký tự"), "rtu": (4 + size, "byte")}
    units = {lengths[mode][1] for mode in modes}
    if set(REQUESTED_UNIT.findall(scope)) - units:
        return None
    for mode, unit in re.findall(r"\b(ascii|rtu)\s*\((?:tính )?theo\s+(bit|byte|ký tự)\)", scope):
        if unit != lengths[mode][1]:
            return None
    evidence = {}
    for key, text in sources:
        if "modbus" not in text:
            continue
        ascii_fields = (
            re.search(r"mỗi byte.{0,70}(?:hai|2) ký tự ascii\b", text)
            and re.search(r"1 ký tự 2 ký tự 2 ký tự n ký tự 2 ký tự 2 ký tự cr\s*\+\s*lf h[ìi]nh 4\.17", text)
        )
        if "ascii" in text and (ascii_fields or re.search(r"\b9\s*\+\s*2\s*[kn]\s+ký tự\b", text)):
            evidence.setdefault("ascii", key)
        if "rtu" in text and (
            re.search(r"\b4\s*\+\s*[kn]\s+byte\b", text)
            or re.search(r"8 bit\s+8 bit\s+n\s*[x×]\s*8 bit\s+16 bit.{0,50}h[ìi]nh 4\.18", text)
        ):
            evidence.setdefault("rtu", key)
    if any(mode not in evidence for mode in modes):
        return None
    return frame_choice(options, "modbus_frame_size", [(mode, *lengths[mode]) for mode in modes],
                        [evidence[mode] for mode in modes])


def profibus_sd2_uart_bits(stem, options, sources):
    if not all(term in stem for term in ("profibus", "sd2", "uart")):
        return None
    payload = frame_payload(stem)
    if payload is None:
        return None
    size, scope = payload
    if (not 1 <= size <= 246 or set(REQUESTED_UNIT.findall(scope)) - {"bit"}
            or re.search(r"\b(?:sd1|sd3|sd4|chỉ truyền)\b|\ble\s*=", scope)):
        return None
    if any(bits != "11" for bits in re.findall(r"\buart\s*(?:dài\s*)?(\d+)\s*-?\s*bit\b", scope)):
        return None
    omit_idle = rf"\b{OMIT}\s+(?:thời gian rỗi|khoảng rỗi)(?:\s+33\s*bit|(?!\s+\d))\b"
    remainder, omissions = re.subn(omit_idle, "", scope)
    if not omissions or re.search(rf"\b{OMIT}\b|thời gian rỗi|khoảng rỗi|\b33\s*bit\b", remainder):
        return None
    fields = (
        r"sd2(?:\(68h\))?\s*\|\s*le\s*\|\s*ler\s*\|\s*sd2(?:\(68h\))?"
        r"\s*\|\s*da\s*\|\s*sa\s*\|\s*fc\s*\|\s*du\s*\|\s*fcs\s*\|\s*ed\b"
    )
    frame = uart = None
    for key, text in sources:
        if "sd2" in text and (
            re.search(r"\bsd2\b.{0,120}\b9\s*byte(?: phần)? cố định\b", text)
            or re.search(fields, text) and re.search(r"trừ du.{0,35}8\s*bit\s*\(1 byte\)", text)
        ):
            frame = key
        if ("profibus" in text or re.search(r"h[ìi]nh 4\.4\b", text)) and re.search(
            r"\bmỗi byte.{0,110}(?:ký tự )?uart(?: dài)?\s*11\s*bit\b", text
        ):
            uart = key
    if frame is None or uart is None:
        return None
    return frame_choice(options, "profibus_sd2_uart_bits", [("", (9 + size) * 11, "bit")], [frame, uart])


def can_frame_bits(stem, options, sources):
    if not re.search(r"\bcan\b", stem) or not re.search(r"\bkhung (?:dữ liệu|can)\b|\btừ sof (?:đến|tới) eof\b", stem):
        return None
    payload = frame_payload(stem)
    if payload is None:
        return None
    size, scope = payload
    if (size > 8 or set(REQUESTED_UNIT.findall(scope)) - {"bit"}
            or re.search(r"can[ -]?fd|khung (?:yêu cầu|lỗi|quá tải)", scope)):
        return None
    if re.search(r"\btừ (?!sof (?:đến|tới) eof\b)(?:trường )?\w+ (?:đến|tới) (?:trường )?(?:eof|ack|crc)\b", scope):
        return None
    join = r"\s*(?:,|và(?: cả)?)\s+"
    exclude = rf"\b{OMIT}\s+(?:{STUFFING}{join}{CAN_GAP}|{CAN_GAP}{join}{STUFFING}|{STUFFING}|{CAN_GAP})\b"
    exclusions = re.findall(exclude, scope)
    rest = re.sub(exclude, "", scope)
    if (not any(re.search(STUFFING, item) for item in exclusions) or not any(re.search(CAN_GAP, item) for item in exclusions)
            or re.search(rf"{STUFFING}|{CAN_GAP}|\b{OMIT}\b", rest)):
        return None
    modes = list(dict.fromkeys(re.findall(r"\b(?:khung(?: dữ liệu)?(?: can)?|can)\s+(chuẩn|mở rộng)\b", stem)))
    if len(modes) == 1:
        pair = re.search(r"\b(chuẩn|mở rộng)\s*(?:và|/)\s*(chuẩn|mở rộng)\b", stem)
        if pair:
            modes = list(dict.fromkeys(pair.groups()))
    if not modes:
        return None
    overheads = {"chuẩn": 44, "mở rộng": 64}
    evidence = {}
    for key, text in sources:
        if not re.search(r"khung dữ liệu(?: ở)? can\b", text):
            continue
        raw_fields = re.search(r"\bsố bit\s+1 12 hoặc 32 6 0\.{2,3}64 15 1 1 1 7\b", text)
        for mode in modes:
            if raw_fields or re.search(rf"khung {mode}\s*=\s*{overheads[mode]}\s*bit\b", text):
                evidence.setdefault(mode, key)
    if any(mode not in evidence for mode in modes):
        return None
    return frame_choice(options, "can_frame_bits", [(mode, overheads[mode] + 8 * size, "bit") for mode in modes],
                        [evidence[mode] for mode in modes])


def by_source_page(contexts):
    pages = defaultdict(list)
    for context in contexts:
        pages[context["pdf"]].append(context)
    return pages.values()


def profibus_speed(stem, options, pages):
    if not all(term in stem for term in ("profibus", "stp", "loại a", "rs-485", "đoạn")):
        return None
    if re.search(r"bộ lặp|nhiều đoạn|ngoại trừ|không\s+(?:được\s+)?(?:giữ|dùng|theo)", stem):
        return None
    if not re.search(r"tốc độ\s+(?:truyền\s+)?(?:cao nhất|lớn nhất|tối đa)", stem):
        return None
    if not re.search(r"(?:giữ|dùng|theo)\s+(?:cấu trúc\s+)?(?:đường trục\s*/\s*đường nhánh|trunk-line\s*/\s*drop-line)", stem):
        return None
    distance = re.search(rf"\b(?:dài|chiều dài)\s+({NUMBER})\s*(km|m)\b", stem)
    if not distance:
        return None
    if re.fullmatch(r"\d{1,3}\.\d{3}", distance[1]):
        return None  # A dotted value in a Vietnamese stem can be a thousands separator.
    meters = number(distance[1]) * (1000 if distance[2] == "km" else 1)
    pattern = re.compile(rf"^({NUMBER})\s*([kmg])(?:bit/s|bps)$")
    rates = {}
    for letter, option in options.items():
        match = pattern.fullmatch(norm(option).strip())
        if not match:
            return None
        value = match[1]
        if match[2] == "k" and re.fullmatch(r"\d{1,3}(?:\.\d{3})+", value):
            value = value.replace(".", "")
        rates[letter] = number(value) * RATE_SCALE[match[2]]
    if len(set(rates.values())) != len(options):
        return None
    for chunks in pages:
        source = " ".join(norm(c["text"]) for c in chunks)
        threshold = re.search(rf"từ\s+({NUMBER})\s*([kmg])bit/s\s+trở lên\s+yêu cầu\s+cấu trúc\s+daisy-chain", source)
        if not threshold:
            continue
        cutoff = number(threshold[1]) * RATE_SCALE[threshold[2]]
        for chunk in chunks:
            rendered = norm(chunk["text"])
            if chunk["kind"] != "table" or "bảng 4.1" not in rendered or "profibus" not in rendered:
                continue
            rows = [line.split("|")[1:] for line in rendered.splitlines() if "|" in line]
            if len(rows) != 2 or len(rows[0]) != len(rows[1]):
                continue
            limits = {}
            for values, length in zip(*rows, strict=True):
                values = [cell.strip() for cell in values.split("/")]
                length = length.strip()
                if not re.fullmatch(NUMBER, length) or not all(re.fullmatch(NUMBER, x) for x in values):
                    break
                limits.update({number(x) * 1000: number(length) for x in values})
            if not set(rates.values()) <= limits.keys():
                continue
            eligible = [letter for letter, speed in rates.items() if speed < cutoff and meters <= limits[speed]]
            if eligible:
                winner = max(eligible, key=rates.__getitem__)
                basis = ", ".join(c["key"] for c in chunks)
                return Answer("profibus_trunk_speed", winner, f"{rates[winner] / 1000:f} kbit/s", basis)
    return None


def interbus_wire_bits(stem, options, pages):
    if "interbus" not in stem or not re.search(r"lớp vật lý|lớp 1\b", stem):
        return None
    if not re.search(r"bao nhiêu|số bit|tổng.*\bbit\b", stem) or re.search(r"không tính|bỏ qua|chỉ tính phần", stem):
        return None
    size = re.search(r"\b(\d+)\s*byte\s+(?:dữ liệu sử dụng|dữ liệu hữu ích|payload)\b", stem)
    if not size:
        return None
    for chunks in pages:
        source = " ".join(norm(c["text"]) for c in chunks)
        if "interbus" not in source or "loopback" not in source:
            continue
        header = re.search(r"(\d+)\s*bit,?\s*gọi là từ loopback", source)
        trailer = re.search(r"(\d+)\s*bit thông tin kiểm lỗi khung fcs", source)
        unit = re.search(r"ký tự\s+(\d+)\s*bit.{0,90}mỗi ký tự được bổ sung\s+(\d+)\s*bit", source)
        capacity = re.search(r"cntr\s+\d+\s*byte\s+(\d+)\s*-\s*(\d+)\s*byte", source)
        if not all((header, trailer, unit, capacity)) or int(unit[1]) != 8:
            continue
        if not int(capacity[1]) <= int(size[1]) <= int(capacity[2]):
            continue
        overhead = int(header[1]) + int(trailer[1])
        if overhead % 8 != 0:
            continue
        bits = (int(size[1]) + overhead // 8) * (int(unit[1]) + int(unit[2]))
        winner = unique_option(options, lambda option: re.fullmatch(rf"{bits}\s*bit", option))
        if winner:
            basis = ", ".join(c["key"] for c in chunks)
            return Answer("interbus_wire_bits", winner, f"{bits} bit", basis)
    return None


def modbus_ascii_lrc(stem, options, contexts):
    if not all(term in stem for term in ("ascii", "lrc", "bù hai")) or re.search(r"\bxor\b|bù một|rtu", stem):
        return None
    if not re.search(r"(?:mã|giá trị) lrc\s+(?:là\s+)?(?:bao nhiêu|bằng)", stem):
        return None
    byte = r"(?:0x[0-9a-f]{2}|[0-9a-f]{2}h)"
    fields = re.search(
        rf"\bđịa chỉ\s+({byte})\s*,\s*mã hàm\s+({byte})\s*(?:,\s*|và\s+)dữ liệu\s+"
        rf"({byte}(?:[ ,;]+{byte})*)(?=\s*[.?]|\s*$)",
        stem,
    )
    if not fields:
        return None
    source = next((c for c in contexts if re.search(r"lrc.{0,55}8\s*bit", norm(c["text"]))
                   and "phần bù hai" in norm(c["text"])), None)
    if not source:
        return None
    values = [int(value.removeprefix("0x").removesuffix("h"), 16)
              for value in (fields[1], fields[2], *re.findall(byte, fields[3]))]
    hex_value = f"{(-sum(values)) % 256:02x}"
    choice = unique_option(options, lambda text: text in {hex_value, f"0x{hex_value}", f"{hex_value}h"})
    return Answer("modbus_ascii_lrc", choice, f"{hex_value.upper()} hex", source["key"]) if choice else None


def textbook_bit_stuffing(stem, options, contexts):
    if "nhồi bit" not in stem or "giáo trình" not in stem or not re.search(r"gửi đi|truyền đi", stem):
        return None
    if re.search(r"bên nhận|nhận được|bỏ nhồi|hai loại bit|cả (?:bit )?0 (?:và|lẫn) (?:bit )?1", stem):
        return None
    limit = re.search(r"\bn\s*=\s*([2-8])\b", stem)
    payload = re.search(r"\(([01]{3,256})\)|\bdãy(?:\s+bit|\s+nguồn)*\s+([01]{3,256})\b", stem)
    if not limit or not payload:
        return None
    count = re.search(r"\bgồm\s+(\d{1,3})\s+bit\s+([01])\s+liên tiếp", stem)
    bits = payload[1] or payload[2]
    if count and (int(count[1]) != len(bits) or bits != count[2] * len(bits)):
        return None
    rule = re.compile(r"n\s+bits? 1 đứng liền nhau.{0,75}thêm một bit 0")
    source = next((c for c in contexts if rule.search(norm(c["text"]))), None)
    if not source:
        return None
    return match_literal(options, "textbook_ones_stuffing", stuff_bits(bits, int(limit[1]), True), source["key"])


def asi_io_channels(stem, options, contexts):
    if "as-i" not in stem or not re.search(r"bao nhiêu kênh vào.*bao nhiêu kênh ra", stem):
        return None
    if re.search(r"địa chỉ mở rộng|as-i[ -]+[23]\.\d|chỉ dùng|mỗi hai trạm|không dùng", stem):
        return None
    count = re.search(r"\b(\d{1,2})\s+trạm tớ\b", stem)
    per_station = re.search(r"mỗi trạm (?:tớ )?dùng đủ\s+(\d+)\s+thiết bị", stem)
    if not count or not per_station:
        return None
    for context in contexts:
        text = " ".join(norm(context["text"]).split())
        max_io = re.search(
            r"số trạm t[ớố] tối [đd]a.{0,30}là (\d+), tương ứng với tối đa (\d+) thiết bị "
            r"\(mỗi trạm t[ớố] ghép (?:nối|nổi) được tối [đd]a (\d+) thiết bị\)",
            text,
        )
        if not max_io or "truyền hai chiều" not in text:
            continue
        stations, channels, devices = map(int, max_io.groups())
        if channels != stations * devices or not 1 <= int(count[1]) <= stations or int(per_station[1]) != devices:
            continue
        total = int(count[1]) * devices
        choice = unique_option(
            options, lambda text: re.fullmatch(rf"{total}\s+kênh vào(?: số)?\s+và\s+{total}\s+kênh ra(?: số)?", text)
        )
        if choice:
            return Answer("asi_bidirectional_channels", choice, f"{total} vào và {total} ra", context["key"])
    return None


def signal_propagation_ratio(stem, options, contexts):
    """Solve Ts / Tb = (l * sqrt(eps) / c) / (1 / v) when grounded in textbook velocity/propagation context."""
    if not re.search(r"t[ỷỉ]\s*số", stem) or not re.search(r"\bts\b", stem) or not re.search(r"\btb\b", stem):
        return None
    eps_m = re.search(r"(?:ε|epsilon)\s*=\s*(\d+(?:[.,]\d+)?)", stem)
    len_m = re.search(r"(?:\bl\s*=\s*|chiều dài\s*(?:l\s*=\s*)?)(\d+(?:[.,]\d+)?)\s*(k?m)\b", stem)
    rate_m = re.search(rf"({NUMBER})\s*({RATE_UNIT})\b", stem)
    if not (eps_m and len_m and rate_m):
        return None
    source = next(
        (c for c in contexts if re.search(r"lan truyền|vận tốc lan truyền|polyethylen|200\.?000|2\s*[×x·.]\s*10\^?8|3\s*[×x·.]\s*10\^?8", norm(c["text"]))),
        None,
    )
    if not source:
        return None
    eps = float(number(eps_m[1]))
    meters = float(number(len_m[1])) * (1000.0 if len_m[2] == "km" else 1.0)
    prefix = re.sub(r"(?:bit/s|bps)$", "", rate_m[2])
    bps = float(number(rate_m[1]) * RATE_SCALE[prefix])
    if eps <= 0 or meters <= 0 or bps <= 0:
        return None
    vp_exact = 3e8 / (eps ** 0.5)
    # Textbook rounds Polyethylen (eps=2.3) velocity to 2e8 m/s (200,000 km/s)
    ratios = [meters / vp_exact * bps]
    if abs(eps - 2.3) < 0.05:
        ratios.append(meters / 2e8 * bps)

    def matches(opt_text):
        m = re.match(rf"^\s*({NUMBER})\b", opt_text)
        if not m:
            return False
        val = float(number(m[1]))
        return any(abs(val - r) <= max(0.03, 0.03 * r) for r in ratios)

    choice = unique_option(options, matches)
    if choice:
        return Answer("signal_propagation_ratio", choice, f"{ratios[-1]:.3g}", source["key"])
    return None


MBP_CARD_TABLE = {
    ("i", Decimal("0.8")): [(110, 900)],
    ("i", Decimal("1.5")): [(110, 1000)],
    ("ii", Decimal("0.8")): [(110, 900)],
    ("ii", Decimal("1.5")): [(110, 1500)],
    ("iii", Decimal("0.8")): [(250, 400)],
    ("iii", Decimal("1.5")): [(250, 500)],
    ("iv", Decimal("0.8")): [(110, 1900), (250, 1300), (500, 650)],
    ("iv", Decimal("1.5")): [(110, 1900), (250, 1900), (500, 1900)],
}


def mbp_card_fde(stem, options, contexts):
    ftext = fold_vi(stem)
    if not re.search(r"\bmbp\b|iec\s+1158-2", ftext) or "chieu dai" not in ftext:
        return None
    station = re.search(
        rf"\b(\d+)\s+(?:tram|thiet bi truong)\b.{{0,45}}\bmoi (?:tram|thiet bi)"
        rf"(?: tieu thu| tieu hao)?\s*({NUMBER})\s*ma\b",
        ftext,
    )
    cable = re.search(rf"\b(?:cap|tiet dien)\s*(?:tiet dien\s*)?({NUMBER})\s*mm", ftext)
    supply = re.search(r"\bkieu\s+(iv|iii|ii|i)\b", ftext)
    if not (station and cable and supply):
        return None
    res_q = re.search(rf"({NUMBER})\s*ma\s*(?:cho|du tru cho)\s*(?:thiet bi ngat loi\s+)?fde\b", ftext)
    has_card = any("bảng 2.7" in norm(c["text"]) or "card:mbp:cable-length" in c["key"] for c in contexts)
    fde_ctx = any("9 ma" in fold_vi(c["text"]) and "fde" in fold_vi(c["text"]) for c in contexts)
    if not (has_card and (res_q or ("fde" in ftext and fde_ctx))):
        return None
    fde = number(res_q[1]) if res_q else Decimal(9)
    curr = int(station[1]) * number(station[2]) + fde
    rows = MBP_CARD_TABLE.get((supply[1], number(cable[1])), [])
    valid = [(lim, dist) for lim, dist in rows if lim >= curr]
    if not valid:
        return None
    dist = min(valid, key=lambda x: x[0])[1]
    choice = unique_option(
        options,
        lambda s: bool(m := re.fullmatch(rf"({NUMBER})\s*m", s)) and number(m[1]) == Decimal(dist),
    )
    return Answer("mbp_card_fde", choice, f"{curr} mA -> {dist} m", "card:mbp:cable-length") if choice else None


def encoding_4b5b(stem, options, contexts):
    ftext = fold_vi(stem)
    if "4b5b" not in ftext or re.search(r"giai ma|nguoc", ftext):
        return None
    match = re.search(r"\b(\d+)\s*bit\b", ftext)
    has_4b5b = any(
        "4b5b" in fold_vi(c["text"]) and ("5 bit" in fold_vi(c["text"]) or "16 trong 32" in fold_vi(c["text"]))
        for c in contexts
    )
    if not (match and has_4b5b):
        return None
    in_bits = int(match[1])
    if in_bits <= 0 or in_bits % 4 != 0:
        return None
    out_bits = (in_bits // 4) * 5
    choice = unique_option(options, lambda s: bool(mm := re.fullmatch(r"(\d+)\s*bit", s)) and int(mm[1]) == out_bits)
    return Answer("encoding_4b5b", choice, f"{in_bits} -> {out_bits} bit", "4B5B") if choice else None


def hdlc_frame_time(stem, options, contexts):
    ftext = fold_vi(stem)
    if "hdlc" not in ftext or not re.search(r"thoi gian|mat bao lau", ftext):
        return None
    if not re.search(r"bo qua nhoi bit|khong tinh.*nhoi bit", ftext):
        return None
    addr_m = re.search(r"dia chi\s*(\d+)\s*bit", ftext)
    fcs_m = re.search(r"fcs\s*(\d+)\s*bit", ftext)
    data_b = re.search(r"du lieu\s*(\d+)\s*byte", ftext)
    data_bit = re.search(r"du lieu\s*(\d+)\s*bit", ftext)
    ctrl_m = re.search(r"dieu khien\s*(\d+)\s*bit", ftext)
    rate_m = re.search(rf"({NUMBER})\s*({RATE_UNIT})\b", stem)
    hz_m = re.search(rf"({NUMBER})\s*([kmg]?)hz\b", ftext)
    has_hdlc = any("hdlc" in fold_vi(c["text"]) and re.search(r"flag|co|fcs", fold_vi(c["text"])) for c in contexts)
    if not (has_hdlc and addr_m and fcs_m and (data_b or data_bit)
            and (rate_m or (hz_m and re.search(r"mot bit moi nhip|1 bit moi nhip", ftext)))):
        return None
    flags_bits = 16 if re.search(r"hai co|2 co|ca hai co", ftext) else (8 if re.search(r"mot co|1 co", ftext) else 16)
    ctrl_bits = int(ctrl_m[1]) if ctrl_m else 8
    payload_bits = int(data_b[1]) * 8 if data_b else int(data_bit[1])
    total_bits = flags_bits + int(addr_m[1]) + ctrl_bits + payload_bits + int(fcs_m[1])
    with localcontext() as lctx:
        lctx.prec = 40
        if rate_m:
            prefix = re.sub(r"(?:bit/s|bps)$", "", rate_m[2])
            bps = number(rate_m[1]) * RATE_SCALE[prefix]
        else:
            bps = number(hz_m[1]) * RATE_SCALE[hz_m[2]]
        if bps <= 0:
            return None
        return match_time(options, "hdlc_frame_time", (Decimal(total_bits) / bps,), "HDLC")


def modbus_rtu_silence(stem, options, contexts):
    ftext = fold_vi(stem)
    if "modbus" not in ftext or "rtu" not in ftext or not re.search(r"3[.,]5|1[.,]5", ftext):
        return None
    mult_m = re.search(r"\b(3[.,]5|1[.,]5)\s*(?:thoi gian ky tu|ky tu)", ftext)
    rate_m = re.search(rf"({NUMBER})\s*({RATE_UNIT})\b", stem)
    has_rtu = any("rtu" in fold_vi(c["text"]) and re.search(r"3[.,]5|1[.,]5", fold_vi(c["text"])) for c in contexts)
    if not (mult_m and rate_m and has_rtu):
        return None
    bits_m = re.search(r"(\d+)\s*bit(?:\s*/\s*ky tu|\s+moi ky tu)?", ftext)
    with localcontext() as lctx:
        lctx.prec = 40
        prefix = re.sub(r"(?:bit/s|bps)$", "", rate_m[2])
        bps = number(rate_m[1]) * RATE_SCALE[prefix]
        bpc = Decimal(bits_m[1]) if bits_m and 8 <= int(bits_m[1]) <= 12 else Decimal(11)
        if bps <= 0 or bps > 19200:
            return None
        sec = number(mult_m[1]) * bpc / bps

        def matches(text):
            m = re.fullmatch(rf"({NUMBER})\s*({TIME_UNIT})", text)
            if not m:
                return False
            val = number(m[1]) * TIME_SCALE[m[2]]
            return abs(val - sec) <= max(Decimal("1e-5"), Decimal("0.015") * sec)

        choice = unique_option(options, matches)
        return Answer("modbus_rtu_silence", choice, f"{sec:.6f} s", "Modbus RTU") if choice else None


FRAME_SOLVERS = {"modbus": modbus_frame_size, "profibus": profibus_sd2_uart_bits, "can": can_frame_bits}


def solve_exam_numeric(question, contexts):
    if question["question_type"] != "single_choice":
        return None
    stem, options = norm(question["question"]), question["options"]
    protocols = set(re.findall(r"\b(?:modbus|profibus|can)\b", stem))
    if len(protocols) == 1:
        sources = [(context["key"], " ".join(norm(context["text"]).split())) for context in contexts]
        frame = FRAME_SOLVERS[protocols.pop()](stem, options, sources)
        if frame:
            return frame
    pages = by_source_page(contexts)
    return (
        signal_propagation_ratio(stem, options, contexts)
        or textbook_bit_stuffing(stem, options, contexts)
        or modbus_ascii_lrc(stem, options, contexts)
        or asi_io_channels(stem, options, contexts)
        or profibus_speed(stem, options, pages)
        or interbus_wire_bits(stem, options, pages)
        or mbp_cable_length(stem, options, contexts)
        or mbp_card_fde(stem, options, contexts)
        or encoding_4b5b(stem, options, contexts)
        or hdlc_frame_time(stem, options, contexts)
        or modbus_rtu_silence(stem, options, contexts)
    )
