"""Build and validate the source-annotated Vietnamese industrial RAG evaluation."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
from random import Random
import re
import unicodedata


LEGACY_TEMPLATES = {
    "propagation": "MCN-047",
    "life-cycle": "MCN-255",
    "shannon": "MCN-142",
    "eth-pad": "MCN-242",
    "asi-capacity": "MCN-225",
    "mbp-range": "MCN-009",
}


def lines(path):
    return [line.split("\t") for line in path.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]


def chapter(page):
    for number, last_page in enumerate((25, 116, 148, 252, 269), start=1):
        if page <= last_page:
            return number
    raise ValueError(f"PDF page {page} is out of chapter scope")


def canonical(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold()))


def number(value):
    return format(value, "f").removesuffix(".0").replace(".", ",")


def numerical_cases():
    cases = []

    def add(split, family, evidence, question, correct, distractors, calculation, asserted):
        assert correct == asserted, (family, correct, asserted)
        cases.append((split, family, "tinh_toan", evidence, question, correct, *distractors, calculation))

    for length, expected in ((380, "1,9"), (750, "3,75"), (1420, "7,1"), (2560, "12,8")):
        value = number(Decimal(length) / 200)
        stem = f"Theo xấp xỉ ở §2.1.2, tín hiệu đi một chiều dọc cáp dài {length} m mất bao nhiêu µs? Chỉ tính lan truyền."
        others = [number(Decimal(length) / 100), number(Decimal(length) / 300).split(",")[0], number(Decimal(length) / 20)]
        add("dev", "propagation", "propagation", stem, value + " µs", [v + " µs" for v in others],
            f"T_s = {length} / 200.000.000 s = {value} µs.", expected + " µs")

    for purchase, expected in ((42, 210), (76, 380), (128, 640), (196, 980)):
        value = purchase * 5
        stem = (f"Giả sử dự án có giá mua hệ thống điều khiển {purchase} triệu đồng và áp đúng tỷ trọng "
                "giá mua trong ví dụ §5.1.1 của sách. Tổng đầu tư theo kỳ phân tích của ví dụ là bao nhiêu?")
        add("dev", "life-cycle", "cost", stem, f"{value} triệu đồng",
            [f"{v} triệu đồng" for v in (purchase * 4, purchase * 6, purchase * 10)],
            f"Giá mua là 20% nên tổng là {purchase} / 0,2 = {value} triệu đồng.", f"{expected} triệu đồng")

    for h, states, expected in ((6, 4, 24), (9, 8, 54), (13, 16, 104), (17, 2, 34)):
        value = 2 * h * (states.bit_length() - 1)
        stem = f"Kênh không nhiễu có băng thông {h} kHz, dùng {states} mức trạng thái. Áp dụng Nyquist của sách, tốc độ bit tối đa là bao nhiêu?"
        add("holdout", "nyquist", "nyquist", stem, f"{value} kbit/s",
            [f"{v} kbit/s" for v in (value // 2, value + h, value * 2)],
            f"2 × {h} × log₂({states}) = {value} kbit/s.", f"{expected} kbit/s")

    for h, snr, expected in ((11, 3, 22), (7, 7, 21), (13, 15, 52), (19, 31, 95)):
        value = h * ((snr + 1).bit_length() - 1)
        stem = f"Kênh có băng thông {h} kHz và S/N tuyến tính bằng {snr}. Theo công thức Shannon ở §3.1, tốc độ bit tối đa là bao nhiêu?"
        add("holdout", "shannon", "shannon", stem, f"{value} kbit/s",
            [f"{v} kbit/s" for v in (value - h, value + h, value * 2)],
            f"{h} × log₂(1 + {snr}) = {value} kbit/s.", f"{expected} kbit/s")

    for gauge, delta, length, expected in ((28, "0.436", 75, "32,7"), (26, "0.280", 125, "35"),
                                          (24, "0.178", 150, "26,7"), (22, "0.106", 225, "23,85")):
        ohms = Decimal(delta) * length
        stem = f"Theo hàng ΔR của Bảng 3.1, một dây dẫn STP AWG {gauge} dài {length} m có điện trở bao nhiêu? Chỉ đếm một dây dẫn."
        add("holdout", "awg-resistance", "awg", stem, number(ohms.normalize()) + " Ω",
            [number(v.normalize()) + " Ω" for v in (ohms * 2, ohms / 2, ohms + 10)],
            f"ΔR từ bảng là {number(Decimal(delta))} Ω/m. Nhân {length} m được {number(ohms.normalize())} Ω.",
            expected + " Ω")

    for total, slot, expected in ((55, 6, 10), (85, 10, 9), (99, 16, 7)):
        value = -(-total // slot)
        stem = (f"Một trạm INTERBUS gửi {total} byte tham số với khe {slot} byte mỗi chu kỳ, luôn dùng tối đa khe "
                "và bỏ qua mọi phụ phí thêm. Theo cách chia mảnh của sách, cần ít nhất bao nhiêu chu kỳ?")
        add("holdout", "interbus-split", "interbus", stem, f"{value} chu kỳ",
            [f"{v} chu kỳ" for v in (value - 1, value + 1, value * 2)],
            f"Làm tròn {total}/{slot} lên thành {value}; chu kỳ cuối mang phần dôi.", f"{expected} chu kỳ")

    for payload, expected in ((17, 29), (34, 12), (43, 3)):
        value = 46 - payload
        stem = f"Phần dữ liệu thực trong khung IEEE 802.3 dài {payload} byte. Theo kích cỡ tối thiểu ô dữ liệu ở sách, cần thêm bao nhiêu byte PAD?"
        add("holdout", "eth-pad", "ethpad", stem, f"{value} byte",
            [f"{v} byte" for v in (64 - payload, value + 1, 46)],
            f"Ô dữ liệu ít nhất 46 byte, nên PAD = 46 − {payload} = {value} byte.", f"{expected} byte")

    for stations, expected in ((19, 76), (27, 108)):
        value = stations * 4
        stem = f"Mạng AS-i theo cấu hình sách có {stations} trạm tớ, dùng hết số thiết bị tối đa trên từng trạm. Tổng số thiết bị chấp hành/cảm biến là bao nhiêu?"
        add("holdout", "asi-capacity", "asi", stem, f"{value} thiết bị",
            [f"{v} thiết bị" for v in (stations * 3, stations * 2, 124)],
            f"Mỗi trạm tối đa 4 thiết bị, {stations} × 4 = {value}.", f"{expected} thiết bị")

    cable_limit = {"A": 1900, "B": 1200, "C": 400, "D": 200}
    for distance, expected in ((395, "C"), (1080, "B")):
        value = min((limit, kind) for kind, limit in cable_limit.items() if limit >= distance)[1]
        stem = (f"Một đoạn Foundation Fieldbus cần tổng chiều dài cáp {distance} m. Chỉ xét Bảng 4.9, "
                "chọn loại có giới hạn chiều dài thấp nhất mà vẫn đủ yêu cầu.")
        add("holdout", "ff-cable", "fftable", stem, f"Loại {value}",
            [f"Loại {v}" for v in cable_limit if v != value],
            f"Trong bốn giới hạn 1.900, 1.200, 400 và 200 m, giới hạn nhỏ nhất ≥ {distance} m là {cable_limit[value]} m.",
            f"Loại {expected}")

    for repeaters, expected in ((2, 5700), (3, 7600)):
        value = (repeaters + 1) * 1900
        stem = (f"Đoạn MBP của PROFIBUS dùng {repeaters} bộ lặp mắc nối tiếp theo mô hình §4.1. "
                "Giả sử mỗi đoạn đạt đúng chiều dài tối đa sách nêu và không có giới hạn bổ sung. Tổng chiều dài là bao nhiêu?")
        add("holdout", "mbp-range", "pa-range", stem, f"{value} m",
            [f"{v} m" for v in (value - 1900, value + 1900, 1900)],
            f"{repeaters} bộ lặp tạo {repeaters + 1} đoạn, × 1.900 m = {value} m.", f"{expected} m")
    return cases


def build(output, pdf, old_questions):
    evidence = {}
    for key, page, modality, location, fact in lines(output / "sources.tsv"):
        page = int(page)
        assert key not in evidence and 16 <= page <= 269
        evidence[key] = dict(id=key, pdf=page, printed=page - 15, modality=modality, location=location, fact=fact)

    rows = [(*row, None) for row in lines(output / "items.tsv")] + numerical_cases()
    old = {canonical(json.loads(line)["question"]) for line in old_questions.read_text(encoding="utf-8").splitlines()}
    counts = Counter(row[0] for row in rows)
    assert counts == {"dev": 40, "holdout": 120}, counts
    letters, seen, split_families, split_pages = {}, set(old), defaultdict(set), defaultdict(set)
    for split, count in counts.items():
        letters[split] = list("ABCD" * (count // 4))
        Random(f"gold-v2:{split}").shuffle(letters[split])
    pairs = []
    for i, (split, family, kind, source_ids, stem, answer, d1, d2, d3, calculation) in enumerate(rows, start=1):
        assert canonical(stem) not in seen, stem
        seen.add(canonical(stem))
        sources = [evidence[key] for key in source_ids.split(",")]
        pages = sorted({item["pdf"] for item in sources})
        split_pages[split].update(pages)
        split_families[split].add(family)
        alternatives = [d1, d2, d3]
        assert len({canonical(choice) for choice in [answer, *alternatives]}) == 4, stem
        qid = f"MCNX-{i:03}"
        letter = letters[split].pop()
        Random(qid).shuffle(alternatives)
        options = {k: answer if k == letter else alternatives.pop() for k in "ABCD"}
        q = dict(id=qid, question=stem, options=options)
        g = dict(id=qid, answer=letter, type=kind, split=split, family=family, chapter=chapter(sources[0]["pdf"]),
                 source="+".join(source_ids.split(",")), pdf_pages=pages, printed_pages=[page - 15 for page in pages],
                 evidence=sources, rationale=calculation or " ".join(item["fact"] for item in sources),
                 review_status="tu_doi_chieu")
        if calculation:
            g["calculation"] = calculation
            if family in LEGACY_TEMPLATES:
                g["legacy_template"] = LEGACY_TEMPLATES[family]
        pairs.append((q, g))
    assert not split_pages["dev"] & split_pages["holdout"]
    assert not split_families["dev"] & split_families["holdout"]
    shuffled = []
    for split in counts:
        split_pairs = [pair for pair in pairs if pair[1]["split"] == split]
        Random(f"input-v2:{split}").shuffle(split_pairs)
        shuffled.extend(split_pairs)
    for name, pos in (("questions.jsonl", 0), ("gold.jsonl", 1)):
        (output / name).write_text("".join(json.dumps(pair[pos], ensure_ascii=False) + "\n" for pair in shuffled), encoding="utf-8")

    summary = dict(
        version="2.1",
        pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
        questions_sha256=hashlib.sha256((output / "questions.jsonl").read_bytes()).hexdigest(),
        gold_sha256=hashlib.sha256((output / "gold.jsonl").read_bytes()).hexdigest(),
        split=counts,
        source_pages={split: sorted(pages) for split, pages in split_pages.items()},
        chapters=Counter(g["chapter"] for _, g in pairs), types=Counter(g["type"] for _, g in pairs),
        source_locators=len({item["id"] for _, g in pairs for item in g["evidence"]}),
        families=len({g["family"] for _, g in pairs}),
        multi_page=sum(len(g["pdf_pages"]) > 1 for _, g in pairs), calculations=len(numerical_cases()),
        legacy_template_variants=Counter(g["split"] for _, g in pairs if "legacy_template" in g),
        answer_balance={split: Counter(g["answer"] for _, g in pairs if g["split"] == split) for split in counts},
    )
    (output / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("eval/mang-cong-nghiep-v2"))
    parser.add_argument("--pdf", type=Path, default=Path(__file__).resolve().parents[1] / "docs/btc/Data-AI4I-Hackathon.pdf")
    parser.add_argument("--old-questions", type=Path, default=Path("eval/mang-cong-nghiep/questions.jsonl"))
    args = parser.parse_args()
    build(args.output, args.pdf, args.old_questions)
