"""Compare Vietnamese Tesseract weights on synthetic exam screenshots."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from PIL import Image, ImageDraw, ImageFont
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "thi/app"))
from server import parse_item
from image_ocr import recognize
from io import BytesIO


def rows(path):
    return [json.loads(line) for line in (ROOT / "eval" / path).read_text().splitlines()]


def cases():
    base = "question-bank-v1-1/validation/"
    gold = {q["id"]: q["correct_answers"] for q in rows(base + "gold.jsonl")}
    for q in rows(base + "input.jsonl"):
        cue = {"single_choice": "Chọn một đáp án.", "multiple_choice": "Chọn nhiều đáp án.",
               "true_false": "Đúng hay sai?"}[q["question_type"]]
        text = cue + " " + q["question"] + "".join(f"\n{k}. {v}" for k, v in q["options"].items())
        yield q["id"], text, q["question_type"], gold[q["id"]]
    for q in rows("btc-sample-10/raw_cases.jsonl"):
        yield q["id"], q["raw_text"], q["expected_type"], q["correct_answers"]


def render(text, size):
    font = ImageFont.truetype(subprocess.check_output(["fc-match", "-f", "%{file}", "Arial"], text=True), size)
    lines = []
    for paragraph in text.splitlines():
        line = ""
        for word in paragraph.split():
            if font.getlength(line + " " + word) > 740:
                lines.append(line)
                line = ""
            line = (line + " " + word).strip()
        lines.append(line)
    image = Image.new("L", (780, 40 + (size + 10)*len(lines)), 255)
    draw = ImageDraw.Draw(image)
    for i, line in enumerate(lines):
        draw.text((20, 15+i*(size+10)), line, font=font, fill=20)
    return image


if __name__ == "__main__":
    for i, (qid, text, kind, answers) in enumerate(cases()):
        image = render(text, (16, 20, 24)[i % 3])
        png = BytesIO()
        image.save(png, format="PNG")
        cache = {}
        for folder in sys.argv[1:]:
            os.environ["TESSDATA_PREFIX"] = str(Path(folder).resolve())
            start = time.monotonic()
            out = recognize(png.getvalue(), "image/png")
            elapsed = time.monotonic()-start
            try:
                valid = parse_item({"text": out})["question_type"] == kind
            except ValueError:
                valid = False
            ref, hyp = (" ".join(s.split()) for s in (text, out))
            row = dict(id=qid, model=folder, ms=round(1000*elapsed), valid=valid,
                       errors=Levenshtein.distance(ref,hyp), chars=len(ref))
            if os.getenv("HIT_SCORE") == "1":
                import requests
                if out not in cache:
                    cache[out] = requests.post("http://127.0.0.1:18765/api/answer",
                                               json={"text": out}, timeout=90).json()
                result = cache[out]
                row["correct"] = sorted(result.get("answers", [])) == sorted(answers)
                row["rag_ms"] = result.get("rag_ms")
            print(json.dumps(row), flush=True)
