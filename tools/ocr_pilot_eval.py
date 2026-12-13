"""Score page evidence against PDF checks and assemble paired RAG corpora."""

import argparse
from collections import Counter
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import unicodedata

from ocr_rag_ab import make_chunks, read_jsonl, table_rows


SKIP = {"header", "footer", "header_image", "footer_image", "number"}
VISUAL = {"image", "chart", "figure", "diagram"}


class TableHTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows = []
        self.cell = None
        self.pending = {}
        self.column = 0

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.rows.append([])
            self.column = 0
        elif tag in {"td", "th"} and self.rows:
            self.cell = []
            attributes = dict(attrs)
            self.width = max(1, int(attributes.get("colspan") or 1))
            self.height = max(1, int(attributes.get("rowspan") or 1))
        elif tag == "br" and self.cell is not None:
            self.cell.append(" ")

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def fill_pending(self):
        while (len(self.rows) - 1, self.column) in self.pending:
            self.rows[-1].append("")
            self.column += 1

    def handle_endtag(self, tag):
        if tag in {"td", "th"} and self.cell is not None:
            self.fill_pending()
            self.rows[-1].extend(["".join(self.cell).strip()] + [""] * (self.width - 1))
            for row in range(len(self.rows), len(self.rows) + self.height - 1):
                for column in range(self.column, self.column + self.width):
                    self.pending[row, column] = True
            self.column += self.width
            self.cell = None
        elif tag == "tr" and self.rows:
            self.fill_pending()


def grid(text):
    if re.search(r"<t[dh]\b", text, flags=re.I):
        parser = TableHTML()
        parser.feed(text)
        return parser.rows
    if "<nl>" in text:
        return table_rows(text)
    return [
        [c.strip() for c in row.strip().strip("|").split("|")]
        for row in text.splitlines() if row.strip().count("|") >= 2 and not re.fullmatch(r"[\s|:-]+", row)
    ]


def to_otsl(rows):
    return "".join("".join("<fcel>" + cell if cell else "<ecel>" for cell in row) + "<nl>" for row in rows)


def merge_page(page, reread=None):
    regions = {} if reread is None else {r["index"]: r for r in reread["regions"] if not r["truncated"]}
    text = []
    tables = []
    for i, block in enumerate(page["blocks"]):
        label = block["label"]
        if label in SKIP:
            continue
        content = block["text"].strip()
        region = regions.get(i)
        if region and (label in VISUAL or not content):
            candidate = region["text"].strip()
            if candidate and candidate.casefold() != "[không có nhãn]":
                content = candidate
        if label == "table":
            parsed = grid(content)
            if parsed:
                tables.append(dict(box=block["box"], text=to_otsl(parsed), loop=False))
            elif content:
                text.append(content)
        elif content:
            text.append(content)
    return dict(pdf=page["pdf"], printed=page["printed"], text="\n\n".join(text), tables=tables)


def compact(text):
    text = unicodedata.normalize("NFC", text).casefold()
    text = re.sub(r"\$+[^$]*\$+", lambda m: m[0].replace("~", ""), text)
    scripts = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
    text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+", lambda m: "^" + m[0].translate(scripts), text)
    text = text.translate(str.maketrans({"−": "-", "–": "-", "—": "-", "µ": "μ", "ₛ": "_s", "≤": "<=", "≥": ">="}))
    text = re.sub(r"\\(?:left|right|mathrm|text|mathbf|underline|,|;|!)", "", text)
    text = re.sub(r"\\(?:leq?|geq?)(?![a-z])", lambda m: "<=" if m[0][1] == "l" else ">=", text)
    text = text.replace(r"\omega", "ω").replace(r"\cdot", "*").replace(r"\times", "*").replace("×", "*")
    text = re.sub(r"\\[()[\]]|[{}$`]", "", text)
    return re.sub(r"\s+", "", text.replace(r"\n", " "))


def matches_page(check, page):
    kind = check["kind"]
    if kind == "text":
        text = compact(page["text"])
        return all(re.search(pattern, text) for pattern in check["patterns"])
    tables = [grid(t["text"]) for t in page["tables"]]
    # Some existing pages have a second transcription as Markdown in the body.
    table_runs = re.findall(r"(?m)(?:^[ \t]*\|[^\n]+\n?){2,}", page["text"])
    tables.extend(grid(block) for block in table_runs)
    if kind == "row":
        for table in tables:
            for row in table:
                cells = iter(compact(cell) for cell in row)
                if all(any(re.fullmatch(p, c) for c in cells) for p in check["cells"]):
                    return True
        return False
    if kind == "column":
        for table in tables:
            for header in table:
                for j, value in enumerate(header):
                    if not re.fullmatch(check["header"], compact(value)):
                        continue
                    if any(j < len(row) and re.search(check["row"], compact(row[0])) and re.fullmatch(check["value"], compact(row[j])) for row in table):
                        return True
        return False
    raise ValueError(f"Unknown check kind: {kind}")


def load_pages(folder):
    result = {}
    for path in sorted(folder.glob("p*.json")):
        page = json.loads(path.read_text())
        result[page["pdf"], page["dpi"]] = page
    return result


def process(args):
    baseline = {p["pdf"]: p for p in read_jsonl(args.baseline)}
    paddle = load_pages(args.paddle)
    qwen = load_pages(args.qwen) if args.qwen else {}
    paddle_visual = load_pages(args.paddle_visual) if args.paddle_visual else {}
    native = set(args.native_300)
    checks = read_jsonl(args.checks)
    args.output.mkdir(parents=True, exist_ok=True)
    alternatives = {"paddle_200": {}, "paddle_300": {}, "paddle_native": {}, "paddle_qwen": {}}
    for (number, dpi), page in paddle.items():
        alternatives[f"paddle_{dpi}"][number] = merge_page(page)
        if dpi == (300 if number in native else 200):
            alternatives["paddle_native"][number] = merge_page(page)
            if (number, dpi) in qwen:
                alternatives["paddle_qwen"][number] = merge_page(page, qwen[number, dpi])
    if paddle_visual:
        alternatives["paddle_visual"] = {**alternatives["paddle_native"], **{
            number: merge_page(page) for (number, _), page in paddle_visual.items()
        }}
    candidates = {"base": baseline, **alternatives}
    with (args.output / "fields.jsonl").open("w", encoding="utf-8") as out:
        for check in checks:
            page = check["pdf"]
            values = {name: matches_page(check, pages[page]) if page in pages else None for name, pages in candidates.items()}
            out.write(json.dumps(dict(**check, passes=values), ensure_ascii=False) + "\n")

    for name, pages in alternatives.items():
        if not pages:
            continue
        if name in {"paddle_native", "paddle_qwen", "paddle_visual"}:
            merged = {**baseline, **pages}
            with (args.output / f"{name}.jsonl").open("w", encoding="utf-8") as out:
                for number in sorted(merged):
                    out.write(json.dumps(merged[number], ensure_ascii=False) + "\n")
            print(name, "page replacements", len(pages), "total index chunks", len(make_chunks(merged.values())))
    for name, pages in candidates.items():
        counts = Counter((check["category"], matches_page(check, pages[check["pdf"]])) for check in checks if check["pdf"] in pages)
        print(name, dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--paddle", type=Path, required=True)
    parser.add_argument("--qwen", type=Path)
    parser.add_argument("--paddle-visual", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checks", type=Path, required=True)
    parser.add_argument("--native-300", type=int, nargs="*", default=())
    process(parser.parse_args())
