"""Serve the keyboard-first exam UI and its local JSON API."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import re
import signal
import sys
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

HERE = Path(__file__).resolve().parent
THI_DIR = HERE.parent if HERE.name == "app" and (HERE.parent / "compose.yaml").is_file() else HERE
ROOT = THI_DIR.parent
WEB = HERE / "web"
if (ROOT / "tools").is_dir():
    sys.path.insert(0, str(ROOT / "tools"))
FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/hit-logo.png": ("hit-logo.png", "image/png"),
}
FORMATS = {"single_choice": "ABCD", "multiple_choice": "ABCD", "true_false": "AB"}
OPTION_LINE = re.compile(r"^[ \t]*([A-Da-d])(?:[ \t]*[.):–-][ \t]*|[ \t]+(?=\S))", re.MULTILINE)
OPTION_INLINE = re.compile(r"(?<!\S)([A-Da-d])[ \t]*[.):–-][ \t]*")
MULTIPLE_CUE = re.compile(
    r"\b(?:(?:choj?n|danh dau|tick|liet ke)\s+(?:ra\s+)?(?:ta{1,2}t[sf]?\s+ca[r]?|nhie{1,2}u)\b"
    r"|(?:choj?n|danh dau)\s+(?:dung\s+)?(?:[23]|hai|ba)\s+(?:dap an|phuong an|phat bieu|nhan dinh|trong)\b"
    r"|(?:co the|duoc phep) chon nhieu\b|nhieu dap an dung\b|select all(?: that apply)?\b)"
)
SINGLE_CUE = re.compile(r"\b(?:chon|danh dau)\s+(?:(?:dung|duy nhat|chinh xac)\s+)?(?:mot|1)\s+(?:dap an|phuong an|phat bieu)\b")
TRUE_FALSE_CUE = re.compile(r"\b(?:dung\s*(?:/|hay|hoac)\s*sai|sai\s*(?:/|hay|hoac)\s*dung|co dung khong|true\s*(?:/|or)\s*false)\b")
QUESTION_CUE = re.compile(
    r"(?:^|[.!?:]\s+)(?:chon|hay|neu|liet ke|xac dinh|tinh|phuong an|dap an)\b"
    r"|\b(?:nao|bao nhieu|may|la gi|vi sao|nhu the nao)(?:\b\s*[^.?!]{0,40})[.?!]?$"
)


def fold(text):
    return "".join(char for char in unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
                   if not unicodedata.combining(char))


def truth_pair(values):
    if not isinstance(values, dict) or set(values) != {"A", "B"}:
        return False
    if not all(isinstance(value, str) for value in values.values()):
        return False
    labels = {fold(value.strip().rstrip(".! ")) for value in values.values()}
    return labels in ({"dung", "sai"}, {"true", "false"})


def option_block(text, marks):
    for start, marker in enumerate(marks):
        group = marks[start:]
        letters = "".join(m[1].upper() for m in group)
        if letters in ("ABCD", "AB"):
            stem = text[:marker.start()].strip()
            options = {letter: text[m.end():group[i + 1].start() if i + 1 < len(group) else len(text)].strip()
                       for i, (letter, m) in enumerate(zip(letters, group, strict=True))}
            if stem and (letters == "ABCD" or truth_pair(options)):
                return stem, options
    return None


def choice_type(stem):
    cue = fold(stem)
    return "multiple_choice" if MULTIPLE_CUE.search(cue) and not SINGLE_CUE.search(cue) else "single_choice"


def infer_question(text):
    if not isinstance(text, str) or not text.strip() or len(text) > 17_000:
        raise ValueError("Nhập đề từ 1 đến 17.000 ký tự.")
    text = unicodedata.normalize("NFC", text.strip()).replace("\r\n", "\n").replace("\r", "\n")
    line_marks = list(OPTION_LINE.finditer(text))
    inline_marks = list(OPTION_INLINE.finditer(text))
    block = option_block(text, line_marks) or option_block(text, inline_marks)
    if block:
        stem, options = block
        if truth_pair(options):
            return stem, options, "true_false"
        return stem, options, choice_type(stem)
    if line_marks or (len(inline_marks) >= 2 and inline_marks[0][1].upper() == "A"):
        raise ValueError("Chưa đủ phương án. Gõ A., B., C., D. hoặc cặp A. Đúng và B. Sai.")

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) >= 3:
        tail = dict(zip("AB", lines[-2:], strict=True))
        if truth_pair(tail):
            return "\n".join(lines[:-2]), tail, "true_false"
    if len(lines) == 5 and ("?" in lines[0] or MULTIPLE_CUE.search(fold(lines[0]))):
        stem = lines[0]
        return stem, dict(zip("ABCD", lines[1:], strict=True)), choice_type(stem)

    cue = fold(text)
    if TRUE_FALSE_CUE.search(cue) or ("?" not in text and not QUESTION_CUE.search(cue) and not MULTIPLE_CUE.search(cue)):
        return text, {"A": "Đúng", "B": "Sai"}, "true_false"
    raise ValueError("Câu này chưa có phương án. Thêm bốn lựa chọn hoặc cụm ‘Đúng hay sai?’ nếu là một phát biểu.")


def parse_item(data):
    if not isinstance(data, dict):
        raise ValueError("Dữ liệu câu hỏi không hợp lệ.")
    if "text" in data:
        question, options, kind = infer_question(data["text"])
    else:
        kind, question, options = data.get("question_type"), data.get("question"), data.get("options")
    if not isinstance(kind, str) or kind not in FORMATS:
        raise ValueError("Chọn loại câu hỏi hợp lệ.")
    if not isinstance(question, str) or not question.strip() or len(question) > 8000:
        raise ValueError("Cần nội dung câu hỏi từ 1 đến 8.000 ký tự.")
    if kind == "true_false" and not truth_pair(options):
        options = {"A": "Đúng", "B": "Sai"}
    keys = FORMATS[kind]
    if (not isinstance(options, dict) or set(options) != set(keys)
            or any(not isinstance(value, str) or not value.strip() or len(value) > 2000 for value in options.values())):
        raise ValueError("Điền đủ phương án. Mỗi phương án dài tối đa 2.000 ký tự.")
    request_id = data.get("id")
    if not isinstance(request_id, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,80}", request_id):
        request_id = uuid4().hex
    return dict(id=request_id, question=question.strip(), question_type=kind,
                options={key: options[key].strip() for key in keys})


class Preview:
    def status(self):
        return {"state": "ready", "mode": "preview", "message": "Chỉ nhận dạng cấu trúc đề. GPU chưa kết nối."}

    def answer(self, item):
        return {"id": item["id"], "path": "preview", "question_type": item["question_type"],
                "option_count": len(item["options"])}

    def close(self):
        pass


class InternalRelay:
    def _request(self, path, item=None):
        if isinstance(item, bytes):
            body, mime = item, "image/png"
        else:
            body = json.dumps(item, ensure_ascii=False).encode() if item is not None else None
            mime = "application/json"
        request = Request("http://rag:8765" + path, data=body, headers={"Content-Type": mime})
        try:
            with urlopen(request, timeout=88 if item else 4) as response:
                return json.load(response)
        except HTTPError as response:
            with response:
                message = json.load(response)["error"]
            error = {400: ValueError, 409: BlockingIOError, 504: TimeoutError}.get(response.code, RuntimeError)
            raise error(message) from response
        except URLError as exc:
            raise RuntimeError("Dịch vụ RAG chưa kết nối được. Kiểm tra trạng thái Docker.") from exc

    def status(self):
        try:
            return self._request("/api/status")
        except (RuntimeError, TimeoutError):
            return {"state": "error", "mode": "offline", "message": "Chưa kết nối được dịch vụ RAG."}

    def read_image(self, data):
        return self._request("/api/ocr", data)["text"]

    def answer(self, item):
        return self._request("/api/answer", item)

    def close(self):
        pass


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, kind):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; frame-ancestors 'none'")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def json_reply(self, status, payload):
        self.reply(status, json.dumps(payload, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def do_GET(self):
        if self.path in FILES:
            name, kind = FILES[self.path]
            self.reply(200, (WEB / name).read_bytes(), kind)
        elif self.path in ("/api/status", "/api/ready"):
            state = self.server.backend.status()
            self.json_reply(503 if self.path == "/api/ready" and state["state"] != "ready" else 200, state)
        else:
            self.json_reply(404, {"error": "Không tìm thấy."})

    def do_POST(self):
        if self.path not in ("/api/answer", "/api/ocr"):
            self.json_reply(404, {"error": "Không tìm thấy."})
            return
        if self.path == "/api/answer" and self.headers.get_content_type() != "application/json":
            self.json_reply(415, {"error": "Dữ liệu phải ở định dạng JSON."})
            return
        origin = self.headers.get("Origin")
        host = self.headers.get("Host")
        if origin and origin not in (f"http://{host}", f"https://{host}"):
            self.json_reply(403, {"error": "Yêu cầu phải gửi từ giao diện hiện tại."})
            return
        if self.path == "/api/ocr":
            from image_ocr import handle_image
            return handle_image(self)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 100_000:
                raise ValueError("Kích thước yêu cầu không hợp lệ.")
            item = parse_item(json.loads(self.rfile.read(length)))
        except (ValueError, UnicodeError) as exc:
            self.json_reply(400, {"error": str(exc)})
            return
        try:
            result = self.server.backend.answer(item)
            if isinstance(self.server.backend, Preview):
                self.json_reply(200, result)
                return
            answers = result.get("answers")
            counts = (2, 3) if item["question_type"] == "multiple_choice" else (1,)
            if (not isinstance(answers, list) or len(answers) not in counts
                    or any(not isinstance(letter, str) or letter not in item["options"] for letter in answers)
                    or len(set(answers)) != len(answers)):
                self.json_reply(502, {"error": "RAG trả về đáp án không hợp lệ."})
                return
            self.json_reply(200, dict(result, question_type=item["question_type"],
                                      answer_texts=[item["options"][letter] for letter in answers]))
        except BlockingIOError as exc:
            self.json_reply(409, {"error": str(exc)})
        except TimeoutError as exc:
            self.json_reply(504, {"error": str(exc)})
        except RuntimeError as exc:
            self.json_reply(503, {"error": str(exc)})
        except Exception:
            logging.exception("Inference failed")
            self.json_reply(500, {"error": "Không lấy được đáp án. Kiểm tra log rồi gửi lại."})

    def log_message(self, fmt, *args):
        if self.path not in ("/api/status", "/api/ready"):
            super().log_message(fmt, *args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true", help="Test keyboard input and question parsing")
    mode.add_argument("--kaggle", action="store_true", help="Bridge UI calls to the Kaggle worker")
    mode.add_argument("--kaggle-worker", action="store_true", help="Run the RAG backend on Kaggle")
    mode.add_argument("--internal-relay", action="store_true", help="Forward UI calls over the Compose network")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--worker-port", type=int, default=18781)
    parser.add_argument("--llama-port", type=int, default=18775)
    parser.add_argument("--multiple-mode", choices=("legacy", "balanced", "focused", "logit_hybrid"), default="logit_hybrid",
                        help="Choose how to review multi-answer questions")
    parser.add_argument("--assets", type=Path, default=THI_DIR / "assets")
    parser.add_argument("--pages", type=Path, default=ROOT / "ocr" / "book_ghep.jsonl")
    default_cards = ROOT / "ocr" / "structured_cards.jsonl"
    parser.add_argument("--cards", nargs="?", type=lambda value: Path(value) if value.strip() else None,
                        default=default_cards if default_cards.is_file() else None,
                        help="Structured cards JSONL. Pass --cards without a path to disable.")
    parser.add_argument("--index", type=Path, default=THI_DIR / "assets" / "corpus_index.zip")
    parser.add_argument("--llama", type=Path, default=Path("/usr/local/bin/llama-server"))
    args = parser.parse_args()
    if args.kaggle_worker:
        args.host, args.port = "127.0.0.1", args.worker_port
    args.mode = "kaggle" if args.kaggle_worker else "offline"
    args.assets, args.pages, args.index = (p.resolve() for p in (args.assets, args.pages, args.index))
    if args.cards is not None:
        args.cards = args.cards.resolve()

    def stop(_signal, _frame):
        raise SystemExit()

    signal.signal(signal.SIGTERM, stop)
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        if args.preview:
            server.backend = Preview()
        elif args.internal_relay:
            server.backend = InternalRelay()
        elif args.kaggle:
            from bridge import KaggleBridge
            server.backend = KaggleBridge(args.worker_port)
        else:
            from live_rag import LiveRag
            server.backend = LiveRag(args)
        try:
            print(f"UI and API at http://{args.host}:{args.port}", flush=True)
            server.serve_forever()
        finally:
            server.backend.close()


if __name__ == "__main__":
    main()
