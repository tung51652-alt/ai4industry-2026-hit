"""Offline clipboard regression check. Requires Playwright, Chromium and Pillow."""
import base64
from io import BytesIO
from pathlib import Path
import shutil
import sys
from threading import Thread

from PIL import Image
from playwright.sync_api import sync_playwright, expect

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "thi/app"))
from server import Handler, ThreadingHTTPServer


class Backend:
    state = "loading"

    def status(self):
        return {"state": self.state, "mode": "offline", "vision": True}

    def read_image(self, data):
        with Image.open(BytesIO(data)) as image:
            image.verify()
        return "Chọn nhiều đáp án. Chọn tất cả phương án đúng.\nA. Một\nB. Hai\nC. Ba\nD. Bốn"

    def answer(self, item):
        answers = ["A", "C"] if item["question_type"] == "multiple_choice" else ["B"]
        return {"answers": answers, "rag_ms": 1}


def check(page, server):
    posts = []
    page.on("request", lambda req: posts.append(req.url.split("/")[-1]) if req.method == "POST" else None)
    page.goto(f"http://127.0.0.1:{server.server_port}")
    editor = page.locator("#question")
    editor.focus()

    def paste_text(text):
        page.evaluate("s => navigator.clipboard.writeText(s)", text)
        page.keyboard.press("Control+v")

    def paste_image(data):
        page.evaluate("""s => navigator.clipboard.write([new ClipboardItem({
            'image/png':new Blob([Uint8Array.from(atob(s), c=>c.charCodeAt(0))], {type:'image/png'}),
            'text/plain':new Blob(['caption'], {type:'text/plain'})
        })])""", base64.b64encode(data).decode())
        page.keyboard.press("Control+v")

    def answered(expected, requests):
        expect(page.locator("#answer-display")).to_have_attribute("data-state", "done")
        expect(page.locator("#answer-letters")).to_have_text(expected)
        assert posts == requests, posts
        posts.clear()

    sample = page.evaluate("sample")
    paste_text(sample)
    expect(editor).to_have_value(sample)
    editor.fill("Sửa đề khi GPU đang nạp")
    server.backend.state = "ready"
    page.evaluate("refreshStatus()")
    expect(page.locator("#send-question")).to_be_enabled()
    assert not posts, posts
    paste_text(sample)
    answered("B", ["answer"])
    expect(editor).to_have_value(sample)
    png = BytesIO()
    Image.new("RGB", (64, 32), "white").save(png, "PNG")
    paste_image(png.getvalue())
    answered("A, C", ["ocr", "answer"])
    page.locator("#copy-answer").focus()
    paste_text("Đúng hay sai? Mệnh đề thử.\nA. Đúng\nB. Sai")
    answered("B", ["answer"])
    previous = editor.input_value()
    paste_text("x" * 17001)
    expect(page.locator("#form-error")).to_be_visible()
    expect(editor).to_have_value(previous)
    editor.fill(sample)
    assert not posts, posts
    page.keyboard.press("Control+Enter")
    answered("B", ["answer"])
    server.backend.state = "loading"
    page.evaluate("refreshStatus()")
    paste_text(sample)
    assert not posts, posts
    server.backend.state = "ready"
    page.evaluate("refreshStatus()")
    answered("B", ["answer"])


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, sync_playwright() as pw:
        server.backend = Backend()
        Thread(target=server.serve_forever, daemon=True).start()
        browser = pw.chromium.launch(executable_path=shutil.which("google-chrome"))
        try:
            context = browser.new_context(permissions=["clipboard-read", "clipboard-write"])
            check(context.new_page(), server)
            print("Clipboard checks passed.")
        finally:
            browser.close()
            server.shutdown()
