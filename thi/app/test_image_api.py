"""HTTP boundary tests using a loopback server, without downloading any models."""
import http.client
from io import BytesIO
import json
from threading import Thread
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from image_ocr import MAX_BYTES, clean_text, vision_input
from server import Handler, InternalRelay, ThreadingHTTPServer


def picture(fmt="PNG", size=(12, 10)):
    output = BytesIO()
    Image.new("RGB", size, "white").save(output, format=fmt)
    return output.getvalue()


class ImageAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        self.backend = self.server.backend = Mock()
        self.backend.status.return_value = {"state": "ready", "vision": True}
        self.backend.read_image.return_value = "Đúng hay sai? Tín hiệu số.\nA. Đúng\nB. Sai"

    def post(self, data, mime="image/png", **headers):
        client = http.client.HTTPConnection(*self.server.server_address, timeout=5)
        try:
            client.request("POST", "/api/ocr", data, {"Content-Type": mime, **headers})
            response = client.getresponse()
            return response.status, json.loads(response.read())
        finally:
            client.close()

    def test_supported_images(self):
        for fmt in ("PNG", "JPEG", "WEBP"):
            with self.subTest(fmt=fmt):
                code, result = self.post(picture(fmt), "image/" + fmt.lower())
                self.assertEqual(code, 200)
                self.assertEqual(result["text"], self.backend.read_image.return_value)
                self.assertEqual(result["engine"], "Qwen3.5-4B Vision")
                self.assertTrue(self.backend.read_image.call_args.args[0].startswith(b"\x89PNG"))
        self.backend.answer.assert_not_called()

    def test_invalid_requests_never_run_vision(self):
        self.assertEqual(self.post(picture(), Origin="https://unrelated.invalid")[0], 403)
        self.assertEqual(self.post(b"abc", "text/plain")[0], 415)
        self.assertEqual(self.post(b"abc")[0], 400)
        self.assertEqual(self.post(picture(), "image/jpeg")[0], 400)
        self.assertEqual(self.post(b"")[0], 413)
        self.assertEqual(self.post(b"", **{"Content-Length": str(MAX_BYTES+1)})[0], 413)
        self.assertEqual(self.post(picture(size=(8001, 1)))[0], 400)
        self.backend.read_image.assert_not_called()

    def test_busy_and_recovery(self):
        self.backend.status.return_value = {"state": "loading"}
        self.assertEqual(self.post(picture())[0], 503)
        self.backend.status.return_value = {"state": "ready", "vision": True}
        for exc, code in [(BlockingIOError, 409), (TimeoutError, 504), (ValueError, 400)]:
            self.backend.read_image.side_effect = exc
            self.assertEqual(self.post(picture())[0], code)
        self.backend.read_image.side_effect = None
        self.assertEqual(self.post(picture())[0], 200)

    def test_legacy_fallback(self):
        self.backend.status.return_value = {"state": "ready"}
        with patch("image_ocr.recognize", return_value="Đề thử") as ocr:
            self.assertEqual(self.post(picture())[1]["engine"], "Tesseract vie")
            ocr.assert_called_once()
        self.backend.read_image.assert_not_called()

    def test_relay_uses_png_body(self):
        data = picture()
        with patch("server.urlopen", return_value=BytesIO(b'{"text":"ok"}')) as request:
            self.assertEqual(InternalRelay().read_image(data), "ok")
            req = request.call_args.args[0]
            self.assertEqual(req.full_url, "http://rag:8765/api/ocr")
            self.assertEqual(req.data, data)
            self.assertEqual(req.get_header("Content-type"), "image/png")

    def test_scale_and_clean(self):
        with Image.open(BytesIO(vision_input(picture(size=(2100, 1500)), "image/png"))) as result:
            self.assertLessEqual(max(result.size), 1920)
            self.assertLessEqual(result.width * result.height, 2_100_000)
        self.assertEqual(clean_text("T = O\n€. Kiểm tra"), "T = O\nC. Kiểm tra")
