"""Local Vietnamese screenshot OCR. No images are written to disk."""
from io import BytesIO
import os
import re
import subprocess
from threading import BoundedSemaphore

MAX_BYTES = 8 * 1024 * 1024
TYPES = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}
_slots = BoundedSemaphore(1)


def clean_text(raw):
    # Only repair likely OCR errors at option boundaries, never in formulas.
    raw = re.sub(r"(?m)^[ \t]*[○◯●□☐•][ \t]*(?=[A-D][.):])", "", raw)
    raw = re.sub(r"(?m)^[ \t]*(?:€|[cC]{2})(?=[.):])", "C", raw)
    # A solitary O is ambiguous. Require three numeric siblings with the same label.
    numeric = re.findall(r"(?mi)^[ \t]*([A-D])[.):][ \t]*giá trị[ \t]+(\d+|O)[ \t]*$", raw)
    if len(numeric) == 4 and len({k.upper() for k, _ in numeric}) == 4 and sum(v.isdigit() for _, v in numeric) == 3:
        raw = re.sub(r"(?mi)^([ \t]*[A-D][.):][ \t]*giá trị[ \t]+)O[ \t]*$", r"\g<1>0", raw)
    return "\n".join(line.strip() for line in raw.splitlines() if line.strip())


def decode_image(data, mime):
    from PIL import Image, ImageOps
    try:
        with Image.open(BytesIO(data), formats=[TYPES[mime]]) as source:
            if source.width * source.height > 10_000_000 or max(source.size) > 8000:
                raise ValueError("Ảnh quá lớn. Hãy cắt riêng một câu hỏi.")
            return ImageOps.exif_transpose(source).convert("RGBA")
    except (OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError("Không đọc được ảnh. Hãy dán ảnh PNG, JPEG hoặc WebP.") from exc


def vision_input(data, mime):
    """Decode and strip metadata before sending only image pixels to the worker."""
    from PIL import Image
    image = decode_image(data, mime)
    image.thumbnail((1920, 1920), Image.Resampling.LANCZOS)
    if image.width * image.height > 2_100_000:
        scale = (2_100_000 / (image.width * image.height)) ** .5
        image.thumbnail((int(image.width * scale), int(image.height * scale)), Image.Resampling.LANCZOS)
    rgb = Image.new("RGB", image.size, "white")
    rgb.paste(image, mask=image.getchannel("A"))
    buffer = BytesIO()
    rgb.save(buffer, format="PNG")
    return buffer.getvalue()


def recognize(data, mime):
    from PIL import Image, ImageOps
    image = decode_image(data, mime)
    grey = Image.new("L", image.size, 255)
    grey.paste(image.convert("L"), mask=image.getchannel("A"))
    grey = ImageOps.autocontrast(grey)
    if grey.resize((1, 1)).getpixel((0, 0)) < 115:
        grey = ImageOps.invert(grey)
    if grey.width * grey.height <= 2_500_000:
        grey = grey.resize((grey.width * 2, grey.height * 2), Image.Resampling.LANCZOS)
    pixels = f"P5\n{grey.width} {grey.height}\n255\n".encode() + grey.tobytes()
    result = subprocess.run(["tesseract", "stdin", "stdout", "-l", "vie", "--psm", "6"],
                            input=pixels, capture_output=True, timeout=12, check=True,
                            env=dict(os.environ, OMP_THREAD_LIMIT="1"))
    text = clean_text(result.stdout.decode())
    if not text or len(text) > 17000:
        raise ValueError("Hãy cắt ảnh rõ nét, gồm một câu hỏi và các phương án.")
    return text


def handle_image(handler):
    mime = handler.headers.get_content_type()
    if mime not in TYPES:
        return handler.json_reply(415, {"error": "Chỉ hỗ trợ PNG, JPEG hoặc WebP."})
    if not _slots.acquire(blocking=False):
        return handler.json_reply(409, {"error": "Đang đọc ảnh khác. Vui lòng thử lại."})
    try:
        size = int(handler.headers.get("Content-Length", "0"))
        if not 0 < size <= MAX_BYTES:
            return handler.json_reply(413, {"error": "Ảnh phải nhỏ hơn hoặc bằng 8 MiB."})
        handler.connection.settimeout(15)
        data = handler.rfile.read(size)
        if len(data) != size:
            raise ValueError("Dữ liệu ảnh chưa đầy đủ.")
        backend = handler.server.backend
        status = backend.status()
        if status.get("state") != "ready":
            raise RuntimeError(status.get("message") or "GPU chưa sẵn sàng.")
        if status.get("vision"):
            text = backend.read_image(vision_input(data, mime))
            engine = "Qwen3.5-4B Vision"
        else:
            text = recognize(data, mime)
            engine = "Tesseract vie"
        handler.json_reply(200, {"text": text, "engine": engine})
    except BlockingIOError:
        handler.json_reply(409, {"error": "GPU đang bận. Vui lòng thử lại."})
    except RuntimeError as exc:
        handler.json_reply(503, {"error": str(exc)})
    except ValueError as exc:
        handler.json_reply(400, {"error": str(exc)})
    except (subprocess.TimeoutExpired, TimeoutError):
        handler.json_reply(504, {"error": "Đọc ảnh quá lâu. Hãy cắt sát phần đề."})
    except (ImportError, OSError, subprocess.CalledProcessError):
        handler.json_reply(503, {"error": "Kiểm tra Pillow, Tesseract và bộ tiếng Việt vie."})
    finally:
        _slots.release()
