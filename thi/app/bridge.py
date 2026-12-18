"""Keep the UI on loopback and forward its requests to the Kaggle worker."""
import base64
import getpass
import json
import os
from threading import Lock
from time import monotonic
from urllib.parse import urlsplit
from urllib.request import urlopen
from uuid import uuid4


class KaggleBridge:
    def __init__(self, port):
        from websockets.sync.client import connect

        self.proxy = (os.getenv("AI4I_KAGGLE_PROXY") or getpass.getpass("Kaggle proxy URL: ")).rstrip("/")
        parsed = urlsplit(self.proxy)
        if (parsed.scheme != "https" or parsed.netloc != "kkb-production.jupyter-proxy.kaggle.net"
                or not parsed.path.startswith("/k/") or not parsed.path.endswith("/proxy")
                or parsed.query or parsed.fragment):
            raise ValueError("Cần URL proxy của phiên Kaggle đang chạy.")
        self.connect = connect
        self.port = port
        self.lock = Lock()
        self.ws = None
        self.session = uuid4().hex
        self.last_status = {"state": "loading", "mode": "kaggle", "message": "Đang kiểm tra GPU Kaggle."}

    def _open(self):
        with urlopen(self.proxy + "/api/kernels", timeout=5) as response:
            kernels = json.load(response)
        if len(kernels) != 1:
            raise RuntimeError("Phiên Kaggle cần đúng một kernel đang hoạt động.")
        kernel = kernels[0]["id"]
        self.ws = self.connect(self.proxy.replace("https://", "wss://", 1)
                               + f"/api/kernels/{kernel}/channels?session_id={self.session}",
                               open_timeout=5, close_timeout=1)

    def close(self):
        if self.ws:
            self.ws.close()
            self.ws = None

    def _request(self, path, payload=None):
        if not self.lock.acquire(timeout=6 if payload else 0):
            raise BlockingIOError("Kaggle đang xử lý một yêu cầu.")
        try:
            if self.ws is None:
                self._open()
            msg = uuid4().hex
            target = f"http://127.0.0.1:{self.port}{path}"
            is_image = isinstance(payload, bytes)
            mime = "image/png" if is_image else "application/json"
            data = payload
            if not is_image and payload is not None:
                data = json.dumps(payload, ensure_ascii=False).encode()
            encoded = base64.b64encode(data).decode("ascii") if data is not None else None
            code = (
                "def _ai4i_proxy():\n"
                "    from urllib.request import Request, urlopen\n"
                "    from urllib.error import HTTPError\n"
                "    import base64\n"
                f"    payload = {encoded!r}\n"
                f"    req = Request({target!r}, data=base64.b64decode(payload) if payload else None, headers={{'Content-Type':{mime!r}}})\n"
                "    try:\n"
                "        with urlopen(req, timeout=85) as reply:\n"
                "            print('AI4I_REPLY ' + reply.read().decode('utf-8'))\n"
                "    except HTTPError as reply:\n"
                "        print('AI4I_REPLY ' + reply.read().decode('utf-8'))\n"
                "_ai4i_proxy()\n"
                "del _ai4i_proxy\n"
            )
            self.ws.send(json.dumps({
                "header": {"msg_id": msg, "session": self.session, "username": "ai4i", "msg_type": "execute_request",
                           "version": "5.3"},
                "parent_header": {}, "metadata": {}, "channel": "shell",
                "content": {"code": code, "silent": False, "store_history": False, "user_expressions": {},
                            "allow_stdin": False},
            }))
            deadline = monotonic() + (88 if data else 5)
            output = []
            while deadline > monotonic():
                packet = json.loads(self.ws.recv(timeout=max(.01, deadline - monotonic())))
                if packet.get("parent_header", {}).get("msg_id") != msg:
                    continue
                content = packet["content"]
                kind = packet["msg_type"]
                if kind == "stream":
                    output.append(content["text"])
                elif kind == "error":
                    raise RuntimeError("Worker Kaggle chưa chạy hoặc đã dừng.")
                elif kind == "status" and content["execution_state"] == "idle":
                    for line in "".join(output).splitlines():
                        if line.startswith("AI4I_REPLY "):
                            return json.loads(line[len("AI4I_REPLY "):])
                    break
            raise TimeoutError("Kaggle không phản hồi đúng hạn.")
        except Exception:
            self.close()
            raise
        finally:
            self.lock.release()

    def status(self):
        try:
            self.last_status = self._request("/api/status")
        except BlockingIOError:
            pass
        except Exception:
            self.last_status = {"state": "error", "mode": "kaggle",
                                "message": "Chưa kết nối được worker Kaggle. Kiểm tra phiên, URL và cổng."}
        return self.last_status

    def read_image(self, data):
        try:
            result = self._request("/api/ocr", data)
        except (BlockingIOError, TimeoutError):
            raise
        except Exception as exc:
            raise RuntimeError("Mất kết nối với GPU khi đọc ảnh.") from exc
        if "error" in result:
            raise ValueError(result["error"])
        return result["text"]

    def answer(self, item):
        try:
            result = self._request("/api/answer", item)
        except BlockingIOError:
            raise
        except TimeoutError:
            raise
        except Exception as exc:
            raise RuntimeError("Kết nối Kaggle bị gián đoạn. Kiểm tra phiên rồi gửi lại.") from exc
        if "error" in result:
            raise RuntimeError(result["error"])
        return result
