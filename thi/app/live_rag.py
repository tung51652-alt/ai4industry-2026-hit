"""Resident RAG backend shared by the offline container and Kaggle rehearsal."""
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from time import monotonic
import logging
import os
import site


def llama_environment(binary):
    library_dirs = [str(binary.parent)]
    for directory in site.getsitepackages():
        for package, library in (("cuda_runtime", "libcudart.so.12"), ("cublas", "libcublas.so.12")):
            location = Path(directory) / "nvidia" / package / "lib"
            if (location / library).exists():
                library_dirs.append(str(location))
    inherited = os.environ.get("LD_LIBRARY_PATH")
    if inherited:
        library_dirs.append(inherited)
    return dict(os.environ, LD_LIBRARY_PATH=":".join(library_dirs))


class LiveRag:
    def __init__(self, args):
        self.args = args
        self.state = {"state": "loading", "mode": args.mode, "message": "Đang nạp mô hình và chỉ mục."}
        self.stop = Event()
        self.query_lock = Lock()
        self.thread = Thread(target=self._load, daemon=True)
        self.thread.start()

    def _load(self):
        try:
            import numpy as np
            from transformers import AutoTokenizer
            from rag_cache_eval import load_embedding, llama_server
            from rag_cache_index import prepare_index

            models = self.args.assets / "models"
            with TemporaryDirectory(prefix="ai4i-llama-") as directory:
                runtime = Namespace(
                    output=Path(directory), server=self.args.llama.resolve(), port=self.args.llama_port,
                    model=self.args.assets / "Qwen3.5-4B-Q8_0.gguf",
                    llama_env=llama_environment(self.args.llama.resolve()),
                )
                embedding_path, self.embedding, gpu = load_embedding(models)
                self.args.index.parent.mkdir(parents=True, exist_ok=True)
                cards = getattr(self.args, "cards", None)
                if cards is not None and not cards.read_bytes().strip():
                    cards = None
                self.baseline_index = None
                index_path = self.args.index
                if cards is not None:
                    self.baseline_index, _ = prepare_index(
                        self.args.pages, embedding_path, self.embedding, index_path, np
                    )
                    index_path = index_path.with_name(index_path.name + ".cards.zip")
                self.index, status = prepare_index(
                    self.args.pages, embedding_path, self.embedding, index_path, np, structured_cards=cards,
                )
                self.np = np
                self.tokenizer = AutoTokenizer.from_pretrained(models / "Qwen3.5-4B", local_files_only=True)
                try:
                    with llama_server(runtime, "live") as (self.session, self.url, _):
                        self.state = {"state": "loading", "mode": self.args.mode, "message": "Đang làm nóng GPU."}
                        self._answer({"id": "warmup", "question": "Địa chỉ gửi đồng loạt trong Modbus RTU là gì?",
                                      "question_type": "single_choice",
                                      "options": {"A": "0", "B": "15", "C": "127", "D": "247"}})
                        self.state = {"state": "ready", "mode": self.args.mode, "gpu": gpu, "index": status,
                                      "message": "Sẵn sàng nhận đề."}
                        self.stop.wait()
                except Exception:
                    log = runtime.output / "server_live.log"
                    if log.exists():
                        logging.error("llama-server log:\n%s", log.read_text(errors="replace")[-3000:])
                    raise
        except Exception:
            logging.exception("RAG startup failed")
            self.state = {"state": "error", "mode": self.args.mode,
                          "message": "Khởi động RAG thất bại. Xem log để kiểm tra GPU và tài nguyên."}

    def status(self):
        return self.state

    def answer(self, item):
        if self.state["state"] != "ready":
            raise RuntimeError(self.state["message"])
        if not self.query_lock.acquire(blocking=False):
            raise BlockingIOError("Đang xử lý câu khác. Bạn có thể gửi lại khi GPU rảnh.")
        try:
            return self._answer(item)
        finally:
            self.query_lock.release()

    def _answer(self, item):
        from rag_cache_eval import CONTEXT_LIMIT, fit_context_budget
        from rag_exam_policy import answer_exam_item
        from requests import Timeout

        started = monotonic()
        deadline = started + 82
        if self.baseline_index is None:
            contexts = self.index.query(item, self.embedding, self.np)
        else:
            baseline = self.baseline_index.query(item, self.embedding, self.np, limit=CONTEXT_LIMIT)
            ranked = self.index.query(item, self.embedding, self.np, limit=CONTEXT_LIMIT)
            contexts = fit_context_budget(ranked, baseline, self.tokenizer)
        retrieved_at = monotonic()
        try:
            result = answer_exam_item(item, contexts, self.tokenizer, self.session, self.url, deadline=deadline,
                                      multiple_mode=self.args.multiple_mode)
        except Timeout as exc:
            raise TimeoutError("RAG đã hết thời gian phản hồi.") from exc
        return {
            "id": item["id"], "answers": result["answers"], "path": result["path"],
            "retrieval_ms": round((retrieved_at - started) * 1000),
            "rag_ms": round((monotonic() - started) * 1000),
            "pages": sorted({c["pdf"] for c in contexts}),
        }

    def close(self):
        self.stop.set()
        self.thread.join(timeout=6)
