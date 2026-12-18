"""Resident RAG backend shared by the offline container and Kaggle rehearsal."""
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from time import monotonic
import logging
import os
import site
import subprocess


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


def probe_gpus():
    """Query visible NVIDIA GPUs via nvidia-smi without creating a CUDA context."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.free,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        )
    except Exception:
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            gpus.append((int(parts[0]), parts[1], int(float(parts[2])), int(float(parts[3]))))
        except ValueError:
            continue
    return gpus


def llama_plans(gpus, *, has_projector=False):
    """Build ordered (device, ngl, use_projector, label) launch plans that adapt to shared-GPU VRAM."""
    if not gpus:
        plans = []
        if has_projector:
            plans.append(("none", 0, True, "CPU (no GPU detected, Qwen Vision CPU)"))
        plans.append(("none", 0, False, "CPU (no GPU detected)"))
        return plans
    # Use visible order index (0..N-1) for llama.cpp CUDA<pos>, sorted by most free VRAM.
    ranked = sorted(enumerate(gpus), key=lambda item: item[1][2], reverse=True)
    cuda_pos, (_, name, free_mb, total_mb) = ranked[0]
    dev = f"CUDA{cuda_pos}"
    plans = []
    if has_projector:
        if free_mb >= 6600:
            plans.append((dev, 99, True, f"{name} ({dev}, ngl=99, free={free_mb}/{total_mb}MB)"))
            plans.append((dev, 20, True, f"{name} ({dev}, ngl=20, free={free_mb}/{total_mb}MB)"))
        elif free_mb >= 2600:
            ngl = max(6, min(32, int((free_mb - 1700) / 145)))
            plans.append((dev, ngl, True, f"{name} ({dev}, ngl={ngl}, free={free_mb}/{total_mb}MB)"))
    # Safety fallback without mmproj so text RAG + Tesseract CPU OCR always survive tight shared VRAM.
    if free_mb >= 5600:
        plans.append((dev, 99, False, f"{name} ({dev}, ngl=99, text-only, free={free_mb}/{total_mb}MB)"))
        plans.append((dev, 20, False, f"{name} ({dev}, ngl=20, text-only, free={free_mb}/{total_mb}MB)"))
    elif free_mb >= 1800:
        ngl = max(6, min(32, int((free_mb - 900) / 145)))
        plans.append((dev, ngl, False, f"{name} ({dev}, ngl={ngl}, text-only, free={free_mb}/{total_mb}MB)"))
        if ngl > 8:
            half = max(4, ngl // 2)
            plans.append((dev, half, False, f"{name} ({dev}, ngl={half}, text-only, free={free_mb}/{total_mb}MB)"))
    plans.append(("none", 0, False, f"CPU fallback ({name} free={free_mb}/{total_mb}MB)"))
    return plans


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
            gpus = probe_gpus()
            best_cuda_pos, best_free_mb = 0, 0
            if gpus:
                best_cuda_pos, best_info = max(enumerate(gpus), key=lambda item: item[1][2])
                best_free_mb = best_info[2]

            # Auto-select embedding device: use GPU FP16 when plenty of VRAM is free (>=7.5GB),
            # otherwise fall back to CPU (0 MB GPU VRAM) so shared-GPU servers never OOM.
            embed_pref = os.getenv("AI4I_EMBED_DEVICE", "auto").strip().lower() or "auto"
            if embed_pref == "auto":
                target_embed = f"cuda:{best_cuda_pos}" if best_free_mb >= 7500 else "cpu"
            else:
                target_embed = embed_pref
            try:
                embedding_path, self.embedding, embed_dev_name = load_embedding(models, device=target_embed)
            except Exception as exc:
                if target_embed == "cpu":
                    raise
                logging.warning("Embedding on %s failed (%s); falling back to CPU.", target_embed, exc)
                embedding_path, self.embedding, embed_dev_name = load_embedding(models, device="cpu")
            logging.info("Embedding loaded on %s (free_vram_before=%dMB)", embed_dev_name, best_free_mb)

            self.args.index.parent.mkdir(parents=True, exist_ok=True)
            cards = getattr(self.args, "cards", None)
            if cards is not None and not cards.read_bytes().strip():
                cards = None
            index_path = self.args.index
            if cards is not None:
                index_path = index_path.with_name(index_path.name + ".cards.zip")
            self.index, status = prepare_index(
                self.args.pages, embedding_path, self.embedding, index_path, np, structured_cards=cards,
            )
            self.np = np
            self.tokenizer = AutoTokenizer.from_pretrained(models / "Qwen3.5-4B", local_files_only=True)

            # Re-probe free VRAM AFTER embedding is loaded so llama-server picks an exact safe ngl.
            gpus = probe_gpus()
            ctx_size = int(os.getenv("AI4I_CTX_SIZE", "6144"))
            n_parallel = int(os.getenv("AI4I_N_PARALLEL", "1"))
            projector_file = self.args.assets / "mmproj-Qwen3.5-4B-BF16.gguf"
            has_projector = projector_file.is_file()
            plans = llama_plans(gpus, has_projector=has_projector)
            self.projector = None
            last_error = None

            for attempt, (device, ngl, use_projector, gpu_label) in enumerate(plans, start=1):
                active_projector = projector_file if use_projector else None
                with TemporaryDirectory(prefix="ai4i-llama-") as directory:
                    runtime = Namespace(
                        output=Path(directory),
                        server=self.args.llama.resolve(),
                        port=self.args.llama_port,
                        model=self.args.assets / "Qwen3.5-4B-Q8_0.gguf",
                        llama_env=llama_environment(self.args.llama.resolve()),
                        device=device,
                        n_gpu_layers=ngl,
                        ctx_size=ctx_size,
                        n_parallel=n_parallel,
                        projector=active_projector,
                    )
                    logging.info("Starting llama-server attempt %d/%d: %s (c=%d, np=%d, vision=%s)",
                                 attempt, len(plans), gpu_label, ctx_size, n_parallel, use_projector)
                    try:
                        with llama_server(runtime, "live") as (self.session, self.url, _):
                            self.projector = active_projector
                            self.state = {"state": "loading", "mode": self.args.mode, "gpu": gpu_label,
                                          "message": "Đang làm nóng mô hình."}
                            self._answer({"id": "warmup", "question": "Địa chỉ gửi đồng loạt trong Modbus RTU là gì?",
                                          "question_type": "single_choice",
                                          "options": {"A": "0", "B": "15", "C": "127", "D": "247"}})
                            self.state = {"state": "ready", "mode": self.args.mode, "gpu": gpu_label, "index": status, "vision": self.projector is not None,
                                          "message": "Sẵn sàng nhận đề."}
                            self.stop.wait()
                            return
                    except Exception as exc:
                        last_error = exc
                        log = runtime.output / "server_live.log"
                        if log.exists():
                            logging.error("llama-server attempt %d failed (%s). Log tail:\n%s",
                                          attempt, gpu_label, log.read_text(errors="replace")[-2000:])
                        else:
                            logging.exception("llama-server attempt %d failed (%s)", attempt, gpu_label)
            raise last_error or RuntimeError("Không thể khởi động llama-server với mọi cấu hình GPU/CPU.")
        except Exception as exc:
            logging.exception("RAG startup failed")
            self.state = {"state": "error", "mode": self.args.mode,
                          "message": f"Khởi động RAG thất bại ({type(exc).__name__}: {exc})."}

    def status(self):
        return self.state

    def read_image(self, data):
        from vision_ocr import read_slide
        if self.state["state"] != "ready" or self.projector is None:
            raise RuntimeError("Qwen Vision chưa sẵn sàng.")
        if not self.query_lock.acquire(blocking=False):
            raise BlockingIOError
        try:
            return read_slide(self.url, data, "image/png")
        finally:
            self.query_lock.release()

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
        from rag_exam_policy import answer_exam_item
        from requests import Timeout

        started = monotonic()
        deadline = started + 82
        contexts = self.index.query_v2(item, self.embedding, self.np, limit=6, char_cap=12000)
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
