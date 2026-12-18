"""Download pinned runtime assets on the preparation machine."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from http.client import IncompleteRead
import json
import os
from pathlib import Path
import subprocess
from time import sleep
from urllib.error import URLError
from urllib.request import Request, urlopen
from uuid import uuid4

EMBEDDING = ("AITeamVN/Vietnamese_Embedding", "dea33aa1ab339f38d66ae0a40e6c40e0a9249568")
TOKENIZER = ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
GENERATOR = ("ggml-org/Qwen3.5-4B-GGUF", "8d43d974efc48399cb58957ad49c8b26bf5a109c")
MODEL_NAME = "Qwen3.5-4B-Q8_0.gguf"
EMBEDDING_SHA = "1f2debafdf03659e8273022a3e902b94deec73cd20c2b7262ab7e21630163f6d"
GENERATOR_SHA = "1b19cef95f45262988c3a82319cc0018022ef4a930ee11182425023587cd2ca5"
VISION_NAME = "mmproj-Qwen3.5-4B-BF16.gguf"
VISION_SHA = "aebc8a348f0be53d0eb7efc28fd2a42aa224c800a6c83fc9d42d5b96c7fa47c0"
WEIGHT_SIZES = {VISION_NAME: 675_569_120, MODEL_NAME: 4_482_403_264, "model.safetensors": 2_271_064_456}


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fetch_weight(url, temporary, size):
    """Resume completed byte ranges in one sparse file and retain partial progress."""
    checkpoint = temporary.with_name(temporary.name + ".ranges.json")
    if checkpoint.is_file():
        plan = json.loads(checkpoint.read_text())
        prefix, done = plan["prefix"], set(plan["done"])
    else:
        prefix = temporary.stat().st_size if temporary.exists() else 0
        done = set()
    block = 32 * 1024 * 1024
    plan = [(start, min(start + block, size)) for start in range(prefix, size, block)]

    def save():
        update = checkpoint.with_suffix(".tmp")
        update.write_text(json.dumps({"prefix": prefix, "done": sorted(done)}))
        update.replace(checkpoint)

    save()
    with temporary.open("ab") as handle:
        handle.truncate(size)

    def fetch_range(bounds):
        position, end = bounds
        with temporary.open("r+b", buffering=0) as handle:
            handle.seek(position)
            for attempt in range(5):
                try:
                    source = f"{url}&resume={uuid4().hex}" if attempt else url
                    req = Request(source, headers={"Range": f"bytes={position}-{end - 1}"})
                    with urlopen(req, timeout=18) as response:
                        if response.status != 206 or response.headers.get("Content-Range") != f"bytes {position}-{end - 1}/{size}":
                            raise ValueError("The server did not return the requested byte range")
                        while position < end:
                            data = response.read(min(1024 * 1024, end - position))
                            if not data:
                                raise EOFError("Incomplete byte range")
                            written = handle.write(data)
                            if written != len(data):
                                raise OSError("Could not write the full download block")
                            position += written
                    return bounds[0]
                except (OSError, EOFError, IncompleteRead, URLError) as exc:
                    if attempt == 4:
                        raise RuntimeError(f"Download interrupted at offset {position}") from exc
                    sleep(2 ** attempt)

    pending = (bounds for bounds in plan if bounds[0] not in done)
    with ThreadPoolExecutor(8) as pool:
        tasks = [pool.submit(fetch_range, bounds) for bounds in pending]
        for task in as_completed(tasks):
            done.add(task.result())
            save()
            if len(done) % 16 == 0 or len(done) == len(plan):
                print(f"{temporary.name.removesuffix('.partial')} · {len(done)}/{len(plan)} blocks", flush=True)
    checkpoint.unlink()


def fetch(root, repo, name, destination, expected=None):
    path = root / destination / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size > 0 and (expected is None or sha(path) == expected):
        return
    model, rev = repo
    temporary = path.with_name(path.name + ".partial")
    url = f"https://huggingface.co/{model}/resolve/{rev}/{name}?download=true"
    if expected:
        fetch_weight(url, temporary, WEIGHT_SIZES[name])
    else:
        subprocess.run(
            ["curl", "--fail", "--location", "--silent", "--show-error", "--connect-timeout", "15",
             "--retry", "3", "--retry-all-errors", "-o", str(temporary), url],
            check=True,
        )
    if expected and sha(temporary) != expected:
        temporary.unlink()
        raise ValueError(f"SHA-256 did not match for {name}")
    temporary.replace(path)
    print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=Path(__file__).resolve().parent.parent / "assets")
    args = parser.parse_args()
    jobs = [
        (GENERATOR, MODEL_NAME, Path(), GENERATOR_SHA),
        (GENERATOR, VISION_NAME, Path(), VISION_SHA),
        (EMBEDDING, "model.safetensors", Path("models/Vietnamese_Embedding"), EMBEDDING_SHA),
    ]
    for name in ("1_Pooling/config.json", "config.json", "config_sentence_transformers.json", "modules.json",
                 "sentence_bert_config.json", "sentencepiece.bpe.model", "special_tokens_map.json",
                 "tokenizer.json", "tokenizer_config.json", "README.md"):
        jobs.append((EMBEDDING, name, Path("models/Vietnamese_Embedding"), None))
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "LICENSE"):
        jobs.append((TOKENIZER, name, Path("models/Qwen3.5-4B"), None))
    jobs.append((GENERATOR, "README.md", Path("gguf-source"), None))
    with ThreadPoolExecutor(4) as pool:
        for _ in pool.map(lambda job: fetch(args.destination, *job), jobs):
            pass
    print("Offline model files prepared.", flush=True)


if __name__ == "__main__":
    main()
