"""Kaggle A/B test for industrial-network OCR and table representations."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import time


CELL = re.compile(r"<(?:fcel|ecel|lcel|ucel|xcel|ched|rhed)>")
CAPTION = re.compile(r"B[ảáàa]ng\s*\d[^\n]{0,120}")
NUMBER = re.compile(r"-?\d+(?:[.,]\d+)?(?:\s*/\s*-?\d+(?:[.,]\d+)?)*")
REASON = "Suy luận ngắn gọn từng bước (tối đa 120 từ), rồi ghi dòng cuối: Đáp án: <chữ cái>."
DIRECT = "Chỉ trả lời một chữ cái A, B, C hoặc D."


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def table_rows(text):
    return [
        [cell.strip() for cell in CELL.split(line)[1:]]
        for line in text.split("<nl>") if CELL.search(line)
    ]


def table_facts(rows, caption, source):
    rows = [row for row in rows if any(row)]
    if not rows or not caption:
        return []
    if CAPTION.match(rows[0][0]) and not any(rows[0][1:]):
        rows = rows[1:]
    if len(rows) < 2 or not 2 <= len(rows[0]) <= 12:
        return []
    if any(len(row) != len(rows[0]) for row in rows):
        return []

    headers = rows[0]
    # A two-row comparison can describe physical quantities across columns.
    if len(rows) == 2 and len(headers) >= 3:
        values = rows[1]
        if all(re.search(r"\([^()]+\)", label) for label in (headers[0], values[0])) and all(
            NUMBER.fullmatch(value) for value in headers[1:] + values[1:]
        ):
            return [f"{headers[0]}: {a} → {values[0]}: {b}" for a, b in zip(headers[1:], values[1:])]

    # Multi-level, merged and unnamed headers need the original table grid.
    if re.search(r"<[lux]cel>", source) and any(not cell for cell in headers):
        return []
    if not all(headers) or len({text.casefold() for text in headers}) != len(headers):
        return []
    if not all(any(char.isalpha() for char in title) for title in headers):
        return []
    if len(rows) == 2 or any(CAPTION.match(row[0]) for row in rows[1:]):
        return []
    return [
        " · ".join(f"{header}: {value}" for header, value in zip(headers, row) if value)
        for row in rows[1:] if row[0] and any(row[1:])
    ]


@dataclass(frozen=True)
class Chunk:
    key: str
    pdf: int
    kind: str
    text: str
    facts: tuple = ()

    def render(self, with_facts):
        if with_facts and self.facts:
            caption = self.text.split("\n", 1)[0]
            summary = "\n".join(self.facts)
            return f"{caption}\n{summary}\n\nBảng gốc OCR:\n{self.text}"[:2500]
        return self.text


def make_chunks(pages):
    chunks = []
    for page in sorted(pages, key=lambda row: row["pdf"]):
        pdf = page["pdf"]
        words = page["text"].replace("[LOOP]", "").split()
        for start in range(0, max(1, len(words)), 170):
            chunks.append(Chunk(f"{pdf}/text/{start}", pdf, "text", " ".join(words[start:start + 220])))
            if start + 220 >= len(words):
                break
        captions = CAPTION.findall(page["text"])
        baseline_caption = " ; ".join(captions)
        for idx, table in enumerate(page["tables"]):
            raw = table["text"]
            rows = table_rows(raw)
            grid = "\n".join(" | ".join(row) for row in rows)
            # A page with multiple captions can make a table's ownership ambiguous.
            facts = table_facts(rows, captions[0], raw) if len(captions) == 1 and not table.get("loop") else []
            text = (baseline_caption + "\n" + grid)[:2500]
            chunks.append(Chunk(f"{pdf}/table/{idx}", pdf, "table", text, tuple(facts)))
    return chunks


def bm25_terms(text):
    return re.findall(r"\w+", text.lower())


TECH_TOKEN_RE = re.compile(r"[0-9A-Za-zÀ-ỹ]+(?:[-./][0-9A-Za-zÀ-ỹ]+)*")
TECH_STOPWORDS = {
    "la", "cua", "va", "cac", "co", "trong", "duoc", "cho", "voi", "mot", "nhung",
    "sau", "day", "nao", "nhu", "the", "ve", "tu", "den", "tai", "bang", "theo",
    "hay", "hoac", "khi", "thi", "ma", "de", "nay", "do", "cau", "chon", "dap", "an",
}


def _fold_vi_lex(text):
    import unicodedata

    folded = "".join(ch for ch in unicodedata.normalize("NFD", text) if unicodedata.category(ch) != "Mn")
    return folded.replace("đ", "d").replace("Đ", "D").lower()


def tech_tokenize(text, *, fold=False):
    source = _fold_vi_lex(text) if fold else text.lower()
    out = []
    for tok in TECH_TOKEN_RE.findall(source):
        ftok = _fold_vi_lex(tok) if not fold else tok
        if ftok in TECH_STOPWORDS:
            continue
        out.append(tok)
        if any(sep in tok for sep in ("-", "/", ".")):
            for sub in re.split(r"[-/.]", tok):
                if len(sub) >= 2 and (_fold_vi_lex(sub) if not fold else sub) not in TECH_STOPWORDS:
                    out.append(sub)
    return out


@dataclass
class DualTechBM25:
    acc_lengths: list
    acc_postings: dict
    fld_lengths: list
    fld_postings: dict

    @classmethod
    def _build_view(cls, corpus, *, fold):
        lengths, postings = [], {}
        for idx, text in enumerate(corpus):
            count = Counter(tech_tokenize(text, fold=fold))
            lengths.append(sum(count.values()))
            for term, freq in count.items():
                postings.setdefault(term, []).append((idx, freq))
        return lengths, postings

    @classmethod
    def build(cls, corpus):
        acc_lengths, acc_postings = cls._build_view(corpus, fold=False)
        fld_lengths, fld_postings = cls._build_view(corpus, fold=True)
        return cls(acc_lengths, acc_postings, fld_lengths, fld_postings)

    @staticmethod
    def _score_view(query, lengths, postings, np, *, fold):
        size = len(lengths)
        average = sum(lengths) / max(1, size)
        scores = np.zeros(size, dtype=np.float32)
        for term in sorted(set(tech_tokenize(query, fold=fold))):
            matches = postings.get(term, ())
            if not matches:
                continue
            idf = math.log(1 + (size - len(matches) + 0.5) / (len(matches) + 0.5))
            for idx, freq in matches:
                scores[idx] += idf * freq * 2.2 / (freq + 1.2 * (0.25 + 0.75 * lengths[idx] / average))
        return scores

    def score(self, query, np):
        s_acc = self._score_view(query, self.acc_lengths, self.acc_postings, np, fold=False)
        s_fld = self._score_view(query, self.fld_lengths, self.fld_postings, np, fold=True)
        return 0.65 * s_acc + 0.35 * s_fld


@dataclass
class BM25Index:
    lengths: list
    postings: dict

    @classmethod
    def build(cls, corpus):
        lengths, postings = [], {}
        for index, text in enumerate(corpus):
            count = Counter(bm25_terms(text))
            lengths.append(sum(count.values()))
            for term, frequency in count.items():
                postings.setdefault(term, []).append((index, frequency))
        return cls(lengths, postings)

    def score(self, query, np):
        size = len(self.lengths)
        average = sum(self.lengths) / size
        scores = np.zeros(size)
        # Stable addition order keeps tied and nearly tied RRF rankings reproducible.
        for term in sorted(set(bm25_terms(query))):
            matches = self.postings.get(term, ())
            if not matches:
                continue
            idf = math.log(1 + (size - len(matches) + 0.5) / (len(matches) + 0.5))
            for index, frequency in matches:
                scores[index] += idf * frequency * 2.2 / (
                    frequency + 1.2 * (0.25 + 0.75 * self.lengths[index] / average)
                )
        return scores


def bm25_scores(corpus, queries, np):
    index = BM25Index.build(corpus)
    return [index.score(query, np) for query in queries]


def rank_query(query, lexical, vectors, embedding, np, limit=4):
    dense = vectors @ embedding.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
    fused = np.zeros(len(vectors))
    for scores in (lexical, dense):
        indices = (-scores).argsort()[:50]
        fused[indices] += 1 / (60 + np.arange(len(indices)))
    return (-fused).argsort()[:limit]


def rank(corpus, queries, embedding, np):
    vectors = embedding.encode(corpus, normalize_embeddings=True, batch_size=16, show_progress_bar=False)
    # One query per encode call matches the baseline run's fp16 inference.
    lexical = BM25Index.build(corpus)
    return [rank_query(query, lexical.score(query, np), vectors, embedding, np) for query in queries]


def evaluate(args):
    import numpy as np
    import requests
    import torch
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Kaggle accelerator must be enabled")
    print("GPU", torch.cuda.get_device_name(0), flush=True)
    questions = read_jsonl(args.data / "questions.jsonl")
    gold = {row["id"]: row for row in read_jsonl(args.data / "gold.jsonl")}
    if args.ids:
        wanted = set(args.ids.split(","))
        questions = [q for q in questions if q["id"] in wanted]
        if len(questions) != len(wanted):
            raise ValueError("Question IDs absent from dataset")
    pages = [json.loads(path.read_text()) for path in args.pages.glob("*.json")] if args.pages.is_dir() else read_jsonl(args.pages)
    chunks = make_chunks(pages)
    print("pages", len(pages), "chunks", len(chunks), "tables with facts", sum(bool(c.facts) for c in chunks), flush=True)
    embedding = SentenceTransformer(str(args.models / "Vietnamese_Embedding"), device="cuda", model_kwargs={"dtype": torch.float16})
    queries = [q["question"] + " " + " ".join(q["options"].values()) for q in questions]
    modes = args.modes.split(",")
    original_ranks = rank([chunk.text for chunk in chunks], queries, embedding, np) if {"base", "facts_prompt", "gold_page", "verified"} & set(modes) else None
    fact_ranks = rank([chunk.render(True) for chunk in chunks], queries, embedding, np) if "facts_index" in modes else None
    print("retrieval ready", len(queries), flush=True)
    del embedding
    torch.cuda.empty_cache()

    tokenizer = AutoTokenizer.from_pretrained(args.models / "Qwen3.5-4B", local_files_only=True)
    url = f"http://127.0.0.1:{args.port}"
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "server.log").open("w", encoding="utf-8") as server_log:
        server = subprocess.Popen([
            str(args.server), "-m", str(args.models / "gguf/Qwen3.5-4B-Q8_0.gguf"),
            "-ngl", "99", "-c", "18432", "-np", "3", "--host", "127.0.0.1", "--port", str(args.port),
        ], stdout=server_log, stderr=subprocess.STDOUT)
        try:
            session = requests.Session()
            for _ in range(100):
                if server.poll() is not None:
                    raise RuntimeError("llama-server exited before becoming ready")
                try:
                    if session.get(url + "/health", timeout=2).ok:
                        break
                except requests.ConnectionError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("llama-server startup did not complete")

            def completion(prompt, count, **extra):
                response = session.post(url + "/completion", json=dict(
                    prompt=prompt, n_predict=count, temperature=0, cache_prompt=True, **extra,
                ), timeout=200)
                response.raise_for_status()
                return response.json()

            def template(text):
                return tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=False)

            def letter_probs(prompt):
                response = completion(prompt, 1, n_probs=40)
                probs = {}
                for item in response["completion_probabilities"][0]["top_logprobs"]:
                    token = item["token"].strip()
                    if len(token) == 1 and token in "ABCD" and token not in probs:
                        probs[token] = math.exp(item["logprob"])
                total = sum(probs.values()) or 1
                return [probs.get(letter, 0) / total for letter in "ABCD"]

            verified = json.loads(args.verified.read_text()) if args.verified else {}
            baseline_file = args.output / "base.jsonl"
            for mode in modes:
                target = args.output / f"{mode}.jsonl"
                existing = {row["id"] for row in read_jsonl(target)} if target.exists() else set()
                baseline = {row["id"]: row for row in read_jsonl(baseline_file)} if mode != "base" and baseline_file.exists() else {}
                reference = args.reference_output / f"{mode}.jsonl" if args.reference_output else None
                reference_rows = {row["id"]: row for row in read_jsonl(reference)} if reference and reference.exists() else {}
                with target.open("a", encoding="utf-8", buffering=1) as output:
                    for index, q in enumerate(questions):
                        qid = q["id"]
                        if qid in existing or (mode == "verified" and qid not in verified):
                            continue
                        start = time.monotonic()
                        g = gold[qid]
                        order = list("ABCD")
                        random.Random(qid).shuffle(order)
                        expected = "ABCD"[order.index(g["answer"])]
                        ranking = fact_ranks if mode == "facts_index" else original_ranks
                        selected = [chunks[j] for j in ranking[index]]
                        if mode == "gold_page":
                            selected = [c for c in chunks if c.pdf in g["pdf_pages"]]
                        ctx = [dict(key=c.key, pdf=c.pdf, kind=c.kind, text=c.render(mode != "base")) for c in selected]
                        if mode == "verified":
                            ctx = [dict(key="verified", pdf=g["pdf_pages"][0], kind="reference", text=verified[qid])]
                        prompt = "Trích sách:\n" + "\n---\n".join(c["text"] for c in ctx) + "\n\nCâu hỏi trắc nghiệm: " + q["question"] + "\n"
                        prompt += "\n".join(f"{a}. {q['options'][b]}" for a, b in zip("ABCD", order)) + "\n"
                        routed = bool(re.search(r"\d", q["question"]) and re.search(r"bao nhiêu|tính|mấy|tối đa|tối thiểu|bằng", q["question"].lower()))
                        result = dict(id=qid, gold=expected, type=g["type"], gold_pages=g["pdf_pages"], route=routed, contexts=ctx)
                        texts = [c["text"] for c in ctx]
                        prior = (("base", baseline.get(qid)), ("reference/" + mode, reference_rows.get(qid)))
                        reusable = next(((source, row) for source, row in prior if row and
                            "error" not in row and row["gold"] == expected and row["route"] == routed and
                            [c["text"] for c in row["contexts"]] == texts), None)
                        if reusable:
                            source, previous = reusable
                            result.update({k: previous[k] for k in ("pred", "answer", "p", "ok", "raw") if k in previous})
                            result.update(seconds=previous["seconds"], reused_from=source)
                            output.write(json.dumps(result, ensure_ascii=False) + "\n")
                            continue
                        try:
                            if routed:
                                raw = completion(template(prompt + REASON), 640)["content"]
                                answers = re.findall(r"[ĐđDd]áp án[^A-D]{0,15}([A-D])\b", raw)
                                body = re.split(r"\**[ĐđDd]áp án", raw)[0] if answers else raw
                                probabilities = letter_probs(template(prompt + REASON) + body.rstrip() + "\n\nĐáp án: ")
                                result["raw"] = raw
                            else:
                                answers = []
                                probabilities = letter_probs(template(prompt + DIRECT))
                            predicted = answers[-1] if answers else "ABCD"[int(np.argmax(probabilities))]
                            result.update(pred=predicted, answer=q["options"][order["ABCD".index(predicted)]], p=probabilities, ok=predicted == expected)
                        except Exception as exc:
                            result.update(ok=False, error=repr(exc))
                        result["seconds"] = round(time.monotonic() - start, 4)
                        output.write(json.dumps(result, ensure_ascii=False) + "\n")
                        if index % 20 == 0 or index + 1 == len(questions):
                            print(mode, qid, index + 1, len(questions), result.get("answer", result.get("error")), flush=True)
                outcomes = read_jsonl(target) if target.exists() else []
                print("DONE", mode, sum(r["ok"] for r in outcomes), len(outcomes), "errors", sum("error" in r for r in outcomes), flush=True)
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--server", type=Path, default=Path("/tmp/lc/build/bin/llama-server"))
    parser.add_argument("--models", type=Path, default=Path("/tmp/m"))
    parser.add_argument("--port", type=int, default=18763)
    parser.add_argument("--modes", default="base,facts_prompt,facts_index")
    parser.add_argument("--ids")
    parser.add_argument("--verified", type=Path)
    parser.add_argument("--reference-output", type=Path, help="Reuse responses for identical prompts from another run on the same questions and model")
    evaluate(parser.parse_args())
