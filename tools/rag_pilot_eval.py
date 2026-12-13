"""Run the frozen RAG baseline on v1.1 inputs and log blind predictions."""

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import re
from time import monotonic

from ocr_rag_ab import read_jsonl
from rag_cache_eval import complete, dump, llama_server, load_embedding, mcq_prompt, predict
from rag_cache_index import prepare_index


FORMATS = {"single_choice": "ABCD", "multiple_choice": "ABCD", "true_false": "AB"}
MULTIPLE_SETS = {tuple(group) for size in (2, 3) for group in combinations("ABCD", size)}
MULTIPLE_LINE = re.compile(r"Đáp án\s*:\s*([A-D](?:\s*[,;]\s*[A-D]){1,2})\.?", re.I)
RATIONALE_INSTRUCTION = (
    "Xét A, B, C, D theo đúng yêu cầu của câu hỏi. Mỗi dòng ghi đúng một điều kiện hoặc dữ kiện "
    "quyết định trong tối đa 8 từ, rồi ghi 1 nếu chọn hoặc 0 nếu loại. "
    "Dùng mẫu 'A: dữ kiện | 1' rồi tiếp tục với B, C, D. Không lặp lại toàn bộ phương án."
)
VERDICT_MASKS = tuple(sorted("".join("1" if letter in group else "0" for letter in "ABCD") for group in MULTIPLE_SETS))


def rationale_grammar():
    separator = ' "\\n" '
    lines = [separator.join(f'{json.dumps(letter + ": ")} evidence {json.dumps(" | " + bit)}'
                            for letter, bit in zip("ABCD", mask, strict=True)) for mask in VERDICT_MASKS]
    return "root ::= " + " | ".join(lines) + r"""
evidence ::= [^\r\n|]{1,88}
"""


def parse_rationale(raw):
    parts = [line.partition(" | ") for line in raw.strip().splitlines()]
    if len(parts) != 4 or any(not prefix.startswith(letter + ": ") or not split
                              for letter, (prefix, split, _) in zip("ABCD", parts, strict=True)):
        raise ValueError("Incomplete option rationale")
    mask = "".join(bit for _, _, bit in parts)
    if mask not in VERDICT_MASKS:
        raise ValueError("Invalid option rationale verdicts")
    return [letter for letter, bit in zip("ABCD", mask, strict=True) if bit == "1"]


def compact_multiple(question, contexts, tokenizer, session, url, *, deadline):
    prompt = mcq_prompt(question["question"], question["options"], contexts, tokenizer, RATIONALE_INSTRUCTION)
    started = monotonic()
    if deadline <= started:
        raise TimeoutError("Inference deadline exceeded")
    result = complete(session, url, prompt, 256, cache_prompt=True, timeout=deadline - started,
                      grammar=rationale_grammar())
    calls = [dict(wall_seconds=monotonic() - started, **result.get("timings", {}))]
    return dict(answers=parse_rationale(result["content"]), path="multiple_justify", calls=calls, raw=result["content"])


def parse_multiple(response):
    lines = response.strip().splitlines()
    match = MULTIPLE_LINE.fullmatch(lines[-1].replace("**", "").strip()) if lines else None
    letters = tuple(sorted(re.findall(r"[A-D]", match[1].upper()))) if match else ()
    return list(letters) if letters in MULTIPLE_SETS else []


def constrained_answer(call, prompt, choices, max_tokens):
    grammar = "root ::= " + " | ".join(json.dumps(choice) for choice in choices)
    answer = call(prompt, max_tokens, grammar=grammar).strip()
    if answer not in choices:
        raise ValueError(f"Invalid constrained answer: {answer!r}")
    return answer.split(",")


def answer_new_format(question, contexts, tokenizer, session, url, *, deadline=None):
    stem, options = question["question"], question["options"]
    calls = []

    def call(prompt, tokens, **settings):
        started = monotonic()
        timeout = 80 if deadline is None else deadline - started
        if timeout <= 0:
            raise TimeoutError("Inference deadline exceeded")
        result = complete(session, url, prompt, tokens, cache_prompt=True, timeout=timeout, **settings)
        calls.append(dict(wall_seconds=monotonic() - started, **result.get("timings", {})))
        return result["content"]

    if question["question_type"] == "true_false":
        prompt = mcq_prompt(stem, options, contexts, tokenizer, "Chỉ trả lời một chữ cái A hoặc B.")
        started = monotonic()
        timeout = 80 if deadline is None else deadline - started
        if timeout <= 0:
            raise TimeoutError("Inference deadline exceeded")
        result = complete(session, url, prompt, 1, cache_prompt=True, timeout=timeout, n_probs=40)
        calls.append(dict(wall_seconds=monotonic() - started, **result.get("timings", {})))
        top = result.get("completion_probabilities", [{}])[0].get("top_logprobs", [])
        scores = {}
        for item in top:
            letter = item["token"].strip()
            if letter in ("A", "B") and letter not in scores:
                scores[letter] = item["logprob"]
        if scores:
            best = max(scores, key=scores.__getitem__)
            return dict(answers=[best], path="true_false_logit", calls=calls)
        answers = constrained_answer(call, prompt, ("A", "B"), 4)
        return dict(answers=answers, path="true_false", calls=calls)

    instruction = (
        "Đối chiếu lần lượt từng lựa chọn theo câu hỏi và điều kiện đã nêu, viết giải thích ngắn. "
        "Chọn tất cả phương án đúng. Dòng cuối ghi 'Đáp án: ' cùng 2 hoặc 3 chữ cái khác nhau, cách nhau bằng dấu phẩy."
    )
    prompt = mcq_prompt(stem, options, contexts, tokenizer, instruction)
    raw = call(prompt, 320)
    answers = parse_multiple(raw)
    if answers:
        return dict(answers=answers, path="multiple_reason", calls=calls, raw=raw)
    prompt = mcq_prompt(stem, options, contexts, tokenizer, "Chọn tất cả phương án đúng. Chỉ xuất các chữ cái, cách nhau bằng dấu phẩy.")
    choices = tuple(",".join(group) for group in sorted(MULTIPLE_SETS))
    answers = constrained_answer(call, prompt, choices, 12)
    return dict(answers=answers, path="multiple_fallback", calls=calls, raw=raw)


def answer(question, contexts, tokenizer, session, url):
    if question["question_type"] != "single_choice":
        return answer_new_format(question, contexts, tokenizer, session, url)
    from random import Random

    result = predict(question, contexts, tokenizer, session, url, always_second=False, cache_prompt=True)
    order = list("ABCD")
    Random(question["id"]).shuffle(order)
    result["answers"] = [order["ABCD".index(result.pop("pred"))]]
    return result


def load_inputs(input_root):
    rows, seen = [], set()
    for split in ("build", "validation"):
        for item in read_jsonl(input_root / split / "input.jsonl"):
            qid = item["id"]
            if (set(item) != {"id", "question", "options", "question_type"} or qid in seen
                    or set(item["options"]) != set(FORMATS[item["question_type"]])):
                raise ValueError(f"Invalid or repeated input: {qid}")
            seen.add(qid)
            rows.append((split, item))
    return rows


def run(args):
    import numpy as np
    from transformers import AutoTokenizer

    questions = load_inputs(args.inputs)
    print("Loaded", Counter((split, item["question_type"]) for split, item in questions), flush=True)
    started = monotonic()
    model, embedding, gpu = load_embedding(args.models)
    embedding_seconds = monotonic() - started
    started = monotonic()
    retriever, index_status = prepare_index(args.pages, model, embedding, args.index_file, np)
    index_seconds = monotonic() - started
    tokenizer = AutoTokenizer.from_pretrained(args.models / "Qwen3.5-4B", local_files_only=True)
    print(gpu, len(retriever.chunks), index_status, "embedding/index seconds", embedding_seconds, index_seconds, flush=True)

    with llama_server(args, "pilot") as (session, url, startup):
        dump(args.output / "profile.json", dict(gpu=gpu, embedding_seconds=embedding_seconds, index_seconds=index_seconds,
                                                index_status=index_status, chunks=len(retriever.chunks), llama_seconds=startup))
        for mode in args.modes:
            target = args.output / f"{mode}.jsonl"
            with target.with_suffix(".partial").open("x", encoding="utf-8", buffering=1) as stream:
                for position, (split, question) in enumerate(questions, 1):
                    started = monotonic()
                    contexts = retriever.query(question, embedding, np) if mode == "rag" else []
                    retrieval_seconds = monotonic() - started
                    row = answer(question, contexts, tokenizer, session, url)
                    row.update(id=question["id"], split=split, question_type=question["question_type"],
                               elapsed_seconds=monotonic() - started, retrieval_seconds=retrieval_seconds,
                               retrieved=[{field: chunk[field] for field in ("key", "pdf", "kind")} for chunk in contexts])
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    if position % 10 == 0 or position == len(questions):
                        print(mode, position, "/", len(questions), flush=True)
            target.with_suffix(".partial").rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "pages", "index-file", "models", "server", "model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--port", type=int, default=18775)
    parser.add_argument("--modes", nargs="+", choices=("rag", "closed_book"), default=["rag", "closed_book"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
