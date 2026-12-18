"""Kaggle end-to-end and matched latency benchmarks for the industrial RAG."""

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
from random import Random
import re
from statistics import mean, median
import subprocess
import tempfile
from time import monotonic, sleep

from calc_rag_ab import index, options_for
from calc_rag_rules import extended_route, solve, solve_structured
from ocr_rag_ab import DIRECT, REASON, read_jsonl
from rag_cache_index import RetrievalIndex, prepare_index


CONTEXT_LIMIT = 4
PARSED_ANSWER = re.compile(r"[ĐđDd]áp án[^A-D]{0,15}([A-D])\b")
ANSWER_HEADING = re.compile(r"\**[ĐđDd]áp án")
MODES = {
    "control": (True, True, False),
    "early": (False, True, False),
    "no_prefix": (False, False, False),
    "grouped": (False, True, True),
    "rag": (False, True, False),
    "oracle": (False, True, False),
    "oracle_minus_first": (False, True, False),
    "oracle_minus_last": (False, True, False),
    "closed_book": (False, True, False),
}


def dump(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def jsonl(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_embedding(models, device="cuda"):
    import torch
    from sentence_transformers import SentenceTransformer

    model = models / "Vietnamese_Embedding"
    if device == "cpu":
        embedding = SentenceTransformer(str(model), device="cpu", local_files_only=True)
        return model, embedding, "CPU"
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU in the Kaggle notebook")
    embedding = SentenceTransformer(
        str(model), device=device, model_kwargs={"dtype": torch.float16}, local_files_only=True,
    )
    return model, embedding, torch.cuda.get_device_name(device)


def retrieval(args):
    import numpy as np

    started = monotonic()
    model, embedding, gpu = load_embedding(args.models)
    model_ready = monotonic() - started
    datasets = {path.name: read_jsonl(path / "questions.jsonl") for path in args.datasets}
    profiles = {}
    for mode in ("fresh", "first_access", "warm_load") if args.compare_index else ("warm_load",):
        started = monotonic()
        if mode == "fresh":
            retriever = RetrievalIndex.build(args.pages, embedding)
            status = "uncached"
        else:
            retriever, status = prepare_index(args.pages, model, embedding, args.index_file, np)
        profiles[mode] = dict(seconds=monotonic() - started, status=status)
        if mode == "fresh":
            fresh = retriever
    if args.compare_index:
        if retriever.chunks != fresh.chunks or retriever.lexical != fresh.lexical or not np.array_equal(fresh.vectors, retriever.vectors):
            raise RuntimeError("Fresh and cached index contents differ")
    by_dataset = {}
    for name, questions in datasets.items():
        rows = []
        for question in questions:
            started = monotonic()
            contexts = retriever.query(question, embedding, np)
            seconds = monotonic() - started
            rows.append(dict(id=question["id"], contexts=contexts, retrieval_seconds=seconds))
        by_dataset[name] = rows
    verify_count = 0
    if args.compare_index:
        for name, questions in datasets.items():
            for question, row in zip(questions, by_dataset[name], strict=True):
                if fresh.query(question, embedding, np) != row["contexts"]:
                    raise RuntimeError(f"Fresh and cached retrieval differ for {question['id']}")
                verify_count += 1
    # Publish retrieval records only after the two index paths agree.
    for name, rows in by_dataset.items():
        jsonl(args.output / (name + ".jsonl"), rows)
    dump(args.output / "index_profile.json", dict(
        embedding_load_seconds=model_ready, index=profiles, chunks=len(retriever.chunks),
        index_bytes=args.index_file.stat().st_size, verified_queries=verify_count,
        model=str(model), device=gpu,
    ))


@contextmanager
def llama_server(args, mode):
    import requests

    url = f"http://127.0.0.1:{args.port}"
    ctx_size = str(getattr(args, "ctx_size", 18432))
    n_parallel = str(getattr(args, "n_parallel", 3))
    n_gpu_layers = int(getattr(args, "n_gpu_layers", 99))
    device = "none" if n_gpu_layers <= 0 else str(getattr(args, "device", "CUDA0"))
    cmd = [
        str(args.server), "-m", str(args.model),
        "--device", device, "-ngl", str(max(0, n_gpu_layers)),
        "-c", ctx_size, "-np", n_parallel,
        "--host", "127.0.0.1", "--port", str(args.port),
    ]
    projector = getattr(args, "projector", None)
    if projector is not None:
        cmd.extend(["--mmproj", str(projector)])
        if n_gpu_layers <= 0:
            cmd.append("--no-mmproj-offload")
    with (args.output / f"server_{mode}.log").open("w", encoding="utf-8") as log, requests.Session() as session:
        started = monotonic()
        server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=getattr(args, "llama_env", None))
        try:
            for _ in range(120):
                if server.poll() is not None:
                    raise RuntimeError(f"llama-server exited. Inspect {log.name}")
                try:
                    if session.get(url + "/health", timeout=2).ok:
                        break
                except requests.exceptions.RequestException:
                    pass
                sleep(1)
            else:
                raise TimeoutError("llama-server did not become ready")
            yield session, url, monotonic() - started
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


def context_text(contexts, *, numbered=False):
    return "\n---\n".join(
        f"[E{i}]\n{chunk['text']}" if numbered else chunk["text"]
        for i, chunk in enumerate(contexts, start=1)
    )


def fit_context_budget(ranked, baseline, tokenizer):
    """Keep whole chunks under the baseline question's character and token counts."""
    reference = context_text(baseline)
    char_limit = len(reference)
    token_limit = len(tokenizer.encode(reference, add_special_tokens=False))
    selected = []
    seen = set()
    for chunk in (*ranked, *baseline):
        if chunk["key"] in seen:
            continue
        seen.add(chunk["key"])
        proposal = context_text([*selected, chunk])
        if len(proposal) <= char_limit and len(tokenizer.encode(proposal, add_special_tokens=False)) <= token_limit:
            selected.append(chunk)
            if len(selected) == CONTEXT_LIMIT:
                break
    return selected or baseline


def mcq_prompt(stem, opts, contexts, tokenizer, instruction, *, numbered=False):
    book = context_text(contexts, numbered=numbered)
    prompt = ("Trích sách:\n" + book + "\n\n" if contexts else "") + "Câu hỏi trắc nghiệm: " + stem + "\n"
    prompt += "\n".join(f"{letter}. {value}" for letter, value in opts.items()) + "\n"
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt + instruction}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def complete(session, url, prompt, count, *, cache_prompt, timeout=200, **extra):
    response = session.post(url + "/completion", json=dict(
        prompt=prompt, n_predict=count, temperature=0, cache_prompt=cache_prompt, **extra,
    ), timeout=timeout)
    response.raise_for_status()
    result = response.json()
    if not isinstance(result, dict):
        raise ValueError("Expected a completion object from llama-server")
    return result


def letter_scores(tokens):
    scores = {}
    for item in tokens:
        letter = item["token"].strip()
        if len(letter) == 1 and letter in "ABCD" and letter not in scores:
            scores[letter] = math.exp(item["logprob"])
    return [scores.get(letter, 0.0) for letter in "ABCD"]


def predict(question, contexts, tokenizer, session, url, *, always_second, cache_prompt,
            preserve_order=False, deadline=None, numbered=False):
    stem = question["question"]
    opts = question["options"] if preserve_order else options_for(question)
    started = monotonic()
    candidate = solve(stem, opts, contexts) or solve_structured(stem, opts, contexts)
    if candidate:
        return dict(pred=candidate.choice, solver=asdict(candidate), path="calculator",
                    seconds=monotonic() - started, calls=[])
    routed = extended_route(stem, opts)
    template = mcq_prompt(stem, opts, contexts, tokenizer, REASON if routed else DIRECT,
                          numbered=numbered and not routed)
    calls = []

    def completion(text, count, kind, **extra):
        request_started = monotonic()
        timeout = 200 if deadline is None else deadline - request_started
        if timeout <= 0:
            raise TimeoutError("Inference deadline exceeded")
        result = complete(session, url, text, count, cache_prompt=cache_prompt, timeout=timeout, **extra)
        if "timings" not in result:
            raise RuntimeError(f"Missing timings in {kind} completion")
        calls.append(dict(kind=kind, wall_ms=1000 * (monotonic() - request_started), **result["timings"]))
        return result

    raw, parsed, probabilities = None, None, None
    if routed:
        raw = completion(template, 640, "reason")["content"]
        matches = PARSED_ANSWER.findall(raw)
        parsed = matches[-1] if matches else None
    if not parsed or always_second:
        body = (ANSWER_HEADING.split(raw)[0] if parsed else raw) if routed else None
        text = template + body.rstrip() + "\n\nĐáp án: " if routed else template
        tokens = completion(text, 1, "letter", n_probs=40)["completion_probabilities"][0]["top_logprobs"]
        probabilities = letter_scores(tokens)
        total = sum(probabilities) or 1.0
        probabilities = [probability / total for probability in probabilities]
    chosen = parsed or "ABCD"[max(range(4), key=probabilities.__getitem__)]
    return dict(pred=chosen, path="reason" if routed else "direct", parsed=parsed,
                raw=raw, p=probabilities, calls=calls, seconds=monotonic() - started)


def inference(args):
    from transformers import AutoTokenizer

    questions = index(args.data / "questions.jsonl")
    gold = index(args.data / "gold.jsonl")
    if questions.keys() != gold.keys():
        raise ValueError("Question and gold IDs differ")
    contexts = index(args.contexts) if args.contexts else {}
    if contexts and questions.keys() != contexts.keys():
        raise ValueError("Question and retrieval IDs differ")
    if not contexts and any(not (mode.startswith("oracle") or mode == "closed_book") for mode in args.modes):
        raise ValueError("RAG requires retrieved contexts")
    if args.multi_page_only:
        questions = {qid: q for qid, q in questions.items() if len(gold[qid]["pdf_pages"]) > 1}
    if not questions:
        raise ValueError("No questions selected")
    tokenizer = AutoTokenizer.from_pretrained(args.models / "Qwen3.5-4B", local_files_only=True)
    for mode in args.modes:
        always_second, cache_prompt, grouped = MODES[mode]
        ordered_ids = list(questions)
        if grouped:
            ordered_ids.sort(key=lambda qid: contexts[qid]["contexts"][0]["text"])
        target = args.output / f"{mode}.jsonl"
        if target.exists():
            raise FileExistsError(f"Choose a new output directory for replay: {target}")
        diagnostic = mode.startswith("oracle") or mode == "closed_book"
        # Per-row scores are joined only after the prediction. Oracle evidence is
        # supplied explicitly as a separate diagnostic mode.
        rows = {}
        with llama_server(args, mode) as (session, url, startup), target.with_suffix(".partial").open(
            "w", encoding="utf-8", buffering=1,
        ) as progress:
            for position, qid in enumerate(ordered_ids, start=1):
                g = gold[qid]
                if mode.startswith("oracle"):
                    evidence = g["evidence"]
                    if mode == "oracle_minus_first":
                        evidence = evidence[1:]
                    elif mode == "oracle_minus_last":
                        evidence = evidence[:-1]
                    selected = [
                        dict(key=item["id"], pdf=item["pdf"], kind=item["modality"], text=item["fact"])
                        for item in evidence
                    ]
                elif mode == "closed_book":
                    selected = []
                else:
                    selected = contexts[qid]["contexts"]
                row = predict(questions[qid], selected, tokenizer, session, url, always_second=always_second, cache_prompt=cache_prompt)
                order = list("ABCD")
                Random(qid).shuffle(order)
                expected = "ABCD"[order.index(g["answer"])]
                retrieval_seconds = 0 if diagnostic else contexts[qid].get("retrieval_seconds", 0)
                predicted_pages = {chunk["pdf"] for chunk in selected}
                expected_pages = set(g["pdf_pages"])
                row.update(id=qid, gold=expected, ok=row["pred"] == expected, type=g["type"],
                           split=g.get("split", "regression"), chapter=g["chapter"], position=position,
                           retrieval_seconds=retrieval_seconds, llm_and_retrieval_seconds=row["seconds"] + retrieval_seconds,
                           retrieved_keys=[chunk["key"] for chunk in selected], pages_any=bool(predicted_pages & expected_pages),
                           pages_all=expected_pages <= predicted_pages)
                rows[qid] = row
                progress.write(json.dumps(row, ensure_ascii=False) + "\n")
                if position % 20 == 0 or position == len(questions):
                    print(mode, position, len(questions), "correct", sum(item["ok"] for item in rows.values()), flush=True)
        jsonl(target, (rows[qid] for qid in questions))
        target.with_suffix(".partial").unlink()
        dump(args.output / f"{mode}_startup.json", {"seconds": startup})


def describe(samples):
    return dict(mean=mean(samples), median=median(samples), p95=sorted(samples)[math.ceil(0.95 * len(samples)) - 1])


def cold_ids(trial):
    in_run_order = sorted(trial.values(), key=lambda row: row["position"])
    first_llm = next((row["id"] for row in in_run_order if row["calls"]), in_run_order[0]["id"])
    return {in_run_order[0]["id"], first_llm}


def metrics(rows, excluded):
    warm = [row for row in rows if row["id"] not in excluded] or rows
    calls = [call for row in warm for call in row["calls"]]
    return {
        "correct": sum(row["ok"] for row in rows), "count": len(rows),
        "warm_count": len(warm), "latency_seconds": describe([row["llm_and_retrieval_seconds"] for row in warm]),
        "retrieval_seconds": describe([row["retrieval_seconds"] for row in warm]),
        "paths": dict(Counter(row["path"] for row in rows)), "calls_warm": len(calls),
        "warm_rows_per_second": len(warm) / sum(row["llm_and_retrieval_seconds"] for row in warm),
        "prefill_ms_warm": sum(call.get("prompt_ms", 0) for call in calls),
        "decode_ms_warm": sum(call.get("predicted_ms", 0) for call in calls),
        "first_call_cache_tokens_warm": sum(row["calls"][0].get("cache_n", 0) for row in warm if row["calls"]),
        "first_call_prompt_tokens_warm": sum(row["calls"][0].get("prompt_n", 0) for row in warm if row["calls"]),
        "pages_any": sum(row["pages_any"] for row in rows), "pages_all": sum(row["pages_all"] for row in rows),
    }


def summarize(args):
    trials = {mode: index(args.output / f"{mode}.jsonl") for mode in args.modes}
    summary = {}
    baseline = trials[args.modes[0]]
    excluded = set().union(*(cold_ids(trial) for trial in trials.values()))
    for mode, trial in trials.items():
        if trial.keys() != baseline.keys():
            raise ValueError(f"Different evaluation sets for {mode}")
        rows = list(trial.values())
        report = metrics(rows, excluded)
        report["excluded_from_warm_timing"] = sorted(excluded)
        report["startup_s"] = json.loads((args.output / f"{mode}_startup.json").read_text())["seconds"]
        report["prediction_changes"] = [qid for qid in trial if trial[qid]["pred"] != baseline[qid]["pred"]]
        report["recovered"] = [qid for qid in trial if trial[qid]["ok"] and not baseline[qid]["ok"]]
        report["regressed"] = [qid for qid in trial if not trial[qid]["ok"] and baseline[qid]["ok"]]
        for field in ("split", "type", "chapter"):
            report[field] = {
                value: dict(correct=sum(row["ok"] for row in rows if row[field] == value),
                            count=sum(row[field] == value for row in rows),
                            pages_all=sum(row["pages_all"] for row in rows if row[field] == value))
                for value in sorted({row[field] for row in rows})
            }
        summary[mode] = report
    dump(args.output / "metrics.json", summary)


def predict_live(args):
    """Answer questions without gold data or previously retrieved question contexts."""
    import numpy as np
    from transformers import AutoTokenizer

    model, embedding, gpu = load_embedding(args.models)
    retriever, status = prepare_index(args.pages, model, embedding, args.index_file, np)
    print(f"{gpu}, {len(retriever.chunks)} chunks, corpus index {status}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.models / "Qwen3.5-4B", local_files_only=True)
    questions = index(args.questions)
    if args.adaptive:
        from rag_adaptive import run_adaptive

        run_adaptive(args, questions, retriever, embedding, np, tokenizer, status)
        return
    target = args.output / "predictions.jsonl"
    if target.exists():
        raise FileExistsError(target)
    fd, temp_path = tempfile.mkstemp(dir=args.output, prefix="predictions.", suffix=".partial")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out, llama_server(args, "predict") as (session, url, startup):
            for qid, question in questions.items():
                started = monotonic()
                contexts = retriever.query(question, embedding, np)
                row = predict(question, contexts, tokenizer, session, url, always_second=False,
                              cache_prompt=not args.no_prefix)
                # Map the shuffled position back to the original option letter.
                order = list("ABCD")
                Random(qid).shuffle(order)
                answer = order["ABCD".index(row["pred"])]
                out.write(json.dumps(dict(id=qid, answer=answer, seconds=monotonic() - started)) + "\n")
        os.link(temp_path, target)
    finally:
        Path(temp_path).unlink(missing_ok=True)
    dump(args.output / "predict_startup.json", dict(llama_seconds=startup, index=status))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    retrieve = subs.add_parser("retrieve")
    retrieve.add_argument("--datasets", nargs="+", type=Path, required=True)
    retrieve.add_argument("--compare-index", action="store_true")
    infer = subs.add_parser("infer")
    infer.add_argument("--data", type=Path, required=True)
    infer.add_argument("--contexts", type=Path)
    infer.add_argument("--multi-page-only", action="store_true")
    live = subs.add_parser("predict")
    live.add_argument("--questions", type=Path, required=True)
    live.add_argument("--no-prefix", action="store_true")
    live.add_argument("--adaptive", action="store_true", help="Publish fast answers and review selected questions within a budget")
    live.add_argument("--review-budget-seconds", type=float, default=15.0, help="Total review budget after the fast pass")
    live.add_argument("--review-timeout-seconds", type=float, default=3.0, help="Maximum request timeout per review")
    live.add_argument("--draft-timeout-seconds", type=float, default=15.0, help="Maximum request timeout per fast answer")
    for sub in (retrieve, live):
        sub.add_argument("--pages", type=Path, required=True)
        sub.add_argument("--index-file", type=Path, required=True)
    for sub in (retrieve, infer, live):
        sub.add_argument("--models", type=Path, required=True)
    for sub in (infer, live):
        sub.add_argument("--server", type=Path, required=True)
        sub.add_argument("--model", type=Path, required=True)
        sub.add_argument("--port", type=int, default=18775)
    analyze = subs.add_parser("summarize")
    score = subs.add_parser("score-adaptive", help="Compare early and final answers against offline labels")
    score.add_argument("--run", type=Path, required=True)
    score.add_argument("--gold", type=Path, required=True)
    for sub in (infer, analyze):
        sub.add_argument("--modes", nargs="+", choices=MODES, required=True)
    for sub in (retrieve, infer, analyze, live):
        sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "score-adaptive":
        from rag_adaptive import score_adaptive

        score_adaptive(args)
        return
    if args.command == "predict" and (
        not all(math.isfinite(value) for value in (args.review_budget_seconds, args.review_timeout_seconds, args.draft_timeout_seconds))
        or args.review_budget_seconds < 0 or min(args.review_timeout_seconds, args.draft_timeout_seconds) <= 0
    ):
        parser.error("Review budget must be finite and nonnegative. Request timeouts must be finite and positive.")
    args.output.mkdir(parents=True, exist_ok=True)
    {"retrieve": retrieval, "infer": inference, "summarize": summarize, "predict": predict_live}[args.command](args)


if __name__ == "__main__":
    main()
