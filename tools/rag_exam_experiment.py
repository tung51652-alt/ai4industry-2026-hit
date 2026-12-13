"""Compare retrieval and answer policies against the fixed RAG baseline."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
from time import monotonic

from requests import RequestException

from ocr_rag_ab import read_jsonl
from rag_adaptive import anchored_context, caption_pages
from rag_cache_eval import CONTEXT_LIMIT, complete, dump, fit_context_budget, llama_server, load_embedding, mcq_prompt, predict
from rag_cache_index import prepare_index
from rag_exam_policy import balanced_multiple, evidence_multiple, verify_single
from rag_numeric_probe import solve_exam_numeric
from rag_pilot_eval import FORMATS, MULTIPLE_SETS, VERDICT_MASKS, answer_new_format, compact_multiple, constrained_answer


MULTI_MODES = ("legacy", "direct", "verdict", "justify", "balanced", "evidence")
ANSWER_SETS = tuple(",".join(letters) for letters in sorted(MULTIPLE_SETS))
MICRO_PROMPTS = {
    "direct": "Đối chiếu độc lập cả bốn lựa chọn với đề và trích sách. Chọn tất cả phương án thỏa yêu cầu. "
              "Chỉ ghi các chữ cái đúng theo thứ tự A, B, C, D, cách nhau bằng dấu phẩy.",
    "verdict": "Xét từng phương án độc lập theo đúng yêu cầu của câu hỏi. Viết đúng 4 ký tự 0 hoặc 1 "
               "ứng với A, B, C, D theo thứ tự. Mỗi ký tự là 1 nếu phương án được chọn, 0 nếu bị loại. "
               "Chỉ ghi 4 ký tự liền nhau.",
}


def multiple_compact(question, contexts, tokenizer, session, url, mode, deadline):
    if mode == "justify":
        try:
            return compact_multiple(question, contexts, tokenizer, session, url, deadline=deadline)
        except ValueError:
            fallback = answer_new_format(question, contexts, tokenizer, session, url, deadline=deadline)
            return dict(fallback, path="multiple_justify_fallback")

    choices = ANSWER_SETS if mode == "direct" else VERDICT_MASKS
    prompt = mcq_prompt(question["question"], question["options"], contexts, tokenizer, MICRO_PROMPTS[mode])
    calls = []

    def call(text, tokens, **settings):
        start = monotonic()
        remaining = deadline - start
        if remaining <= 0:
            raise TimeoutError("Inference deadline exceeded")
        result = complete(session, url, text, tokens, cache_prompt=True, timeout=remaining, **settings)
        calls.append(dict(wall_seconds=monotonic() - start, **result.get("timings", {})))
        return result["content"]

    proposed = constrained_answer(call, prompt, choices, 12)
    answers = proposed if mode == "direct" else [letter for letter, bit in zip("ABCD", proposed[0], strict=True) if bit == "1"]
    return {"answers": answers, "path": f"multiple_{mode}", "calls": calls}


def answer(question, contexts, tokenizer, session, url, multi, *, verify_margin=None, numeric_probe=False):
    deadline = monotonic() + 82
    kind = question["question_type"]
    if kind == "single_choice":
        if numeric_probe:
            solved = solve_exam_numeric(question, contexts)
            if solved is not None:
                return dict(answers=[solved.choice], path="calculator_grounded", solver=asdict(solved), calls=[])
        result = predict(question, contexts, tokenizer, session, url, always_second=False,
                         cache_prompt=True, preserve_order=True, deadline=deadline, numbered=verify_margin is not None)
        if verify_margin is not None:
            result = verify_single(question, contexts, tokenizer, session, url, result, deadline=deadline,
                                   threshold=verify_margin)
        return dict(result, answers=[result["pred"]])
    if kind == "true_false" or multi == "legacy":
        return answer_new_format(question, contexts, tokenizer, session, url, deadline=deadline)
    if multi == "balanced":
        return balanced_multiple(question, contexts, tokenizer, session, url, deadline=deadline)
    if multi == "evidence":
        return evidence_multiple(question, contexts, tokenizer, session, url, deadline=deadline)
    return multiple_compact(question, contexts, tokenizer, session, url, multi, deadline)


def load_questions(path):
    seen = set()
    for item in read_jsonl(path):
        if (
            set(item) != {"id", "question", "options", "question_type"}
            or item["id"] in seen
            or set(item["options"]) != set(FORMATS[item["question_type"]])
        ):
            raise ValueError(f"Invalid question: {item['id']}")
        seen.add(item["id"])
        yield item


def alternatives(question, default, anchored, plan, *, cards_context=None, verify_margin=None, numeric_probe=False):
    kind = question["question_type"]
    if plan is None:
        yield "baseline", default, "legacy"
        if kind == "multiple_choice":
            yield "multi_direct", default, "direct"
            yield "multi_verdict", default, "verdict"
        if anchored != default:
            yield "caption_anchor", anchored, "legacy"
        return
    context = cards_context if cards_context is not None else anchored if plan["anchors"] else default
    chosen = ("candidate", context, plan["multiple"])
    control = ("baseline", default, "legacy")
    changes_answer = ((kind == "multiple_choice" and plan["multiple"] != "legacy")
                      or (kind == "single_choice" and (numeric_probe or verify_margin is not None)))
    if context == default and not changes_answer:
        yield control
        yield "candidate", None, "legacy"
        return
    yield control
    yield chosen


def run(args):
    import numpy as np
    from transformers import AutoTokenizer

    plan = json.loads(args.plan.read_text()) if args.plan else None
    if plan is not None and (not isinstance(plan, dict) or set(plan) != {"anchors", "multiple"}
                             or not isinstance(plan["anchors"], bool)
                             or plan["multiple"] not in MULTI_MODES):
        raise ValueError("Invalid experiment plan")
    numeric_probe = getattr(args, "numeric_probe", False)
    if numeric_probe or args.structured_cards is not None or args.verify_margin is not None or args.multiple_mode is not None:
        plan = plan or {"anchors": False, "multiple": "legacy"}
    if args.multiple_mode is not None:
        plan["multiple"] = args.multiple_mode
    if args.structured_cards is not None and plan["anchors"]:
        raise ValueError("Run caption anchoring and structured cards as separate retrieval variants")
    cards_path = None
    if args.structured_cards is not None:
        cards_path = args.cards_index_file or args.index_file.with_name(args.index_file.name + ".cards.zip")
        paths = (cards_path, args.index_file, args.structured_cards, args.pages, args.questions)
        if len({path.resolve() for path in paths}) != len(paths):
            raise ValueError("Cards index, baseline index and source files must have distinct paths")
    questions = list(load_questions(args.questions))
    selected = questions[args.shard::args.shards]
    started = monotonic()
    model, embedding, gpu = load_embedding(args.models)
    model_seconds = monotonic() - started
    started = monotonic()
    retriever, state = prepare_index(args.pages, model, embedding, args.index_file, np)
    index_seconds = monotonic() - started
    cards_index = None
    if cards_path is not None:
        started = monotonic()
        cards_index, cards_state = prepare_index(args.pages, model, embedding, cards_path, np,
                                                 structured_cards=args.structured_cards)
        cards_profile = {"index": cards_state, "index_s": monotonic() - started, "chunks": len(cards_index.chunks)}
    else:
        cards_profile = None
    tokenizer = AutoTokenizer.from_pretrained(args.models / "Qwen3.5-4B", local_files_only=True)
    by_page = defaultdict(list)
    for chunk in retriever.chunks:
        by_page[chunk.pdf].append(chunk)
    captions = caption_pages(read_jsonl(args.pages))
    print(gpu, "index", state, "chunks", len(retriever.chunks), "questions", len(selected), flush=True)

    warmup = {
        "id": "warm-up", "question_type": "true_false",
        "question": "Trong Modbus, có địa chỉ dùng để gửi đồng loạt.",
        "options": {"A": "Đúng", "B": "Sai"},
    }
    with llama_server(args, "exam") as (session, url, startup):
        warm_started = monotonic()
        answer(warmup, retriever.query(warmup, embedding, np), tokenizer, session, url, "legacy")
        dump(args.output / "profile.json", {
            "gpu": gpu, "llama_startup_s": startup, "embedding_load_s": model_seconds,
            "index_s": index_seconds, "warmup_s": monotonic() - warm_started,
            "index": state, "questions": len(selected), "caption_count": len(captions),
            "plan": plan, "structured_cards": cards_profile, "verify_margin": args.verify_margin,
            "numeric_probe": numeric_probe,
        })
        with (args.output / "rows.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
            for position, question in enumerate(selected):
                started = monotonic()
                ranked = retriever.query(question, embedding, np, limit=8)
                base = ranked[:CONTEXT_LIMIT]
                baseline_retrieval_s = monotonic() - started
                started = monotonic()
                anchored = anchored_context(question["question"], ranked, by_page, captions)
                caption_s = monotonic() - started
                changed = anchored != base
                cards_context = None
                cards_s = 0
                if cards_index is not None:
                    started = monotonic()
                    proposed = cards_index.query(question, embedding, np, limit=CONTEXT_LIMIT)
                    cards_context = fit_context_budget(proposed, base, tokenizer)
                    cards_s = monotonic() - started
                trials = list(alternatives(question, base, anchored, plan, cards_context=cards_context,
                                           verify_margin=args.verify_margin, numeric_probe=numeric_probe))
                if position % 2 and all(contexts is not None for _, contexts, _ in trials):
                    trials.reverse()
                baseline_row = None
                for variant, contexts, multi in trials:
                    retrieval_s = baseline_retrieval_s
                    if variant == "candidate" and cards_index is not None:
                        # The experimental cap and any backfill use the paired baseline context.
                        retrieval_s += cards_s
                    elif variant == "caption_anchor" or variant == "candidate" and plan["anchors"]:
                        retrieval_s += caption_s
                    if contexts is None:
                        extra = retrieval_s - baseline_retrieval_s
                        row = dict(baseline_row, variant=variant, reused=True,
                                   elapsed_s=baseline_row["elapsed_s"] + extra,
                                   retrieval_s=baseline_row["retrieval_s"] + extra)
                    else:
                        started = monotonic()
                        try:
                            margin = args.verify_margin if variant == "candidate" else None
                            row = answer(question, contexts, tokenizer, session, url, multi, verify_margin=margin,
                                         numeric_probe=numeric_probe and variant == "candidate")
                        except (ValueError, KeyError, RequestException, TimeoutError) as exc:
                            row = {"answers": [], "path": "error", "calls": [], "error": type(exc).__name__}
                        inference_s = monotonic() - started
                        row.update(
                            id=question["id"], format=question["question_type"], variant=variant, reused=False,
                            contexts=[{name: c[name] for name in ("key", "pdf", "kind")} for c in contexts],
                            elapsed_s=retrieval_s + inference_s,
                            inference_s=inference_s, retrieval_s=retrieval_s,
                            caption_changed=changed,
                        )
                        if variant == "baseline":
                            baseline_row = row
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                if (position + 1) % 10 == 0 or position + 1 == len(selected):
                    print(f"{position + 1}/{len(selected)}", flush=True)
    dump(args.output / "done.json", {"questions": len(selected)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("questions", "pages", "index-file", "models", "server", "model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--structured-cards", type=Path, help="JSONL added only to the candidate index")
    parser.add_argument("--cards-index-file", type=Path, help="Separate candidate index cache")
    parser.add_argument("--verify-margin", type=float, help="Candidate single-choice review threshold, e.g. 0.5")
    parser.add_argument("--numeric-probe", action="store_true", help="Try the grounded calculator on candidate single-choice questions")
    parser.add_argument("--multiple-mode", choices=MULTI_MODES, help="Candidate multiple-choice policy")
    parser.add_argument("--shard", default=0, type=int)
    parser.add_argument("--shards", default=1, type=int)
    parser.add_argument("--port", default=18776, type=int)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("Expected 0 <= shard < shards")
    if args.verify_margin is not None and not 0 < args.verify_margin <= 1:
        parser.error("--verify-margin must be in (0, 1]")
    if args.cards_index_file is not None and args.structured_cards is None:
        parser.error("--cards-index-file requires --structured-cards")
    args.output.mkdir(parents=True, exist_ok=False)
    run(args)


if __name__ == "__main__":
    main()
