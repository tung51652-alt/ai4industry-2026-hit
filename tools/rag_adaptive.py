"""Run a fast, grounded MCQ pass before a budgeted review of uncertain answers."""

from collections import Counter, defaultdict
import json
import os
from pathlib import Path
from random import Random
import re
import tempfile
from time import monotonic
import unicodedata

from requests import RequestException

from calc_rag_ab import index, options_for
from calc_rag_rules import extended_route, solve, solve_structured
from ocr_rag_ab import DIRECT, bm25_terms, read_jsonl
from rag_cache_eval import complete, describe, dump, letter_scores, llama_server, mcq_prompt


LABEL = re.compile(r"\b(bang|hinh)\s+(\d+)\s*[.]\s*(\d+)\b")
CAPTION = re.compile(LABEL.pattern + r"\s*[:.\-–]")
VISUAL = re.compile(r"\b(bảng|sơ đồ|đồ thị|biểu đồ|hình vẽ|hình minh họa)\b", re.I)
MULTI = re.compile(r"\b(lan luot|dong thoi|ket hop|doi chieu|ca hai|tuong ung)\b")
NEGATION = re.compile(r"\b(ngoai tru|khong dung|khong phu hop|khong chinh xac)\b")
REVIEW_EVIDENCE = re.compile(r"(?im)^\s*\*{0,2}Căn cứ\s*:\s*\*{0,2}\s*\[(\d+)\]")
REVIEW_ANSWER = re.compile(r"(?i)\*{0,2}Đáp án\s*:\s*\*{0,2}\s*([ABCD])\s*\*{0,2}\s*[.]?")
REVIEW_PROMPT = (
    "Đối chiếu trích sách và điều kiện trong đề. Giải thích tối đa 45 từ. "
    "Ghi một dòng Căn cứ: [số đoạn] và dòng cuối Đáp án: <chữ cái>."
)
LOW_MARGIN = 0.45
LOW_LETTER_MASS = 0.20
REVIEW_MAX_TOKENS = 128


def unaccent(text):
    return "".join(
        char for char in unicodedata.normalize("NFKD", text.casefold().replace("đ", "d"))
        if not unicodedata.combining(char)
    )


def source_labels(text):
    return set(LABEL.findall(unaccent(text)))


def caption_pages(pages):
    """Map an exact figure/table number to pages with a standalone OCR caption."""
    occurrences = defaultdict(set)
    for page in pages:
        for line in page["text"].splitlines():
            match = CAPTION.match(unaccent(line.lstrip()))
            if match:
                occurrences[match.groups()].add(page["pdf"])
    return {label: next(iter(pages)) for label, pages in occurrences.items() if len(pages) == 1}


def anchored_context(stem, ranked, chunks_by_page, anchors):
    """Retain four slots and use at most two for explicitly requested captions."""
    selected = ranked[:4]
    required = {}
    for label in dict.fromkeys(LABEL.findall(unaccent(stem))):
        page = anchors.get(label)
        if page is None:
            continue
        kind = "table" if label[0] == "bang" else "text"
        candidates = [
            chunk for chunk in chunks_by_page.get(page, ())
            if chunk.kind == kind and label in source_labels(chunk.text)
        ]
        if not candidates and kind == "table":
            candidates = [
                chunk for chunk in chunks_by_page.get(page, ())
                if chunk.kind == "text" and label in source_labels(chunk.text)
            ]
        if len(candidates) > 1:
            # The original OCR renderer assigns all captions on a page to every
            # table when it cannot tell their ownership apart.
            keys = {chunk.key for chunk in candidates}
            matched = next((chunk for chunk in ranked if chunk["key"] in keys), None)
            if matched:
                candidates = [chunk for chunk in candidates if chunk.key == matched["key"]]
            elif kind == "table":
                continue
        if not candidates:
            continue
        candidate = candidates[0]
        required[candidate.key] = dict(key=candidate.key, pdf=page, kind=candidate.kind, text=candidate.render(True))
        if len(required) == 2:
            break
    present = {chunk["key"] for chunk in selected}
    additions = [chunk for key, chunk in required.items() if key not in present]
    while len(selected) + len(additions) > 4:
        removable = max(i for i, chunk in enumerate(selected) if chunk["key"] not in required)
        selected.pop(removable)
    return selected + additions


def review_context(draft, ranked):
    """Give review the same first four and at most two distinct extra pages."""
    pages = {chunk["pdf"] for chunk in draft}
    result = list(draft)
    for chunk in ranked:
        if chunk["pdf"] not in pages:
            result.append(chunk)
            pages.add(chunk["pdf"])
        if len(result) == 6:
            break
    return result


def evidence_guess(opts, contexts):
    terms = {letter: set(bm25_terms(value)) for letter, value in opts.items()}
    common = set.intersection(*terms.values())
    evidence = Counter(bm25_terms(" ".join(chunk["text"] for chunk in contexts)))
    return max(opts, key=lambda letter: sum(bool(evidence[token]) for token in terms[letter] - common))


def solve_mcq(stem, opts, contexts):
    return solve(stem, opts, contexts) or solve_structured(stem, opts, contexts)


def numbered_context(contexts):
    return [dict(chunk, text=f"[{i}] {chunk['text']}") for i, chunk in enumerate(contexts, start=1)]


def draft_answer(stem, opts, contexts, call):
    solved = solve_mcq(stem, opts, contexts)
    if solved:
        return solved.choice, "calculator", 1.0, 1.0
    try:
        response = call(stem, opts, numbered_context(contexts), DIRECT, 1, n_probs=40)
        steps = response.get("completion_probabilities") or []
        scores = letter_scores(steps[0].get("top_logprobs", ()) if steps else ())
        mass = sum(scores)
        if mass:
            first, second, *_ = sorted(scores, reverse=True)
            return "ABCD"[scores.index(first)], "direct", (first - second) / mass, mass
        token = response.get("content", "").strip().upper()
        if len(token) == 1 and token in "ABCD":
            return token, "direct_token", 0.0, 0.0
    except (RequestException, TimeoutError, ValueError, KeyError, TypeError):
        pass
    return evidence_guess(opts, contexts), "lexical_fallback", 0.0, 0.0


def risk_flags(stem, opts, path, margin, mass):
    if path == "calculator":
        return ()
    plain = unaccent(stem)
    flags = []
    if path == "lexical_fallback":
        flags.append("fallback")
    if margin < LOW_MARGIN or mass < LOW_LETTER_MASS:
        flags.append("low_margin_or_mass")
    if extended_route(stem, opts):
        flags.append("calculation")
    if VISUAL.search(stem) or LABEL.search(plain):
        flags.append("visual_or_table")
    if MULTI.search(plain):
        flags.append("multi_condition")
    if NEGATION.search(plain):
        flags.append("polarity")
    return tuple(flags)


def review_answer(stem, opts, contexts, call):
    solved = solve_mcq(stem, opts, contexts)
    if solved:
        return solved.choice, "calculator"
    result = call(stem, opts, numbered_context(contexts), REVIEW_PROMPT, REVIEW_MAX_TOKENS)
    lines = [line.strip() for line in result.get("content", "").splitlines() if line.strip()]
    answer = REVIEW_ANSWER.fullmatch(lines[-1]) if lines else None
    evidence = REVIEW_EVIDENCE.search("\n".join(lines[:-1]))
    if answer and evidence and 1 <= int(evidence[1]) <= len(contexts):
        return answer[1].upper(), "model_citation"
    return None, "unverified_review"


def atomic_answers(path, answers):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=".answers-", encoding="utf-8", delete=False) as output:
        temporary = Path(output.name)
        try:
            for qid, answer in answers.items():
                output.write(json.dumps(dict(id=qid, answer=answer), ensure_ascii=False) + "\n")
            output.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def run_adaptive(args, questions, retriever, embedding, np, tokenizer, index_status):
    anchors = caption_pages(read_jsonl(args.pages))
    chunks_by_page = defaultdict(list)
    for chunk in retriever.chunks:
        chunks_by_page[chunk.pdf].append(chunk)
    target = args.output / "predictions.jsonl"
    if target.exists():
        raise FileExistsError(target)
    answers, pending = {}, []
    counts = Counter()
    with (args.output / "quick_predictions.jsonl").open("x", encoding="utf-8", buffering=1) as quick, (
        args.output / "adaptive_trace.jsonl"
    ).open("x", encoding="utf-8", buffering=1) as trace, llama_server(args, "adaptive") as (session, url, startup):
        def record(event, **fields):
            trace.write(json.dumps(dict(event=event, **fields), ensure_ascii=False) + "\n")

        def ask(stem, opts, contexts, instruction, count, *, timeout, **extra):
            prompt = mcq_prompt(stem, opts, contexts, tokenizer, instruction)
            return complete(session, url, prompt, count, cache_prompt=not args.no_prefix, timeout=timeout, **extra)

        pass_started = monotonic()
        for qid, question in questions.items():
            started = monotonic()
            stem, opts = question["question"], options_for(question)
            order = list("ABCD")
            Random(qid).shuffle(order)
            ranked = retriever.query(question, embedding, np, limit=12)
            context = anchored_context(stem, ranked, chunks_by_page, anchors)
            choice, path, margin, mass = draft_answer(
                stem, opts, context,
                lambda *a, **kw: ask(*a, timeout=args.draft_timeout_seconds, **kw),
            )
            answer = order["ABCD".index(choice)]
            answers[qid] = answer
            quick.write(json.dumps(dict(id=qid, answer=answer), ensure_ascii=False) + "\n")
            flags = risk_flags(stem, opts, path, margin, mass)
            record("draft", id=qid, answer=answer, path=path, flags=flags, margin=margin, letter_mass=mass,
                   seconds=monotonic() - started, contexts=[c["key"] for c in context])
            counts[path] += 1
            if flags:
                pending.append((qid, stem, opts, order, context, ranked, flags, margin))

        # Publish a whole-batch snapshot before spending any review time.
        atomic_answers(target, answers)
        fast_seconds = monotonic() - pass_started
        print(f"Published {len(answers)} fast answers in {fast_seconds:.2f}s", flush=True)
        review_started = monotonic()
        deadline = review_started + args.review_budget_seconds
        # Failures first, then low-confidence answers, then specialist checks.
        pending.sort(key=lambda row: ("fallback" not in row[6], "low_margin_or_mass" not in row[6], row[7]))
        for qid, stem, opts, order, context, ranked, _, _ in pending:
            started = monotonic()
            request_deadline = min(deadline, started + args.review_timeout_seconds)
            timeout = request_deadline - started
            if timeout < 0.25:
                break
            counts["review_attempted"] += 1
            expanded = review_context(context, ranked)
            try:
                choice, status = review_answer(
                    stem, opts, expanded, lambda *a: ask(*a, timeout=timeout),
                )
            except (RequestException, TimeoutError, ValueError, KeyError, TypeError):
                choice, status = None, "review_error"
            if monotonic() > request_deadline:
                choice, status = None, "late_review"
            if choice:
                new_answer = order["ABCD".index(choice)]
                if new_answer != answers[qid]:
                    counts["review_changed"] += 1
                    answers[qid] = new_answer
            record("review", id=qid, answer=answers[qid], status=status, seconds=monotonic() - started,
                   contexts=[c["key"] for c in expanded])
        if counts["review_changed"]:
            atomic_answers(target, answers)
        review_seconds = monotonic() - review_started

    dump(args.output / "adaptive_summary.json", dict(
        questions=len(answers), index=index_status, llama_startup_seconds=startup, fast_seconds=fast_seconds,
        review_seconds=review_seconds, review_budget_seconds=args.review_budget_seconds,
        eligible_for_review=len(pending), counts=dict(counts),
    ))


def score_adaptive(args):
    gold = index(args.gold)
    draft = index(args.run / "quick_predictions.jsonl")
    final = index(args.run / "predictions.jsonl")
    if not draft or draft.keys() != final.keys() or not draft.keys() <= gold.keys():
        raise ValueError("Draft, final answers and gold IDs do not match")
    saved_trace = read_jsonl(args.run / "adaptive_trace.jsonl")
    draft_trace = {row["id"]: row for row in saved_trace if row["event"] == "draft"}
    if draft_trace.keys() != draft.keys():
        raise ValueError("Draft trace is incomplete")

    def score(ids):
        statuses = [(draft[qid]["answer"] == gold[qid]["answer"], final[qid]["answer"] == gold[qid]["answer"])
                    for qid in ids]
        return dict(total=len(statuses), draft_correct=sum(a for a, _ in statuses),
                    final_correct=sum(b for _, b in statuses),
                    recovered=sum(not a and b for a, b in statuses),
                    regressed=sum(a and not b for a, b in statuses))

    by_type = defaultdict(list)
    for qid in draft:
        by_type[gold[qid]["type"]].append(qid)
    report = dict(
        all=score(draft), by_type={kind: score(ids) for kind, ids in sorted(by_type.items())},
        draft_seconds=describe([row["seconds"] for row in draft_trace.values()]),
        review_status=dict(Counter(row["status"] for row in saved_trace if row["event"] == "review")),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
