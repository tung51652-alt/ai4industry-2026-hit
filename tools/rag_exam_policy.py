"""Accuracy and latency policy for the contest's resident inference backend."""

from dataclasses import asdict
import json
import math
import re
from time import monotonic
import unicodedata

from requests import RequestException

from calc_rag_rules import fold_vi
from rag_cache_eval import complete, mcq_prompt, predict
from rag_numeric_probe import solve_exam_numeric
from rag_pilot_eval import MULTIPLE_SETS, answer_new_format, compact_multiple


OPTION_REFERENCE = re.compile(
    r"\b(?:[a-d]\s*(?:va|hoac|lan|,|/|\+)\s*[a-d]\b|"
    r"(?:phuong an|dap an|menh de|lua chon)\s+[a-d]\b|"
    r"ca hai\b|(?:cac|tat ca|ca|nhung)\s+(?:phuong an |dap an |y )?(?:tren|duoi)\b|"
    r"(?:none|all) of the above\b)", re.I
)
NEGATIVE_REQUEST = re.compile(
    r"\b(?:ngoai tru|khong (?:dung|chinh xac|phu hop|thoa man)|"
    r"(?:chon|danh dau|liet ke)[^.!?\n]{0,90}\bsai|"
    r"(?:mo ta|phuong an|phat bieu|nhan dinh)\s+(?:nao\s+)?sai|except|false statements?)\b", re.I,
)
COMPACT_SECONDS = 6.0
VERIFY_SECONDS = 3.0
LEGACY_RESERVE_SECONDS = 12.0
TARGET = re.compile(
    r"\b(?:chọn|đánh dấu|liệt kê)\s+(?:ra\s+)?(?:(?:tất cả(?: các)?|các|hai|ba|[23])\s+)?"
    r"(?:phương án|đáp án|phát biểu|nhận định|mệnh đề|lựa chọn)\s+"
    r"(không đúng|không chính xác|sai|đúng|chính xác)\b", re.I,
)
SOURCE_QUOTE = r'source ::= ref "|" quote' + "\n" + r'quote ::= [^\r\n|]{1,120}'
AUDIT_GRAMMAR = r"""
root ::= evidence " | " ("0" | "1" | "2")
evidence ::= [^\r\n|]{1,110}
"""


def has_option_reference(question):
    return any(OPTION_REFERENCE.search(fold_vi(text)) for text in (question["question"], *question["options"].values()))


def normalize_quote(text):
    text = " ".join(unicodedata.normalize("NFC", text).casefold().split())
    while text and unicodedata.category(text[0]).startswith("P"):
        if text[0] == "-" and text[1:2].isdigit():
            break
        text = text[1:].lstrip()
    while text and unicodedata.category(text[-1]).startswith("P"):
        if text[-1] == "%" and text[-2:-1].isdigit():
            break
        text = text[:-1].rstrip()
    return text


def valid_quote(contexts, reference, quote):
    match = re.fullmatch(r"E([1-9][0-9]?)", reference)
    if not match or not 1 <= int(match[1]) <= len(contexts):
        return False
    normalized = normalize_quote(quote)
    meaningful = sum(char.isalnum() for char in normalized) >= 6
    technical = re.fullmatch(r"(?:[+\-−]?\d+(?:[.,]\d+)?[\s-]*[%a-zμ]+|[a-z]{2,}[- ]?\d+[a-z]?)", normalized)
    if not meaningful and not technical:
        return False
    source = normalize_quote(contexts[int(match[1]) - 1]["text"])
    boundary = r"(?<![\w+\-−])(?<!\d[.,])" if normalized[0].isdigit() else r"(?<!\w)"
    return bool(re.search(boundary + re.escape(normalized) + r"(?!\w)", source))


def evidence_completion(question, contexts, tokenizer, session, url, instruction, root, *, deadline, tokens):
    references = " | ".join(json.dumps(f"E{i}") for i in range(1, len(contexts) + 1))
    grammar = f"root ::= {root}\nref ::= {references}\n{SOURCE_QUOTE}\n"
    prompt = mcq_prompt(question["question"], question["options"], contexts, tokenizer, instruction, numbered=True)
    started = monotonic()
    if deadline <= started:
        raise TimeoutError("No time left for evidence review")
    result = complete(session, url, prompt, tokens, cache_prompt=True, timeout=deadline - started, grammar=grammar)
    content = result.get("content")
    if not isinstance(content, str):
        raise ValueError("Expected text from evidence review")
    timing = dict(wall_seconds=monotonic() - started, **result.get("timings", {}))
    if "tokens_cached" in result:
        timing["tokens_cached"] = result["tokens_cached"]
    return content, timing


def verify_single(question, contexts, tokenizer, session, url, draft, *, deadline, threshold):
    scores = draft.get("p")
    if (draft["path"] != "direct" or not scores or len(scores) != 4
            or any(not math.isfinite(score) or score < 0 for score in scores)):
        return draft
    first, second, *_ = sorted(zip("ABCD", scores, strict=True), key=lambda item: -item[1])
    margin = first[1] - second[1]
    if first[0] != draft["pred"] or second[1] <= 0 or margin >= threshold or not contexts:
        return draft

    checked = dict(draft, draft=draft["pred"], review_margin=margin, review_status="error")
    instruction = (
        f"So sánh phương án {first[0]} với {second[0]} theo điều kiện đề và các đoạn [E1] trở đi. "
        f"Chỉ khi một trích đoạn phân biệt được và ủng hộ {second[0]}, ghi SWITCH|E<số>|<chép nguyên đoạn ngắn>. "
        "Nếu chưa đủ căn cứ đổi, ghi KEEP."
    )
    try:
        raw, call = evidence_completion(
            question, contexts, tokenizer, session, url, instruction, '"KEEP" | "SWITCH|" source',
            deadline=min(deadline, monotonic() + VERIFY_SECONDS), tokens=64,
        )
    except (RequestException, TimeoutError, ValueError):
        return checked
    checked.update(calls=draft["calls"] + [dict(call, kind="selective_review")], review_status="invalid_evidence")
    raw = raw.strip()
    if raw == "KEEP":
        checked["review_status"] = "kept"
    else:
        parts = raw.split("|")
        if len(parts) == 3 and parts[0] == "SWITCH" and valid_quote(contexts, parts[1], parts[2]):
            checked.update(pred=second[0], path="direct_verified", review_status="switched")
    return checked


def multiple_target(stem):
    matches = TARGET.findall(" ".join(stem.casefold().split()))
    targets = {"T" if value in ("đúng", "chính xác") else "F" for value in matches}
    if len(targets) != 1 or re.search(r"ngoại trừ|except", stem, re.I):
        return None
    target = targets.pop()
    return None if target == "T" and NEGATIVE_REQUEST.search(fold_vi(stem)) else target


def parse_multiple_evidence(raw, contexts, target):
    rows = raw.strip().splitlines()
    if len(rows) != 4:
        return None
    answers = []
    for letter, row in zip("ABCD", rows, strict=True):
        fields = row.split("|")
        if (len(fields) != 4 or fields[0] != letter or fields[1] not in ("T", "F")
                or not valid_quote(contexts, fields[2], fields[3])):
            return None
        if fields[1] == target:
            answers.append(letter)
    return answers if tuple(answers) in MULTIPLE_SETS else None


def evidence_multiple(question, contexts, tokenizer, session, url, *, deadline):
    target = multiple_target(question["question"])
    calls = []
    reason = "unsupported_stem"
    review_deadline = min(monotonic() + COMPACT_SECONDS, deadline - LEGACY_RESERVE_SECONDS)
    if target and contexts and not has_option_reference(question) and review_deadline > monotonic():
        instruction = (
            "Đánh giá nội dung từng phương án như một phát biểu độc lập, xét điều kiện của đề. "
            "Đánh dấu T nếu phát biểu đúng, F nếu phát biểu sai, U nếu thiếu căn cứ. "
            "Giữ nghĩa T/F kể cả khi đề yêu cầu chọn phát biểu sai. "
            "Viết đúng bốn dòng A, B, C, D. Mỗi dòng ghi như A|T|E1|<chép nguyên đoạn ngắn>, "
            "A|F|E1|<chép nguyên đoạn ngắn> hoặc A|U|-|-."
        )
        lines = [f'"{letter}|" ("T|" source | "F|" source | "U|-|-")' for letter in "ABCD"]
        try:
            raw, call = evidence_completion(
                question, contexts, tokenizer, session, url, instruction, r' "\n" '.join(lines),
                deadline=review_deadline, tokens=192,
            )
            calls.append(dict(call, kind="multiple_evidence"))
            answers = parse_multiple_evidence(raw, contexts, target)
            if answers is not None:
                return dict(answers=answers, path="multiple_evidence", calls=calls, polarity=target)
            reason = "unverified_verdicts"
        except (RequestException, TimeoutError, ValueError):
            reason = "review_error"
    result = answer_new_format(question, contexts, tokenizer, session, url, deadline=deadline)
    return dict(result, calls=calls + result["calls"], evidence_fallback=reason)


def audit_multiple(question, contexts, tokenizer, session, url, draft, confirmation, *, deadline):
    """Check the options on which two complete drafts disagree."""
    hypotheses = sorted((set(draft), set(confirmation)), key=lambda letters: sorted(letters))
    disputed = ", ".join(sorted(hypotheses[0] ^ hypotheses[1]))
    first, second = [", ".join(sorted(labels)) for labels in hypotheses]
    instruction = (
        f"Hai giả thuyết cho tập đáp án là 1) {first} và 2) {second}. "
        f"Dùng trích sách kiểm tra các lựa chọn đang bất đồng ({disputed}) theo đúng điều kiện của đề. "
        "Ghi một dữ kiện quyết định, rồi ' | ' và số 1 hoặc 2 tương ứng. "
        "Ghi 0 nếu nguồn chưa phân biệt được hoặc cả hai tập đều sai."
    )
    prompt = mcq_prompt(question["question"], question["options"], contexts, tokenizer, instruction)
    started = monotonic()
    timeout = min(COMPACT_SECONDS, deadline - started)
    if timeout <= 0:
        raise TimeoutError("Inference deadline exceeded")
    result = complete(session, url, prompt, 96, cache_prompt=True, timeout=timeout, grammar=AUDIT_GRAMMAR)
    calls = [dict(wall_seconds=monotonic() - started, **result.get("timings", {}))]
    raw = result["content"].strip()
    evidence, separator, decision = raw.rpartition(" | ")
    answers = sorted(hypotheses[int(decision) - 1]) if separator and evidence.strip() and decision in ("1", "2") else []
    return dict(answers=answers, calls=calls, raw=raw)


def balanced_multiple(question, contexts, tokenizer, session, url, *, deadline, focused_review=False):
    """Accept the compact result only when both option orders give the same set."""
    if has_option_reference(question) or NEGATIVE_REQUEST.search(fold_vi(question["question"])):
        return answer_new_format(question, contexts, tokenizer, session, url, deadline=deadline)

    mapping = dict(zip("ABCD", "DCBA", strict=True))
    reversed_item = dict(question, options={label: question["options"][original] for label, original in mapping.items()})
    compact_calls = []
    draft = ()
    confirmation = ()
    try:
        first = compact_multiple(
            question, contexts, tokenizer, session, url, deadline=min(deadline, monotonic() + COMPACT_SECONDS)
        )
        compact_calls.extend(first["calls"])
        draft = tuple(first["answers"])
        second = compact_multiple(
            reversed_item, contexts, tokenizer, session, url, deadline=min(deadline, monotonic() + COMPACT_SECONDS)
        )
        compact_calls.extend(second["calls"])
        confirmation = tuple(sorted(mapping[label] for label in second["answers"]))
        if draft == confirmation:
            return dict(answers=list(draft), path="multiple_confirmed", calls=compact_calls, draft=list(draft),
                        confirmation=list(confirmation))
    except (RequestException, TimeoutError, ValueError):
        pass

    if focused_review and draft and confirmation:
        try:
            checked = audit_multiple(question, contexts, tokenizer, session, url, draft, confirmation, deadline=deadline)
            compact_calls.extend(checked["calls"])
            if checked["answers"]:
                return dict(checked, calls=compact_calls, path="multiple_audited", draft=list(draft),
                            confirmation=list(confirmation))
        except (RequestException, TimeoutError, ValueError):
            pass

    reviewed = answer_new_format(question, contexts, tokenizer, session, url, deadline=deadline)
    return dict(reviewed, calls=compact_calls + reviewed["calls"], path="multiple_review",
                draft=list(draft), confirmation=list(confirmation), review_path=reviewed["path"])


LOGIT_MULTI_MARGIN = 0.35
LOGIT_MULTI_INSTRUCTION = (
    "Theo đúng yêu cầu của đề bài và trích sách, xét riêng một phương án được nêu ở dòng cuối "
    "xem phương án đó có được chọn hay không. Chỉ trả lời 1 ký tự: 1 (Chọn) hoặc 0 (Loại).\n"
    "Phương án cần xét: "
)


def multiple_logit_hybrid(question, contexts, tokenizer, session, url, *, deadline, margin_threshold=LOGIT_MULTI_MARGIN):
    """JEV-style KV-cached per-option binary logit scoring with confidence-gated legacy fallback."""
    if has_option_reference(question) or NEGATIVE_REQUEST.search(fold_vi(question["question"])):
        return answer_new_format(question, contexts, tokenizer, session, url, deadline=deadline)

    probs = {}
    calls = []
    try:
        for letter in "ABCD":
            started = monotonic()
            timeout = min(COMPACT_SECONDS, deadline - started)
            if timeout <= 0:
                raise TimeoutError("Inference deadline exceeded")
            prompt = mcq_prompt(
                question["question"], question["options"], contexts, tokenizer,
                LOGIT_MULTI_INSTRUCTION + letter,
            )
            result = complete(session, url, prompt, 1, cache_prompt=True, timeout=timeout, n_probs=20)
            calls.append(dict(kind=f"logit_{letter}", wall_seconds=monotonic() - started, **result.get("timings", {})))
            top = result.get("completion_probabilities", [{}])[0].get("top_logprobs", [])
            scores = {}
            for item in top:
                tok = item["token"].strip()
                if tok in ("1", "0") and tok not in scores:
                    scores[tok] = math.exp(item["logprob"])
            if "1" not in scores and "0" not in scores:
                raise ValueError(f"Missing 1/0 logit for option {letter}")
            p1 = scores.get("1", 1e-12)
            p0 = scores.get("0", 1e-12)
            probs[letter] = p1 / (p1 + p0)
    except (RequestException, TimeoutError, ValueError):
        reviewed = answer_new_format(question, contexts, tokenizer, session, url, deadline=deadline)
        return dict(reviewed, calls=calls + reviewed["calls"], path="multiple_logit_error_fallback")

    selected = [letter for letter in "ABCD" if probs[letter] >= 0.5]
    min_margin = min(abs(probs[letter] - 0.5) * 2 for letter in "ABCD")
    if len(selected) in (2, 3) and min_margin >= margin_threshold:
        return dict(
            answers=selected, path="multiple_logit_fast", calls=calls,
            probs={k: round(v, 4) for k, v in probs.items()}, min_margin=round(min_margin, 4),
        )

    reviewed = answer_new_format(question, contexts, tokenizer, session, url, deadline=deadline)
    return dict(
        reviewed, calls=calls + reviewed["calls"], path="multiple_logit_fallback",
        probs={k: round(v, 4) for k, v in probs.items()}, min_margin=round(min_margin, 4),
        review_path=reviewed["path"],
    )


def answer_exam_item(question, contexts, tokenizer, session, url, *, deadline, multiple_mode, verify_margin=0.5):
    kind = question["question_type"]
    if kind == "single_choice":
        calculated = solve_exam_numeric(question, contexts)
        if calculated:
            return dict(answers=[calculated.choice], path="calculator_grounded", solver=asdict(calculated), calls=[])
        result = predict(question, contexts, tokenizer, session, url, always_second=False, cache_prompt=True,
                         preserve_order=True, deadline=deadline, numbered=verify_margin is not None)
        if verify_margin is not None:
            result = verify_single(question, contexts, tokenizer, session, url, result, deadline=deadline,
                                   threshold=verify_margin)
        return dict(result, answers=[result["pred"]])
    if kind == "multiple_choice" and multiple_mode == "logit_hybrid":
        return multiple_logit_hybrid(question, contexts, tokenizer, session, url, deadline=deadline)
    if kind == "multiple_choice" and multiple_mode in ("balanced", "focused"):
        return balanced_multiple(question, contexts, tokenizer, session, url, deadline=deadline,
                                 focused_review=multiple_mode == "focused")
    return answer_new_format(question, contexts, tokenizer, session, url, deadline=deadline)
