"""Replay frozen top-four contexts to isolate calculation routing and solvers."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import re
from statistics import mean, median
import subprocess
import time

from calc_rag_rules import extended_route, old_route, solve, solve_structured
from ocr_rag_ab import DIRECT, REASON, read_jsonl


FOCUSED_REASON = (
    "Giải tối đa 100 từ. Xác định đại lượng cần tìm và điều kiện giới hạn trong câu hỏi. "
    "Chọn công thức, hàng/cột hoặc trường khung phù hợp từ trích sách. Ưu tiên số liệu đã cho trong đề. "
    "Giữ đúng dấu, hệ số, đơn vị và phạm vi các trường cần tính. Tính và đối chiếu với bốn phương án. "
    "Ghi dòng cuối: Đáp án: <chữ cái>."
)


def index(path):
    rows = read_jsonl(path)
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError(f"Duplicate question ID in {path}")
    return by_id


def data(args):
    questions = index(args.data / "questions.jsonl")
    gold = index(args.data / "gold.jsonl")
    reference = index(args.reference)
    if set(questions) != set(gold) or set(questions) != set(reference):
        raise ValueError("Questions, labels and frozen contexts must contain the same IDs")
    for qid, row in reference.items():
        order = list("ABCD")
        random.Random(qid).shuffle(order)
        if row["gold"] != "ABCD"[order.index(gold[qid]["answer"])]:
            raise ValueError(f"Answer order differs for {qid}")
        if len(row["contexts"]) != 4 or row["route"] != old_route(questions[qid]["question"]):
            raise ValueError(f"Frozen baseline differs for {qid}")
    return questions, gold, reference


def options_for(question):
    order = list("ABCD")
    random.Random(question["id"]).shuffle(order)
    return {a: question["options"][b] for a, b in zip("ABCD", order)}


def needs_focused_reason(question, contexts):
    stem, options = question["question"], question["options"]
    return (extended_route(stem, options) and not solve(stem, options, contexts)
            and not solve_structured(stem, options, contexts))


def infer(args):
    import requests
    import torch
    from transformers import AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("A Kaggle GPU is required")
    print("GPU", torch.cuda.get_device_name(0), "mode", args.mode, flush=True)
    questions, _, reference = data(args)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / (args.mode + ".jsonl")
    existing = index(target) if target.exists() else {}
    if any("error" in row for row in existing.values()):
        existing = {qid: row for qid, row in existing.items() if "error" not in row}
        temp = target.with_suffix(".retry")
        temp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in existing.values()), encoding="utf-8")
        temp.replace(target)
    port = f"http://127.0.0.1:{args.port}"
    with (args.output / f"server_{args.mode}.log").open("w", encoding="utf-8") as log:
        server = subprocess.Popen([
            str(args.server), "-m", str(args.model), "-ngl", "99", "-c", "18432", "-np", "3",
            "--host", "127.0.0.1", "--port", str(args.port),
        ], stdout=log, stderr=subprocess.STDOUT)
        try:
            with requests.Session() as session:
                for _ in range(120):
                    if server.poll() is not None:
                        raise RuntimeError(f"llama-server exited, see {log.name}")
                    try:
                        if session.get(port + "/health", timeout=2).ok:
                            break
                    except requests.ConnectionError:
                        pass
                    time.sleep(1)
                else:
                    raise TimeoutError("llama-server did not start")

                def template(prompt):
                    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                         add_generation_prompt=True, enable_thinking=False)

                def completion(prompt, count, **extra):
                    response = session.post(port + "/completion", json=dict(
                        prompt=prompt, n_predict=count, temperature=0, cache_prompt=True, **extra,
                    ), timeout=200)
                    response.raise_for_status()
                    return response.json()

                def letter_probs(prompt):
                    tokens = completion(prompt, 1, n_probs=40)["completion_probabilities"][0]["top_logprobs"]
                    probs = {}
                    for item in tokens:
                        token = item["token"].strip()
                        if len(token) == 1 and token in "ABCD" and token not in probs:
                            probs[token] = math.exp(item["logprob"])
                    total = sum(probs.values()) or 1
                    return [probs.get(letter, 0) / total for letter in "ABCD"]

                with target.open("a", encoding="utf-8", buffering=1) as out:
                    for qid, q in questions.items():
                        old = reference[qid]
                        routed = old_route(q["question"])
                        if args.mode == "router":
                            routed = extended_route(q["question"], q["options"])
                            if routed == old["route"]:
                                continue
                        elif args.mode == "focused":
                            if not needs_focused_reason(q, old["contexts"]):
                                continue
                            routed = True
                        if qid in existing:
                            continue
                        start = time.monotonic()
                        opts = options_for(q)
                        prompt = "Trích sách:\n" + "\n---\n".join(c["text"] for c in old["contexts"])
                        prompt += "\n\nCâu hỏi trắc nghiệm: " + q["question"] + "\n"
                        prompt += "\n".join(f"{a}. {value}" for a, value in opts.items()) + "\n"
                        row = dict(id=qid, gold=old["gold"], route=routed, type=old["type"])
                        try:
                            answers = []
                            if routed:
                                reason = FOCUSED_REASON if args.mode == "focused" else REASON
                                raw = completion(template(prompt + reason), 640)["content"]
                                answers = re.findall(r"[ĐđDd]áp án[^A-D]{0,15}([A-D])\b", raw)
                                body = re.split(r"\**[ĐđDd]áp án", raw)[0] if answers else raw
                                probabilities = letter_probs(template(prompt + reason) + body.rstrip() + "\n\nĐáp án: ")
                                row["raw"] = raw
                            else:
                                probabilities = letter_probs(template(prompt + DIRECT))
                            chosen = answers[-1] if answers else "ABCD"[max(range(4), key=probabilities.__getitem__)]
                            row.update(pred=chosen, answer=opts[chosen], p=probabilities, ok=chosen == old["gold"])
                        except Exception as exc:
                            row.update(ok=False, error=repr(exc))
                        row["seconds"] = round(time.monotonic() - start, 5)
                        out.write(json.dumps(row, ensure_ascii=False) + "\n")
                        print(args.mode, qid, row.get("answer", row.get("error")), flush=True)
                        if "error" in row:
                            raise RuntimeError(f"Inference error for {qid}: {row['error']}")
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


def metrics(rows, reference, warmup_ids=frozenset()):
    calc = [row for row in rows if row["type"] == "tinh_toan"]
    times = sorted(row["seconds"] for row in rows)
    warm = sorted(row["seconds"] for row in rows if row["id"] not in warmup_ids)
    return dict(
        total_ok=sum(row["ok"] for row in rows), total=len(rows),
        calc_ok=sum(row["ok"] for row in calc), calc_total=len(calc),
        calc_routed=sum(row["route"] for row in calc), routed=sum(row["route"] for row in rows),
        chosen_by_solver=sum("operation" in row for row in rows),
        mean_seconds=round(mean(times), 4), median_seconds=round(median(times), 4),
        p95_seconds=round(times[math.ceil(0.95 * len(times)) - 1], 4),
        warm_mean_seconds=round(mean(warm), 4) if warm else None,
        warm_p95_seconds=round(warm[math.ceil(0.95 * len(warm)) - 1], 4) if warm else None,
        recovered=[row["id"] for row in rows if row["ok"] and not reference[row["id"]]["ok"]],
        regressed=[row["id"] for row in rows if not row["ok"] and reference[row["id"]]["ok"]],
    )


def compare(args):
    questions, gold, archive = data(args)
    control = index(args.output / "control.jsonl")
    rerouted = index(args.output / "router.jsonl")
    focus_path = args.output / "focused.jsonl"
    focused = index(focus_path) if focus_path.exists() else {}
    expected_router = {qid for qid, q in questions.items() if extended_route(q["question"], q["options"]) != archive[qid]["route"]}
    if set(control) != set(questions) or set(rerouted) != expected_router:
        raise ValueError("The inference branches are incomplete")
    expected_focus = {qid for qid, q in questions.items() if needs_focused_reason(q, archive[qid]["contexts"])}
    if focused and set(focused) != expected_focus:
        raise ValueError("The focused inference branch is incomplete")
    if any("error" in row for row in [*control.values(), *rerouted.values(), *focused.values()]):
        raise ValueError("Retry failed inference before scoring")
    warmup_ids = {next(iter(branch)) for branch in (control, rerouted, focused) if branch}
    router = {**control, **rerouted}
    base_solver, router_solver, base_structured, router_structured = {}, {}, {}, {}
    for qid, q in questions.items():
        start = time.monotonic()
        opts = options_for(q)
        contexts = archive[qid]["contexts"]
        answer = solve(q["question"], opts, contexts)
        elapsed = time.monotonic() - start
        structured = answer or solve_structured(q["question"], opts, contexts)
        structured_elapsed = time.monotonic() - start
        for src, dest, candidate, candidate_time in (
            (control, base_solver, answer, elapsed),
            (router, router_solver, answer, elapsed),
            (control, base_structured, structured, structured_elapsed),
            (router, router_structured, structured, structured_elapsed),
        ):
            row = dict(src[qid])
            if candidate:
                row.update(asdict(candidate), pred=candidate.choice, answer=opts[candidate.choice],
                           ok=candidate.choice == row["gold"], route=True)
                row.pop("raw", None)
                row.pop("p", None)
                row["seconds"] = round(candidate_time, 5)
            else:
                row["seconds"] = round(row["seconds"] + candidate_time, 5)
            dest[qid] = row

    results = {}
    modes = [("control", control), ("router_full", router), ("solver_only", base_solver),
             ("router_solver", router_solver), ("structured_solver", base_structured),
             ("router_structured", router_structured)]
    if focused:
        modes.append(("router_structured_focused", {**router_structured, **focused}))
    for name, rows in modes:
        ordered = [dict(rows[qid], review_status=gold[qid]["review_status"]) for qid in questions]
        if name != "control":
            with (args.output / (name + ".jsonl")).open("w", encoding="utf-8") as out:
                for row in ordered:
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
        results[name] = metrics(ordered, control, warmup_ids)
    results["archived_control"] = metrics(list(archive.values()), archive)
    results["archived_prediction_agreement"] = sum(control[k]["pred"] == archive[k]["pred"] for k in control)
    results["router_changes"] = len(expected_router)
    results["focused_reruns"] = len(focused)
    results["excluded_from_warm_timing"] = sorted(warmup_ids)
    results["solver_families"] = dict(Counter(row["operation"] for row in base_solver.values() if "operation" in row))
    results["structured_families"] = dict(Counter(row["operation"] for row in base_structured.values() if "operation" in row))
    (args.output / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("control", "router", "focused", "compare"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--server", type=Path)
    parser.add_argument("--port", type=int, default=18772)
    args = parser.parse_args()
    if args.mode == "compare":
        compare(args)
    else:
        if not all((args.model, args.tokenizer, args.server)):
            parser.error("Inference requires --model, --tokenizer and --server")
        infer(args)
