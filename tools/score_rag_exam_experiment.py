"""Score answer-only experiment logs after the Kaggle run."""

import argparse
from collections import Counter, defaultdict
import json
from math import ceil
from pathlib import Path
from statistics import mean, median


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def unique(rows, key):
    result = {}
    for row in rows:
        value = key(row)
        if value in result:
            raise ValueError(f"Duplicate record {value}")
        result[value] = row
    return result


def summarize(rows, labels):
    rows = list(rows)
    if not rows:
        return {"correct": 0, "total": 0}
    ok = [set(row["answers"]) == set(labels[row["id"]]["correct_answers"]) for row in rows]
    lat = [row["elapsed_s"] for row in rows]
    calls = [len(row["calls"]) for row in rows]
    retrieval = [row["retrieval_s"] for row in rows]
    pages_any = pages_all = wrong_with_pages = 0
    omissions = extras = 0
    for row, correct in zip(rows, ok, strict=True):
        gold = labels[row["id"]]
        by_evidence = {entry["evidence_id"]: entry["pdf_page"] for entry in gold["evidence"]}
        retrieved = {c["pdf"] for c in row["contexts"]}
        pages_any += bool(set(by_evidence.values()) & retrieved)
        complete = any({by_evidence[e] for e in group} <= retrieved for group in gold["minimal_evidence_sets"])
        pages_all += complete
        wrong_with_pages += complete and not correct
        if gold["question_type"] == "multiple_choice":
            expected, predicted = set(gold["correct_answers"]), set(row["answers"])
            omissions += bool(expected - predicted)
            extras += bool(predicted - expected)
    reviews = [row for row in rows if "review_status" in row]
    cached = []
    review_outcomes = Counter()
    for row in reviews:
        expected = set(labels[row["id"]]["correct_answers"])
        review_outcomes[({row["draft"]} == expected, set(row["answers"]) == expected)] += 1
        for call in row["calls"]:
            count = call.get("cache_n", call.get("tokens_cached"))
            if call.get("kind") == "selective_review" and type(count) is int:
                cached.append(count)
    return {
        "total": len(rows), "correct": sum(ok), "pages_any": pages_any, "pages_all": pages_all,
        "wrong_with_all_pages": wrong_with_pages,
        "errors": sum(row["path"] == "error" for row in rows),
        "latency_s": {
            "p50": median(lat), "p95": sorted(lat)[ceil(.95 * len(lat)) - 1], "max": max(lat), "mean": mean(lat)
        },
        "retrieval_p50_s": median(retrieval),
        "mean_model_calls": mean(calls), "model_calls": sum(calls),
        "mean_output_tokens": mean(sum(call.get("predicted_n", 0) for call in row["calls"]) for row in rows),
        "correct_within_s": {
            str(limit): sum(good and seconds <= limit for good, seconds in zip(ok, lat, strict=True))
            for limit in (1, 3, 5, 10, 90)
        },
        "detected": dict(Counter(row["path"] for row in rows)),
        "multiple_cases_with_omissions": omissions,
        "multiple_cases_with_extras": extras,
        "rows_with_structured_cards": sum(any(c.get("key", "").startswith("structured:") for c in row["contexts"])
                                         for row in rows),
        "review_status": dict(Counter(row["review_status"] for row in reviews)),
        "review_outcomes": {"recovered": review_outcomes[False, True], "regressed": review_outcomes[True, False]},
        "review_cached_tokens": {"reported": len(cached), "p50": median(cached) if cached else None},
        "evidence_fallback": dict(Counter(row["evidence_fallback"] for row in rows if "evidence_fallback" in row)),
        "predicted_cardinality": dict(Counter(len(row["answers"]) for row in rows)),
        "gold_cardinality": dict(Counter(len(labels[row["id"]]["correct_answers"]) for row in rows)),
    }


def pair(base, candidate, gold, ids=None):
    ids = list(base) if ids is None else list(ids)
    states = Counter()
    for qid in ids:
        expected = set(gold[qid]["correct_answers"])
        states[set(base[qid]["answers"]) == expected, set(candidate[qid]["answers"]) == expected] += 1
    return {
        "recovered": states[False, True],
        "regressed": states[True, False],
        "base": summarize((base[q] for q in ids), gold),
        "candidate": summarize((candidate[q] for q in ids), gold),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    questions = unique(read_jsonl(args.questions), lambda row: row["id"])
    labels = unique(read_jsonl(args.gold), lambda row: row["id"])
    assert labels.keys() == questions.keys()
    for key, row in labels.items():
        assert row["question_type"] == questions[key]["question_type"]
        assert row["answerability"] == "answerable"
        assert set(row["correct_answers"]) <= questions[key]["options"].keys()
    rows = unique((row for file in args.rows for row in read_jsonl(file)), lambda row: (row["variant"], row["id"]))
    variants = defaultdict(dict)
    for (variant, key), row in rows.items():
        assert row["format"] == questions[key]["question_type"]
        answers = set(row["answers"])
        assert len(answers) == len(row["answers"]) and answers <= questions[key]["options"].keys()
        variants[variant][key] = row
    assert variants["baseline"].keys() == questions.keys()
    result = {"label_status": dict(Counter(row["status"] for row in labels.values())), "variants": {}}
    for variant, item in variants.items():
        groups = defaultdict(list)
        for qid, row in item.items():
            gold = labels[qid]
            groups["all"].append(row)
            groups[gold["question_type"]].append(row)
            groups[f"level_{gold['level']}"].append(row)
            if gold.get("calculation"):
                groups["calculation"].append(row)
            for tag in dict.fromkeys(gold.get("tags", [])):
                groups[f"tag_{tag}"].append(row)
            if gold["question_type"] == "multiple_choice":
                groups[f"multiple_with_{len(gold['correct_answers'])}"].append(row)
        result["variants"][variant] = {group: summarize(data, labels) for group, data in groups.items()}
    baseline = variants["baseline"]
    margins = defaultdict(list)
    for row in baseline.values():
        if row["format"] == "single_choice" and row["path"] == "direct" and row.get("p"):
            top, runner_up, *_ = sorted(row["p"], reverse=True)
            gap = top - runner_up
            bucket = "<0.2" if gap < .2 else "0.2–0.5" if gap < .5 else "0.5–0.8" if gap < .8 else "≥0.8"
            margins[bucket].append(row)
    result["direct_single_margin"] = {bucket: summarize(group, labels) for bucket, group in margins.items()}
    result["pairwise"] = {
        variant: pair(baseline, group, labels, group)
        for variant, group in variants.items() if variant != "baseline" and group
    }
    if "candidate" in variants:
        candidate = variants["candidate"]
        assert baseline.keys() == candidate.keys()
        changed_context = (qid for qid in candidate if candidate[qid]["contexts"] != baseline[qid]["contexts"])
        result["caption_changed"] = pair(baseline, candidate, labels, changed_context)
        result["changed_ids"] = [
            {
                "id": qid, "base": baseline[qid]["answers"], "candidate": candidate[qid]["answers"],
                "expected": labels[qid]["correct_answers"],
                "base_pages": [c["pdf"] for c in baseline[qid]["contexts"]],
                "candidate_pages": [c["pdf"] for c in candidate[qid]["contexts"]],
            }
            for qid in baseline if set(baseline[qid]["answers"]) != set(candidate[qid]["answers"])
        ]
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    for mode, stats in result["variants"].items():
        overall = stats["all"]
        print(mode, f"{overall['correct']}/{overall['total']}", overall["latency_s"])
    if args.dev:
        # Predeclared selection gate. Prefer unchanged exact score, then the lower multi p95.
        current = result["variants"]["baseline"]["multiple_choice"]
        options = [(current["latency_s"]["p95"], "legacy")]
        exploratory = []
        for variant, mode in (("multi_direct", "direct"), ("multi_verdict", "verdict")):
            comparison = result["pairwise"][variant]
            assert len(variants[variant]) == current["total"]
            candidate = comparison["candidate"]
            exploratory.append((-candidate["correct"], candidate["latency_s"]["p95"], mode))
            if candidate["correct"] >= current["correct"] and comparison["regressed"] <= 1:
                options.append((candidate["latency_s"]["p95"], mode))
        captions = result["pairwise"].get("caption_anchor")
        plan = dict(anchors=bool(captions and captions["recovered"] > captions["regressed"]), multiple=min(options)[1])
        if plan == {"anchors": False, "multiple": "legacy"}:
            plan["multiple"] = min(exploratory)[2]
            print("Cross-evaluation only: no candidate passed the development gate")
        print("Frozen candidate", json.dumps(plan))
        args.out.with_name("plan.json").write_text(json.dumps(plan) + "\n")


if __name__ == "__main__":
    main()
