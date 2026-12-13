"""Replay exact repeats and near-identical MCQs against a fresh server per cache mode."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

from calc_rag_ab import index, options_for
from rag_cache_eval import dump, jsonl, llama_server, load_embedding, predict
from rag_cache_index import prepare_index


# Both questions in each pair use one shared set of options. Only the stem
# changes between the two questions. Gold strings are read for scoring only.
PAIRS = (
    ("MCNX-152", "MCNX-153", ("3 byte", "46 byte")),
    ("MCNX-138", "MCNX-137", ("27 kbit/s", "108 kbit/s")),
    ("MCNX-085", "MCNX-086", ("Hỏi tuần tự", "Gửi đồng loạt")),
    ("MCNX-076", "MCNX-077", ("Repeater MBP", "Trạm chủ RS-485")),
    ("MCNX-087", "MCNX-088", ("Insert_Member", "Get_Member")),
    ("MCNX-122", "MCNX-123", ("Data Access", "Data Exchange")),
)


def cases(questions, gold):
    for first, second, distractors in PAIRS:
        a, b = questions[first], questions[second]
        answer_a = a["options"][gold[first]["answer"]]
        answer_b = b["options"][gold[second]["answer"]]
        values = (answer_a, answer_b, *distractors)
        if len(set(values)) != 4 or a["question"] == b["question"]:
            raise ValueError(f"Invalid contrast pair {first}, {second}")

        options = dict(zip("ABCD", values, strict=True))
        original = dict(a, options=options)
        # Reuse the ID to hold the option shuffle fixed. Each question goes
        # through a separate request, so this also tests for accidental ID caches.
        changed = dict(original, question=b["question"])
        reordered = dict(original, options=dict(zip("ABCD", values[1:] + values[:1], strict=True)))
        yield f"{first}/{second}", (
            ("original", original, answer_a),
            ("exact_repeat", original, answer_a),
            ("changed_stem", changed, answer_b),
            ("reordered_options", reordered, answer_a),
            ("original_again", original, answer_a),
        )


def replay(groups, retrieve, tokenizer, session, url, *, cache_prompt, freeze_context):
    rows = []
    for pair, inputs in groups:
        for variant, question, expected in inputs:
            started = monotonic()
            retrieved = retrieve(question)
            if variant == "original":
                common_context = retrieved
            contexts = common_context if freeze_context else retrieved
            result = predict(question, contexts, tokenizer, session, url,
                             always_second=False, cache_prompt=cache_prompt)
            shown = options_for(question)
            choice = result["pred"]
            rows.append(dict(
                pair=pair, variant=variant, prediction=choice, answer=shown[choice], gold=expected,
                expected_letter=next(letter for letter, text in shown.items() if text == expected),
                ok=shown[choice] == expected, retrieved=[c["key"] for c in retrieved],
                context=[c["key"] for c in contexts], path=result["path"], calls=result["calls"],
                seconds=monotonic() - started,
            ))
    return rows


def pair_metrics(rows):
    by_pair = defaultdict(dict)
    for row in rows:
        by_pair[row["pair"]][row["variant"]] = row
    return dict(
        contrast_pass=sum(group["original"]["ok"] and group["changed_stem"]["ok"] for group in by_pair.values()),
        repeat_agreement=sum(
            len({group[v]["prediction"] for v in ("original", "exact_repeat", "original_again")}) == 1
            for group in by_pair.values()
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("eval/mang-cong-nghiep-v2"))
    parser.add_argument("--pages", type=Path, default=Path("ocr/book_ghep.jsonl"))
    parser.add_argument("--index-file", type=Path, default=Path("corpus_index.zip"))
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18775)
    parser.add_argument("--freeze-context", action="store_true", help="Also keep the actual prompt context fixed within each pair")
    args = parser.parse_args()

    import numpy as np
    from transformers import AutoTokenizer

    questions, gold = (index(args.data / name) for name in ("questions.jsonl", "gold.jsonl"))
    groups = list(cases(questions, gold))
    args.output.mkdir(parents=True, exist_ok=False)
    model, embedding, gpu = load_embedding(args.models)
    retriever, index_status = prepare_index(args.pages, model, embedding, args.index_file, np)
    tokenizer = AutoTokenizer.from_pretrained(args.models / "Qwen3.5-4B", local_files_only=True)

    def retrieve(question):
        return retriever.query(question, embedding, np)

    trials = {}
    for mode, enabled in (("no_prompt_cache", False), ("prompt_cache", True)):
        with llama_server(args, mode) as (session, url, _):
            rows = replay(groups, retrieve, tokenizer, session, url, cache_prompt=enabled,
                          freeze_context=args.freeze_context)
        trials[mode] = rows
        jsonl(args.output / f"{mode}.jsonl", rows)

    baseline, cached = trials.values()
    summary = dict(
        gpu=gpu, corpus_index=index_status, freeze_context=args.freeze_context, count=len(cached),
        correct={mode: dict(Counter(row["variant"] for row in rows if row["ok"])) for mode, rows in trials.items()},
        pairs={mode: pair_metrics(rows) for mode, rows in trials.items()},
        changes=[
            dict(pair=a["pair"], variant=a["variant"], no_cache=a["answer"], cache=b["answer"])
            for a, b in zip(baseline, cached, strict=True) if a["answer"] != b["answer"]
        ],
        reused_tokens={
            v: sum(row["calls"][0].get("cache_n", 0) for row in cached if row["variant"] == v and row["calls"])
            for v in dict.fromkeys(row["variant"] for row in cached)
        },
    )
    dump(args.output / "metrics.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
