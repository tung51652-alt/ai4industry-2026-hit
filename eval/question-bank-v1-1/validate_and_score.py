"""Validate the README 1.1 JSONL bank and score exact answer sets."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import combinations
import json
from pathlib import Path
import re
from unicodedata import normalize

from check_math import solve


INPUT_FIELDS = {"id", "question", "options", "question_type"}
CORE_SPLITS = ("build", "validation", "holdout_candidate")
FORMATS = {"single_choice": (1,), "multiple_choice": (2, 3), "true_false": (1,)}
RULE = re.compile(r"(?:K(?:0[1-9]|10)|L[1-5]\.\d\d|R(?:0[1-9]|1\d|2[0-2])|V(?:0[1-9]|1[0-2])|C(?:0[1-9]|10)|D(?:0[1-9]|1[0-4])|M(?:0[1-9]|1\d|2[0-2])|S(?:0[1-9]|1[0-5]))")
UNIT_SCALE = {
    "bit": ("data", 1), "byte": ("data", 8),
    "bit/s": ("rate", 1), "kbit/s": ("rate", 1000), "mbit/s": ("rate", 1_000_000),
    "hz": ("frequency", 1), "khz": ("frequency", 1000), "mhz": ("frequency", 1_000_000),
    "μs": ("time", Decimal("0.000001")), "ms": ("time", Decimal("0.001")), "s": ("time", 1),
    "m": ("distance", 1), "km": ("distance", 1000),
}
QUANTITY = re.compile(r"^(-?[0-9]+(?:[.,][0-9]+)?)\s*(\S+)$")


def read_lines(path):
    result = []
    with path.open(encoding="utf-8") as handle:
        for n,line in enumerate(handle, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{n} {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{n} expected a JSON object")
            result.append(row)
    return result


def keyed(path):
    rows = read_lines(path)
    result = {row["id"]:row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate ID in {path}")
    return result


def canonical(text):
    return " ".join(re.findall(r"\w+", normalize("NFC",text).casefold()))


def option_key(value):
    match = QUANTITY.fullmatch(normalize("NFKC",value).strip().casefold())
    if match and match[2] in UNIT_SCALE:
        dim, factor = UNIT_SCALE[match[2]]
        return dim, Decimal(match[1].replace(",", ".")) * factor
    return " ".join(normalize("NFC", value).casefold().split())


def load_pair(directory):
    qs, gs = keyed(directory/"input.jsonl"), keyed(directory/"gold.jsonl")
    if qs.keys()!=gs.keys():
        raise ValueError(f"Question/gold IDs differ in {directory}")
    return qs, gs


def validate_question(q, g, ku, expected_suite):
    key = q["id"]
    assert set(q)==INPUT_FIELDS and q["question"].strip(), key
    fmt = q["question_type"]
    assert fmt==g["question_type"] and fmt in FORMATS, key
    options=q["options"]
    assert set(options)==set("AB" if fmt=="true_false" else "ABCD"), key
    assert all(isinstance(v,str) and v.strip() for v in options.values()), key
    assert len({option_key(v) for v in options.values()})==len(options), key
    if fmt=="true_false":
        assert options=={"A":"Đúng","B":"Sai"},key
    if fmt=="multiple_choice":
        assert "chọn tất cả phương án đúng" in q["question"].casefold(),key
    answers=g["correct_answers"]
    assert isinstance(answers,list) and len(set(answers))==len(answers) and len(answers) in FORMATS[fmt],key
    assert set(answers)<=options.keys() and [options[l] for l in answers]==g["canonical_answers"],key
    assert g["suite"]==expected_suite and g["answerability"]=="answerable",key
    assert set(g["option_verdicts"])==set(options),key
    for letter, verdict in g["option_verdicts"].items():
        assert verdict["correct"] is (letter in answers) and verdict["reason"].strip(), key
        if not verdict["correct"]:
            assert verdict["rule_id"].startswith("D") and RULE.fullmatch(verdict["rule_id"]),key
    assert all(RULE.fullmatch(r) for r in g["rule_ids"]),key
    assert g["knowledge_ids"] and set(g["knowledge_ids"])<=ku.keys(),key
    sources={e["evidence_id"]:e for e in g["evidence"]}
    assert len(sources)==len(g["evidence"]) and sources,key
    assert g["minimal_evidence_sets"] and all(s and set(s)<=sources.keys() for s in g["minimal_evidence_sets"]),key
    assert g["evidence_hops"]==min(map(len,g["minimal_evidence_sets"])),key
    for ev in sources.values():
        assert 16<=ev["pdf_page"]<=271 and ev["printed_page"]==str(ev["pdf_page"]-15),key
        assert ev["anchor"].strip() and ev["support"].strip(),key
    if g["level"]==4 and expected_suite=="core":
        assert g["evidence_hops"]>=2 and {e["removed_evidence_id"] for e in g["ablation"]}==sources.keys(),key
    assert g["verified"] is (g["status"]=="verified"),key
    if g["verified"]:
        assert g["reviewer"],key


def validate(root):
    ku={r["knowledge_id"]:r for r in read_lines(root/"knowledge_units.jsonl")}
    families,templates={},{}
    questions,gold={},{}
    counts={}
    for directory,suite in [
        *((name,"core") for name in CORE_SPLITS),
        ("cache_challenge/seed","cache_challenge"),("cache_challenge/query","cache_challenge"),
    ]:
        qs,gs=load_pair(root/directory)
        counts[directory]=len(qs)
        assert not questions.keys() & qs.keys(),directory
        questions.update(qs)
        gold.update(gs)
        for qid, q in qs.items():
            g=gs[qid]
            validate_question(q,g,ku,suite)
            if suite=="core":
                for source,field in [(families,"family_id"),(templates,"template_id")]:
                    last=source.setdefault(g[field],directory)
                    assert last==directory,(field,g[field],last,directory)
    cache=read_lines(root/"cache_challenge/relations.jsonl")
    for link in cache:
        curr=gold[link["query_id"]]
        assert curr["parent_id"]==link["seed_id"] and curr.get("expected_relation")==link["expected_relation"],link
        if link["seed_id"]:
            seed=gold[link["seed_id"]]
            equivalent=link["expected_relation"]=="equivalent"
            assert seed["family_id"]==curr["family_id"] and seed["template_id"]==curr["template_id"],link
            assert equivalent==(set(seed["canonical_answers"])==set(curr["canonical_answers"])),link
            a,b=questions[seed["id"]],questions[curr["id"]]
            if link["case"] in {"M03","exact_repeat"}:
                assert a["question"]==b["question"],link
                assert (a["options"]==b["options"])==(link["case"]=="exact_repeat"),link
    exact=Counter(canonical(q["question"]) for qid,q in questions.items() if gold[qid]["suite"]=="core")
    assert max(exact.values())==1
    math_checks=read_lines(root/"calculation_inputs.jsonl")
    assert {r["id"] for r in math_checks}=={key for key,g in gold.items() if "calculation" in g}
    for case in math_checks:
        qid=case["id"]
        # Solve from the source/parameter specification before consulting gold.
        computed=set(solve(case))
        selected={l for l,v in questions[qid]["options"].items() if v in computed}
        assert len(selected)==len(computed),qid
        assert selected==set(gold[qid]["correct_answers"]),qid
    stress=read_lines(root/"stress_test/cases.jsonl")
    assert all(r["case_id"] not in questions and r["parent_id"] in questions and r["suite"]=="stress_test" for r in stress)
    assert all(bool(r["correct_answers"])==(r["answerability"]=="answerable") for r in stress)
    return {"splits":counts,"ku":len(ku),"verified":sum(g["verified"] for g in gold.values()),
            "numeric_verified_by_python":len(math_checks),"stress_cases":len(stress),"exact_duplicate_core":0}


def score(directory, prediction_path, allow_pending):
    qs,gold=load_pair(directory)
    predictions=keyed(prediction_path)
    extra=predictions.keys()-qs.keys()
    if extra:
        raise ValueError(f"Unexpected prediction IDs: {sorted(extra)}")
    eligible=[g for g in gold.values() if g["answerability"]=="answerable" and (g["verified"] or allow_pending)]
    if not eligible:
        raise ValueError("No verified gold. Use --allow-pending only for a pilot score.")
    result=defaultdict(lambda: {"correct":0,"total":0})
    for g in eligible:
        pred=predictions.get(g["id"],{}).get("answers")
        valid=(isinstance(pred,list) and all(isinstance(letter,str) for letter in pred)
               and len(pred)==len(set(pred)) and set(pred)<=qs[g["id"]]["options"].keys())
        ok=valid and set(pred)==set(g["correct_answers"])
        for group in ("overall",f"format:{g['question_type']}",f"level:{g['level']}"):
            result[group]["correct"]+=int(ok)
            result[group]["total"]+=1
    return {"pending_included":bool(allow_pending and any(not g["verified"] for g in eligible)),
            "exact_set_match":dict(result)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    actions=p.add_subparsers(dest="command",required=True)
    validator=actions.add_parser("validate")
    validator.add_argument("--root",type=Path,default=Path(__file__).parent)
    scorer=actions.add_parser("score")
    scorer.add_argument("--split",type=Path,required=True)
    scorer.add_argument("--predictions",type=Path,required=True,help='JSONL with id and answers, e.g. ["A","C"]')
    scorer.add_argument("--allow-pending",action="store_true")
    args=p.parse_args()
    result=validate(args.root) if args.command=="validate" else score(args.split,args.predictions,args.allow_pending)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
