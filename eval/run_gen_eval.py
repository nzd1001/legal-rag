"""End-to-end answer evaluation on the golden set.

Deterministic: context recall (gold khoản in the context given to the LLM), citation recall at article level,
refusal behaviour. LLM-as-judge: correctness vs the reference answer, faithfulness to the context.

uv run --env-file .env python eval/run_gen_eval.py [--limit N]
"""

import argparse
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI
from pydantic import BaseModel

from legal_rag.generation import LLM_MODEL, answer, format_context

EVAL = Path(__file__).parent
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "gpt-5.6-luna")
REFUSAL_MARK = "không tìm thấy căn cứ"

JUDGE = """Bạn chấm câu trả lời của một chatbot pháp luật giao thông đường bộ.
- correct: true nếu câu trả lời nêu đúng các ý chính của ĐÁP ÁN THAM CHIẾU, đặc biệt con số (mức phạt, số điểm trừ, \
thời hạn, độ tuổi...), và không mâu thuẫn với nó. Thêm chi tiết đúng không bị trừ. Thiếu ý chính hoặc sai số liệu: false.
- faithful: true nếu MỌI khẳng định trong câu trả lời đều có căn cứ trong CONTEXT (không bịa, không dùng kiến thức \
ngoài).
- reason: 1 câu giải thích ngắn."""


class Verdict(BaseModel):
    correct: bool
    faithful: bool
    reason: str


def article(cid: str) -> str:
    return cid.split("/k")[0]


def judge(item: dict, answer: str, ctx: list[dict]) -> Verdict:
    user = (
        f"CÂU HỎI: {item['question']}\n\nĐÁP ÁN THAM CHIẾU: {item['answer']}\n\n"
        f"CÂU TRẢ LỜI CỦA CHATBOT: {answer}\n\nCONTEXT:\n{format_context(ctx)}"
    )
    resp = OpenAI().chat.completions.parse(
        model=JUDGE_MODEL,
        messages=[{"role": "system", "content": JUDGE}, {"role": "user", "content": user}],
        response_format=Verdict,
    )
    return resp.choices[0].message.parsed


def run_item(item: dict) -> dict:
    """The production pipeline end to end: route -> retrieve -> generate -> output check."""
    t0 = time.perf_counter()
    res = answer(item["question"])
    ms = (time.perf_counter() - t0) * 1000
    text, ctx, cites = res["answer"], res["contexts"], res["citations"]
    refused = REFUSAL_MARK in text.lower()
    row = {
        **item,
        "route": res["route"],
        "model_answer": text,
        "cited": cites,
        "warnings": res["warnings"],
        "context_ids": [c["id"] for c in ctx],
        "ms": ms,
    }
    if item["category"] == "out_of_scope":
        return row | {"correct": refused, "refused": refused}
    gold, gold_art = set(item["citations"]), {article(x) for x in item["citations"]}
    v = judge(item, text, ctx)
    return row | {
        "refused": refused,
        "routed_away": res["route"] != "legal",
        "warned": bool(res["warnings"]),
        "context_recall": len(gold & set(row["context_ids"])) / len(gold),
        "cite_recall": len(gold_art & {article(x) for x in cites}) / len(gold_art),
        "correct": v.correct,
        "faithful": v.faithful,
        "judge_reason": v.reason,
    }


def safe_run_item(item: dict) -> dict:
    """One failed item (a false-positive safety flag, a Qdrant timeout) must not discard the whole run."""
    try:
        return run_item(item)
    except Exception as e:
        return {**item, "error": f"{type(e).__name__}: {e}"[:300]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="first N items per category (quick runs)")
    default = EVAL / "golden.jsonl"
    ap.add_argument(
        "--golden", type=Path, default=default if default.exists() else EVAL / "golden_draft.jsonl"
    )
    ap.add_argument("--tag", default="", help="report suffix, e.g. graph -> generation_graph.json")
    args = ap.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""

    items = [json.loads(line) for line in args.golden.open(encoding="utf-8")]
    items = [it for it in items if it["status"] in ("ok", "draft")]
    if args.limit:
        per_cat = defaultdict(list)
        for it in items:
            per_cat[it["category"]].append(it)
        items = [it for its in per_cat.values() for it in its[: args.limit]]

    out = EVAL / "reports"
    out.mkdir(exist_ok=True)
    all_rows = []
    # API calls run in parallel; GPU work is serialised by the lock in retrieval. Rows are written as they
    # finish, so a crash midway keeps the answers already paid for.
    with ThreadPoolExecutor(8) as pool, (out / f"gen_items{suffix}.jsonl").open("w", encoding="utf-8") as fh:
        for r in pool.map(safe_run_item, items):
            all_rows.append(r)
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
    errors = [r for r in all_rows if "error" in r]
    rows = [r for r in all_rows if "error" not in r]
    for r in errors:
        print(f"ERROR {r['id']}: {r['error']}")

    def mean(rs, key):
        vals = [float(r[key]) for r in rs if key in r]
        return round(sum(vals) / len(vals), 3) if vals else None

    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
        by_cat["ALL"].append(r)
    in_scope = [r for r in rows if r["category"] != "out_of_scope"]
    cols = ["correct", "faithful", "context_recall", "cite_recall", "refused", "routed_away", "warned"]
    summary = {cat: {c: mean(rs, c) for c in cols} | {"n": len(rs)} for cat, rs in by_cat.items()}
    summary["ALL"] |= {
        "false_refusal": mean(in_scope, "refused"),
        "api_errors": len(errors),
        "ms_per_question": round(sum(r["ms"] for r in rows) / len(rows)),  # under 8 parallel requests
        "llm": LLM_MODEL,
        "judge": JUDGE_MODEL,
    }
    (out / f"generation{suffix}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(f"golden={args.golden.name} llm={LLM_MODEL} judge={JUDGE_MODEL}")
    print(f"{'category':<14}{'n':>4}" + "".join(f"{c:>16}" for c in cols))
    for cat in sorted(by_cat, key=lambda c: c == "ALL"):
        s = summary[cat]
        print(f"{cat:<14}{s['n']:>4}" + "".join(f"{'-' if s[c] is None else s[c]:>16}" for c in cols))
    a = summary["ALL"]
    print(
        f"\nfalse refusal (in-scope): {a['false_refusal']}  {a['ms_per_question']}ms/question  "
        f"api errors {a['api_errors']}"
    )


if __name__ == "__main__":
    main()
