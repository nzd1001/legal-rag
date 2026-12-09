"""Human review of the draft golden set. Decisions are appended to eval/golden.jsonl after each item,
so you can quit (q) and resume any time. Evaluation uses only items with status "ok".

uv run python eval/review.py
"""

import json
from pathlib import Path

from legal_rag.ingest import CHUNKS_PATH

DRAFT = Path(__file__).parent / "golden_draft.jsonl"
GOLDEN = Path(__file__).parent / "golden.jsonl"


def main() -> None:
    chunks = {c["id"]: c for c in map(json.loads, CHUNKS_PATH.open(encoding="utf-8"))}
    items = [json.loads(line) for line in DRAFT.open(encoding="utf-8")]
    done = {json.loads(line)["id"] for line in GOLDEN.open(encoding="utf-8")} if GOLDEN.exists() else set()
    todo = [it for it in items if it["id"] not in done]
    for n, it in enumerate(todo, 1):
        print("\n" + "=" * 100 + f"\n[{n}/{len(todo)}] {it['id']}  ({len(done) + n - 1} reviewed)\n")
        for cid in it["citations"]:
            c = chunks[cid]
            print(f"--- {cid} | {c['doc_short']} Điều {c['dieu']}. {c['dieu_title']}\n{c['text'][:2000]}\n")
        print(f"Q: {it['question']}\nA: {it['answer']}\nCITATIONS: {' '.join(it['citations'])}")
        cmd = input("\n[a]ccept  [e]dit  [d]rop  [q]uit > ").strip().lower()
        if cmd == "q":
            break
        if cmd == "e":
            it["question"] = input("question (enter = giữ): ").strip() or it["question"]
            it["answer"] = input("answer (enter = giữ): ").strip() or it["answer"]
            cites = input("citations, cách nhau bởi dấu cách (enter = giữ): ").split()
            if cites and all(c in chunks for c in cites):
                it["citations"] = cites
            elif cites:
                print("! citation id không tồn tại, giữ nguyên")
        it["status"] = "dropped" if cmd == "d" else "ok"
        with GOLDEN.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
