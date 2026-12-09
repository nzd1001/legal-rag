"""Retrieval evaluation against the golden set (items with status "ok"; out_of_scope excluded).

uv run python eval/run_eval.py --retriever bm25
uv run python eval/run_eval.py --retriever bm25 --golden eval/golden_draft.jsonl   # unreviewed sanity check
"""

import argparse
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from legal_rag.ingest import CHUNKS_PATH

EVAL = Path(__file__).parent
K = (1, 3, 5, 10)


def article(chunk_id: str) -> str:
    return chunk_id.split("/k")[0]


def score(gold: list[str], ranked: list[str]) -> dict[str, float]:
    """Recall@k and MRR@10 at khoản level (exact chunk) and điều level (parent article)."""
    out = {}
    for level, key in (("khoan", lambda x: x), ("dieu", article)):
        g, r = {key(x) for x in gold}, list(dict.fromkeys(map(key, ranked)))
        for k in K:
            out[f"{level}_R@{k}"] = len(g & set(r[:k])) / len(g)
        out[f"{level}_MRR"] = next((1 / (i + 1) for i, x in enumerate(r[:10]) if x in g), 0.0)
    return out


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def bm25(chunks: list[dict], k1: float = 1.5, b: float = 0.75):
    """Plain BM25 over syllables: the no-ML baseline every other retriever must beat."""
    docs = [Counter(tokenize(f"{c['dieu_title']}\n{c['text']}")) for c in chunks]
    lens = [sum(d.values()) for d in docs]
    avgdl, n = sum(lens) / len(lens), len(docs)
    df = Counter(t for d in docs for t in d)
    idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def retrieve(query: str, k: int = 10) -> list[str]:
        q = tokenize(query)
        scores = [
            sum(idf[t] * d[t] * (k1 + 1) / (d[t] + k1 * (1 - b + b * ln / avgdl)) for t in q if t in d)
            for d, ln in zip(docs, lens, strict=True)
        ]
        return [chunks[i]["id"] for i in sorted(range(n), key=scores.__getitem__, reverse=True)[:k]]

    return retrieve


def qdrant(**opts):
    def factory(_chunks):
        from legal_rag.retrieval import search

        return lambda q, k=10, **extra: [c["id"] for c in search(q, k, **opts, **extra)]

    return factory


def rewrite_then(base):
    """Query rewriting into legal terms (1 LLM call/query; needs --env-file .env)."""

    def factory(chunks):
        from legal_rag.generation import route

        retrieve = base(chunks)
        return lambda q, k=10: retrieve(q, k, expansions=[route(q).legal_query or q])

    return factory


# Ablation ladder: each row adds one component to the previous.
RETRIEVERS = {
    "bm25": bm25,
    "dense": qdrant(mode="dense"),
    "sparse": qdrant(mode="sparse"),
    "hybrid": qdrant(mode="hybrid"),
    "hybrid+rerank@30x1024": qdrant(mode="hybrid", rerank=True, candidates=30, rerank_max_length=1024),
    "dense+rerank@30x1024": qdrant(mode="dense", rerank=True, candidates=30, rerank_max_length=1024),
    # latency trade-off: fewer candidates, shorter passages for the cross-encoder (= pipeline default)
    "dense+rerank@20x512": qdrant(mode="dense", rerank=True, candidates=20, rerank_max_length=512),
    "dense+rerank@20x512+amend": qdrant(
        mode="dense", rerank=True, candidates=20, rerank_max_length=512, amendments=True
    ),
    "dense+rerank@20x512+rewrite": rewrite_then(
        qdrant(mode="dense", rerank=True, candidates=20, rerank_max_length=512)
    ),
}
COLS = ["khoan_R@1", "khoan_R@5", "khoan_R@10", "khoan_MRR", "dieu_R@1", "dieu_R@5", "dieu_MRR"]


def evaluate(name: str, items: list[dict], chunks: list[dict]) -> dict:
    retrieve = RETRIEVERS[name](chunks)
    retrieve("khởi động", 1)  # warm-up: model loading must not count as query latency
    per_cat: dict[str, list[dict]] = defaultdict(list)
    t0 = time.perf_counter()
    for it in items:
        s = score(it["citations"], retrieve(it["question"], 10))
        per_cat[it["category"]].append(s)
        per_cat["ALL"].append(s)
    report = {
        cat: {c: round(sum(s[c] for s in ss) / len(ss), 3) for c in ss[0]} for cat, ss in per_cat.items()
    }
    report["ALL"]["latency_ms"] = round((time.perf_counter() - t0) / len(items) * 1000)
    print(f"\nretriever={name} n={len(items)}  latency={report['ALL']['latency_ms']}ms/query")
    print(f"{'category':<12}{'n':>4}" + "".join(f"{c:>12}" for c in COLS))
    for cat in sorted(report, key=lambda c: c == "ALL"):
        print(f"{cat:<12}{len(per_cat[cat]):>4}" + "".join(f"{report[cat][c]:>12.3f}" for c in COLS))
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retriever", choices=[*RETRIEVERS, "all"], required=True)
    default = EVAL / "golden.jsonl"
    ap.add_argument(
        "--golden", type=Path, default=default if default.exists() else EVAL / "golden_draft.jsonl"
    )
    args = ap.parse_args()

    chunks = [json.loads(line) for line in CHUNKS_PATH.open(encoding="utf-8")]
    items = [json.loads(line) for line in args.golden.open(encoding="utf-8")]
    items = [it for it in items if it["status"] in ("ok", "draft") and it["category"] != "out_of_scope"]
    print(f"golden={args.golden.name}")
    names = list(RETRIEVERS) if args.retriever == "all" else [args.retriever]
    reports = {name: evaluate(name, items, chunks) for name in names}

    out = EVAL / "reports"
    out.mkdir(exist_ok=True)
    for name, rep in reports.items():
        (out / f"retrieval_{name.replace('/', '-')}.json").write_text(json.dumps(rep, indent=1))
    if len(reports) > 1:  # markdown ablation table for the README
        cats = [c for c in reports[names[0]] if c != "ALL"]
        head = [
            "retriever",
            "khoản R@5",
            "khoản MRR",
            "điều R@5",
            *(f"{c} khoản R@5" for c in cats),
            "ms/query",
        ]
        rows = [
            [n, r["ALL"]["khoan_R@5"], r["ALL"]["khoan_MRR"], r["ALL"]["dieu_R@5"]]
            + [r[c]["khoan_R@5"] for c in cats]
            + [r["ALL"]["latency_ms"]]
            for n, r in reports.items()
        ]
        md = "\n".join("| " + " | ".join(map(str, row)) + " |" for row in [head, ["---"] * len(head), *rows])
        (out / "ablation.md").write_text(f"golden: {args.golden.name}, n={len(items)}\n\n{md}\n")
        print("\n" + md)


if __name__ == "__main__":
    main()
