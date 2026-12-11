"""Context-building ablation: same retrieval hits, different ways to grow them into the LLM context.

No LLM calls: measures context recall (gold khoản present in the context) and context size per strategy.
Hits are dense + rerank top-5 on the raw question (no router rewrite), so absolute recall is a bit below production.

uv run python eval/run_context_eval.py
"""

import json
import time
from collections import defaultdict
from pathlib import Path

from legal_rag.generation import (
    SANCTION,
    TOP_K,
    WHOLE_ARTICLE_MAX_WORDS,
    articles,
    build_context,
    by_id,
    cites,
    links,
    rerank_ids,
)
from legal_rag.retrieval import search, with_amendments

EVAL = Path(__file__).parent


def short(art: list[dict]) -> bool:
    return sum(len(c["text"].split()) for c in art) <= WHOLE_ARTICLE_MAX_WORDS


def assemble(hits: list[dict], long_pick, extra=()) -> list[dict]:
    """Like build_context: short Điều whole, long Điều via long_pick(hit, art); extra ids join as single khoản."""
    picked: dict[tuple[str, str], set[str]] = {}
    for h in hits:
        key = (h["doc_id"], h["dieu"])
        art = articles()[key]
        picked.setdefault(key, set()).update([c["id"] for c in art] if short(art) else long_pick(h, art))
    for i in extra:
        picked.setdefault((by_id()[i]["doc_id"], by_id()[i]["dieu"]), set()).add(i)
    return with_amendments([c for key, ids in picked.items() for c in articles()[key] if c["id"] in ids])


def neighbours(hits: list[dict]) -> set[str]:
    return {n for h in hits for n in links().get(h["id"], ())}


def hit_plus_sanctions(h, art):
    return [h["id"], *(c["id"] for c in art if SANCTION.match(c["text"]))]


def strategies(question: str, hits: list[dict]) -> dict[str, list[dict]]:
    base = build_context(hits)
    nb = neighbours(hits) - {c["id"] for c in base}
    out = {
        "hits only": with_amendments(hits),
        "small-to-big": base,
        "+ graph all": assemble(hits, hit_plus_sanctions, nb),
        "+ graph top2 (prod)": build_context(hits, question),
    }
    for n in (3, 5):
        out[f"+ graph top{n}"] = assemble(hits, hit_plus_sanctions, rerank_ids(question, nb, n))
    out["+ graph top2 @512"] = assemble(hits, hit_plus_sanctions, rerank_ids(question, nb, 2, max_length=512))
    # graph replaces the sanction regex: long Điều keep hits + best-ranked neighbours only
    nb_all = neighbours(hits) - {h["id"] for h in hits}
    for n in (3, 5):
        out[f"graph only top{n}"] = assemble(hits, lambda h, art: [h["id"]], rerank_ids(question, nb_all, n))
    # competitor without a graph: rerank every khoản of a long hit Điều, keep the best n
    long_khoan = {
        c["id"] for h in hits if not short(art := articles()[(h["doc_id"], h["dieu"])]) for c in art
    }
    for n in (3, 5):
        keep = rerank_ids(question, long_khoan - {h["id"] for h in hits}, n)
        out[f"intra-article top{n}"] = assemble(hits, lambda h, art: [h["id"]], keep)
    return out


def main():
    golden_path = EVAL / "golden.jsonl"
    golden_path = golden_path if golden_path.exists() else EVAL / "golden_draft.jsonl"
    items = [json.loads(line) for line in golden_path.open(encoding="utf-8")]
    items = [it for it in items if it["status"] in ("ok", "draft") and it["citations"]]

    rows = defaultdict(list)  # strategy -> [(item, recall, ctx)]
    hop_ms = []
    for it in items:
        hits = search(it["question"], TOP_K, mode="dense", rerank=True)
        t = time.perf_counter()
        build_context(hits, it["question"])
        hop_ms.append((time.perf_counter() - t) * 1000)
        for name, ctx in strategies(it["question"], hits).items():
            gold = set(it["citations"])
            rows[name].append((it, len(gold & {c["id"] for c in ctx}) / len(gold), ctx))
    hop_ms.sort()
    print(
        f"golden={golden_path.name} items={len(items)} edges={sum(map(len, cites().values()))} "
        f"prod context build ms: median {hop_ms[len(hop_ms) // 2]:.0f}, max {hop_ms[-1]:.0f}\n"
    )

    cats = sorted({it["category"] for it in items})
    print(" | ".join(["strategy", "recall", *cats, "passages", "words"]))
    report = {}
    for name, rs in rows.items():
        by_cat = {cat: [r for it, r, _ in rs if it["category"] == cat] for cat in cats}
        report[name] = {
            "recall": sum(r for _, r, _ in rs) / len(rs),
            **{cat: sum(v) / len(v) for cat, v in by_cat.items()},
            "passages": sum(len(ctx) for *_, ctx in rs) / len(rs),
            "words": sum(len(c["text"].split()) for *_, ctx in rs for c in ctx) / len(rs),
            "multi_hop_misses": [it["id"] for it, r, _ in rs if r < 1 and it["category"] == "multi_hop"],
        }
        m = report[name]
        print(
            f"{name} | {m['recall']:.3f} | "
            + " | ".join(f"{m[cat]:.3f}" for cat in cats)
            + f" | {m['passages']:.1f} | {m['words']:.0f}"
        )
    for name, m in report.items():
        print(f"{name}: multi_hop misses {m['multi_hop_misses']}")
    (EVAL / "reports" / "context.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
