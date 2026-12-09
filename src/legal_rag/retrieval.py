"""Retrieval: Qdrant (bge-m3 dense + sparse) -> optional rerank -> attach amendments.

Index: uv run python -m legal_rag.retrieval   (needs Qdrant: docker compose up -d)
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from collections import defaultdict
from functools import cache

from qdrant_client import QdrantClient, models

from legal_rag.ingest import CHUNKS_PATH, load_sources

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
COLLECTION = "chunks"
# Defaults chosen by eval/run_eval.py ablation: dense + rerank of 20 candidates at 512 tokens matches the
# quality of 30 @ 1024 at ~2.5x lower latency; bge-m3 sparse / hybrid fusion did not help on this corpus.
CANDIDATES = 20
RERANK_MAX_LENGTH = 512
# HF fast tokenizers raise "Already borrowed" under concurrent use, and a single 8 GB GPU gains nothing from
# parallel forwards. ponytail: one global lock serialises GPU work (~0.5s/query); batch requests if QPS grows.
GPU_LOCK = threading.Lock()


def embed_text(c: dict) -> str:
    """Contextual header: the khoản alone often lacks the subject (vehicle type) that lives in the Điều title."""
    return f"{c['doc_short']} - Điều {c['dieu']}. {c['dieu_title']}\n{c['text']}"


@cache
def chunks() -> list[dict]:
    return [json.loads(line) for line in CHUNKS_PATH.open(encoding="utf-8")]


@cache
def client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL)


@cache
def m3():
    from FlagEmbedding import BGEM3FlagModel  # heavy import: only when embedding is needed

    return BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)


@cache
def reranker():
    # Plain transformers, not FlagReranker: same scores, ~600ms less overhead per query (measured).
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    name = "BAAI/bge-reranker-v2-m3"
    gpu = torch.cuda.is_available()
    model = AutoModelForSequenceClassification.from_pretrained(
        name, dtype=torch.float16 if gpu else torch.float32
    )
    return AutoTokenizer.from_pretrained(name), model.to("cuda" if gpu else "cpu").eval()


def rerank_scores(query: str, texts: list[str], max_length: int) -> list[float]:
    import torch

    tok, model = reranker()
    with GPU_LOCK, torch.inference_mode():
        enc = tok(
            [[query, t] for t in texts],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return model(**enc.to(model.device)).logits.view(-1).float().tolist()


def encode(texts: list[str], max_length: int = 512) -> tuple[list[list[float]], list[models.SparseVector]]:
    with GPU_LOCK:
        out = m3().encode(texts, batch_size=8, max_length=max_length, return_dense=True, return_sparse=True)
    sparse = [
        models.SparseVector(indices=[int(t) for t in w], values=[float(v) for v in w.values()])
        for w in out["lexical_weights"]
    ]
    return out["dense_vecs"].tolist(), sparse


def index() -> None:
    cs = chunks()
    dense, sparse = encode([embed_text(c) for c in cs], max_length=4096)  # longest khoản ~2.7k tokens
    cl = client()
    if cl.collection_exists(COLLECTION):
        cl.delete_collection(COLLECTION)
    cl.create_collection(
        COLLECTION,
        vectors_config={"dense": models.VectorParams(size=len(dense[0]), distance=models.Distance.COSINE)},
        sparse_vectors_config={"sparse": models.SparseVectorParams()},
    )
    cl.upload_points(
        COLLECTION,
        [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, c["id"])), vector={"dense": d, "sparse": s}, payload=c
            )
            for c, d, s in zip(cs, dense, sparse, strict=True)
        ],
    )
    print(f"indexed {len(cs)} chunks -> {QDRANT_URL}/collections/{COLLECTION}")


@cache
def amendment_map() -> dict[tuple[str, str], list[dict]]:
    """(amended doc id, điều) -> chunks of the amending document that change that article."""
    amends = {d["id"]: d["amends"] for d in load_sources() if "amends" in d}
    out = defaultdict(list)
    for c in chunks():
        for dieu in c["amends_dieu"]:
            out[(amends[c["doc_id"]], dieu)].append(c)
    return out


def with_amendments(results: list[dict]) -> list[dict]:
    """Insert amending chunks right after the first hit of the article they change (amended law wins)."""
    out, seen = [], set()
    for c in results:
        for x in [c, *amendment_map().get((c["doc_id"], c["dieu"]), [])]:
            if x["id"] not in seen:
                seen.add(x["id"])
                out.append(x)
    return out


def _first_stage(
    dense: list[float], sparse: models.SparseVector, mode: str, limit: int, prefetch: int
) -> list[dict]:
    if mode == "hybrid":
        res = client().query_points(
            COLLECTION,
            prefetch=[
                models.Prefetch(query=dense, using="dense", limit=prefetch),
                models.Prefetch(query=sparse, using="sparse", limit=prefetch),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
        )
    else:
        res = client().query_points(
            COLLECTION, query=dense if mode == "dense" else sparse, using=mode, limit=limit
        )
    return [p.payload for p in res.points]


def search(
    query: str,
    k: int = 10,
    mode: str = "dense",
    rerank: bool = False,
    amendments: bool = False,
    candidates: int = CANDIDATES,
    rerank_max_length: int = RERANK_MAX_LENGTH,
    expansions: list[str] = (),
) -> list[dict]:
    """`expansions`: extra phrasings of the query (e.g. rewritten into legal terms); their first-stage hits are
    unioned with the original's, and the reranker scores the union against the original question."""
    limit = candidates if rerank else k
    queries = [query, *expansions]
    dense, sparse = encode(queries)
    hits = {}
    for d, s in zip(dense, sparse, strict=True):
        for c in _first_stage(d, s, mode, limit, prefetch=candidates):
            hits.setdefault(c["id"], c)
    hits = list(hits.values())
    if not rerank:
        hits = hits[:k]
    else:
        scores = rerank_scores(query, [embed_text(c) for c in hits], rerank_max_length)
        hits = [c for _, c in sorted(zip(scores, hits, strict=True), key=lambda x: -x[0])][:k]
    return with_amendments(hits) if amendments else hits


if __name__ == "__main__":
    index()
