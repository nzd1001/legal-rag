# legal-rag

[![ci](https://github.com/nzd1001/legal-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/nzd1001/legal-rag/actions/workflows/ci.yml)

RAG chatbot hỏi đáp pháp luật giao thông đường bộ Việt Nam. Câu trả lời có trích dẫn đến từng điều, khoản; chất lượng được đo bằng golden set.

**Stack:** bge-m3 · bge-reranker-v2-m3 · Qdrant · OpenAI API · FastAPI (SSE) · Streamlit · Langfuse · Docker (GPU) · GitHub Actions

## Kiến trúc

```mermaid
flowchart TB
    subgraph indexing["Indexing (offline)"]
        direction LR
        pdf["PDF Công báo<br/>Luật 36 · NĐ 168 · NĐ 238"] --> parse["Parse cấu trúc<br/>Chương → Điều → Khoản"]
        parse --> chunks[("799 chunk<br/>theo khoản")]
        chunks --> embed["bge-m3<br/>dense 1024"]
        embed --> qdrant[("Qdrant")]
        chunks --> refs[("Graph trích dẫn<br/>696 cạnh")]
    end

    subgraph serving["Hỏi đáp (online)"]
        ui["Streamlit UI"] -- "POST /chat" --> api["FastAPI · SSE"]
        api --> pii["Che CCCD / SĐT"]
        pii --> router{"Router<br/>1 lời gọi LLM"}
        router -- chitchat --> reply["Trả lời ngắn"]
        router -- out_of_scope --> refuse["Từ chối"]
        router -- legal --> retrieve["Dense retrieval<br/>câu hỏi + truy vấn pháp lý"]
        retrieve --> rerank["bge-reranker-v2-m3<br/>top 5 khoản"]
        rerank --> ctx["Dựng context<br/>small-to-big · graph hop · văn bản sửa đổi"]
        ctx --> llm["LLM sinh câu trả lời<br/>trích dẫn [n] · stream"]
        llm --> check["Kiểm tra số tiền / số điểm<br/>với đoạn được trích dẫn"]
        check -- "sources · token · done" --> ui
    end

    qdrant -.-> retrieve
    refs -.-> ctx
    api -.-> langfuse[("Langfuse<br/>tracing")]
```

## Dữ liệu

| Văn bản | Nội dung |
|---|---|
| Luật TTATGTĐB 36/2024/QH15 (hợp nhất) | Quy tắc giao thông, giấy phép lái xe |
| NĐ 168/2024/NĐ-CP | Mức phạt, trừ điểm giấy phép lái xe |
| NĐ 238/2026/NĐ-CP | Sửa đổi NĐ 168 |

PDF Công báo được parse thành cấu trúc Chương → Điều → Khoản và chunk theo khoản: 799 chunk, 696 cạnh trích dẫn giữa các khoản.

## Kết quả

Golden set: 165 câu (fact, fine, multi_hop, amended, out_of_scope), câu hỏi viết theo ngôn ngữ đời thường.

**Retrieval** (140 câu trong phạm vi, RTX 4060 Laptop):

| Retriever | khoản R@5 | khoản MRR | điều R@5 | ms/query |
|---|---|---|---|---|
| BM25 | 0.604 | 0.512 | 0.786 | 3 |
| dense (bge-m3) | 0.748 | 0.665 | 0.914 | 44 |
| hybrid (dense + sparse, RRF) | 0.715 | 0.637 | 0.904 | 41 |
| **dense + rerank** | **0.834** | **0.768** | **0.932** | 470 |

**Dựng context** (cùng hits, 140 câu):

| | context recall | multi_hop |
|---|---|---|
| Chỉ 5 khoản retrieve được | 0.847 | 0.550 |
| + small-to-big | 0.907 | 0.900 |
| **+ graph trích dẫn** | **0.914** | **0.950** |

**Generation** (165 câu, LLM-as-judge):

| correct | faithful | context recall | cite recall | false refusal | out_of_scope bị từ chối |
|---|---|---|---|---|---|
| 0.902 | 0.971 | 0.924 | 0.896 | 0.058 | 1.000 |

## Chạy

Cần GPU NVIDIA và file `.env` có `OPENAI_API_KEY`.

```bash
docker compose up -d --build                                # qdrant + api + ui
docker compose run --rm api python -m legal_rag.ingest      # lần đầu: tải PDF, chunk
docker compose run --rm api python -m legal_rag.retrieval   # lần đầu: index vào Qdrant
# UI: http://localhost:8501
```

Phát triển local:

```bash
uv sync
docker compose up -d qdrant
uv run --env-file .env uvicorn legal_rag.api:app --port 8000
uv run --group ui streamlit run ui/app.py
uv run pytest
```

Tracing: thêm `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` vào `.env`. Mỗi câu hỏi là một trace (router → retrieve → generation), có token, chi phí, latency và `session_id`:

![Langfuse trace](image/langfuse.png)

**API:** `POST /chat` với `{"question", "history", "session_id"}`, trả về SSE: `sources` → `token`… → `done` (`route`, `citations`, `warnings`).

## Tài liệu

| Phần | Nội dung |
|---|---|
| [1. Data ingestion](docs/01-data-ingestion.md) | Parse PDF, chunk theo khoản, liên kết văn bản sửa đổi |
| [2. Retrieval](docs/02-retrieval.md) | bge-m3, Qdrant, reranker, ablation |
| [3. Generation](docs/03-generation.md) | Small-to-big, graph trích dẫn, prompt, trích dẫn `[n]` |
| [4. Luồng xử lý](docs/04-agentic-workflow.md) | Router, memory hội thoại |
| [5. Guardrails](docs/05-guardrails.md) | Che dữ liệu cá nhân, giới hạn phạm vi, kiểm tra đầu ra |
| [6. Evaluation](docs/06-evaluation.md) | Golden set, chỉ số, cách chạy eval |
| [7. Serving & observability](docs/07-serving-observability.md) | FastAPI SSE, Streamlit, Langfuse |
| [8. Infrastructure](docs/08-infrastructure.md) | Docker, Compose, CI |
