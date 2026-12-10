# legal-rag

[![ci](https://github.com/nzd1001/legal-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/nzd1001/legal-rag/actions/workflows/ci.yml)

RAG chatbot hỏi đáp pháp luật giao thông đường bộ Việt Nam: trả lời có trích dẫn điều, khoản; được đánh giá bằng golden set.

## Tài liệu

| Phần | Nội dung |
|---|---|
| [1. Data ingestion](docs/01-data-ingestion.md) | PDF Công báo → cấu trúc Chương/Điều/Khoản → chunk theo khoản; liên kết văn bản sửa đổi |
| [2. Retrieval](docs/02-retrieval.md) | bge-m3 + Qdrant + reranker; bảng ablation; tối ưu latency |
| [3. Generation](docs/03-generation.md) | Small-to-big, prompt 8 quy tắc, trích dẫn `[n]`, streaming |
| [4. Luồng xử lý (agentic)](docs/04-agentic-workflow.md) | Router chitchat / out_of_scope / legal; memory hội thoại; vì sao là workflow chứ không phải agent tự do |
| [5. Guardrails](docs/05-guardrails.md) | Che CCCD/SĐT, giới hạn phạm vi, kiểm tra con số trong câu trả lời |
| [6. Evaluation](docs/06-evaluation.md) | Golden set, chỉ số retrieval và generation, phân tích lỗi, unit test |
| [7. Serving & observability](docs/07-serving-observability.md) | FastAPI SSE, Streamlit, Langfuse |
| [8. Infrastructure](docs/08-infrastructure.md) | Docker (GPU), Compose, CI; vì sao không dùng K8s |

## Dữ liệu

Các văn bản hiện hành, lấy từ nguồn chính thức (Công báo Chính phủ). Danh sách nằm trong [data/sources.toml](data/sources.toml):

| Văn bản | Vai trò |
|---|---|
| Luật TTATGTĐB 36/2024/QH15 (văn bản hợp nhất, gồm sửa đổi bởi Luật 118/2025) | Quy tắc giao thông, giấy phép lái xe |
| NĐ 168/2024/NĐ-CP | Mức phạt, trừ điểm giấy phép lái xe |
| NĐ 238/2026/NĐ-CP | Sửa đổi NĐ 168, có hiệu lực từ 15/08/2026 |

## Ingestion

```bash
uv sync
uv run python -m legal_rag.ingest   # tải PDF -> data/raw, xuất chunk -> data/processed/chunks.jsonl
uv run pytest
```

Pipeline gồm các bước:

1. **Đọc PDF bằng PyMuPDF theo từng span**. Text được giữ hay bỏ dựa vào cỡ font, nên không cần regex dọn rác:
   - Body 14pt: giữ.
   - Footnote của văn bản hợp nhất (12pt), số footnote (9pt) và dấu chữ ký số (8pt): bỏ.
   - Header Công báo và các dòng "Tiếp theo / Xem tiếp" khi văn bản bị chia sang nhiều số Công báo: bỏ.
2. **Dựng cấu trúc Chương → Mục → Điều → Khoản**:
   - Heading được nhận diện bằng chữ in đậm.
   - Số Điều và số Khoản phải **tăng tuần tự**. Nhờ vậy parser không nhận nhầm dòng xuống hàng bắt đầu bằng số, cũng như Điều được trích dẫn trong văn bản sửa đổi.
3. **Chunk theo Khoản**, kèm metadata Chương, Mục, Điều và tiêu đề Điều để trích dẫn. Khoản đã bị bãi bỏ thì loại.
4. **Văn bản sửa đổi** (NĐ 238): chunk theo Điều, gắn `amends_dieu` là các Điều của NĐ 168 mà nó sửa. Khi retrieval lấy được một Điều của NĐ 168, phần sửa đổi tương ứng sẽ được đưa kèm.

Kết quả: 799 chunk, gồm 89 Điều Luật, 55 Điều NĐ 168 và 21 Điều NĐ 238.

## Chạy

**Docker Compose** (cần GPU NVIDIA và `.env` có `OPENAI_API_KEY`; chi tiết ở [docs/08-infrastructure.md](docs/08-infrastructure.md)):

```bash
docker compose up -d --build                                # qdrant + api + ui
docker compose run --rm api python -m legal_rag.ingest      # lần đầu
docker compose run --rm api python -m legal_rag.retrieval   # lần đầu
# UI: http://localhost:8501
```

**Chạy local bằng uv** (khi phát triển):

```bash
docker compose up -d qdrant                # chỉ Qdrant
uv run python -m legal_rag.retrieval       # index chunk vào Qdrant (bge-m3, GPU)
uv run --env-file .env uvicorn legal_rag.api:app --port 8000
uv run --group ui streamlit run ui/app.py  # http://localhost:8501
```

`.env` cần có `OPENAI_API_KEY`. Model LLM mặc định là `gpt-5.6-luna`, đổi bằng biến `LLM_MODEL`.

**API**: `POST /chat` nhận `{"question": "...", "history": [{"role": "user|assistant", "content": "..."}], "session_id": "..."}` và trả về [Server-Sent Events](https://html.spec.whatwg.org/multipage/server-sent-events.html) theo thứ tự:

| Event | Data |
|---|---|
| `sources` | Các đoạn context, đánh số [n] theo đúng số được trích dẫn trong câu trả lời |
| `token` | Từng phần câu trả lời (nhiều event) |
| `done` | `{route, question, citations, warnings}`. `question` là câu hỏi đã viết lại thành câu độc lập nếu có history |
| `error` | Lỗi xảy ra giữa chừng. Status 200 đã được gửi nên lỗi được báo trong stream |

`sources` được gửi trước token đầu tiên, nhờ vậy UI hiển thị được căn cứ pháp lý ngay khi câu trả lời đang stream.

- **Khởi động**: lifespan nạp bge-m3 và reranker lên GPU, đồng thời gọi thử Qdrant. Server chỉ nhận request sau bước này (khoảng 40s): request đầu tiên không phải chờ nạp model, còn index thiếu sẽ làm deploy lỗi ngay.
- **GPU**: mọi lượt chạy model đi qua một lock chung, vì tokenizer HF không thread-safe và một GPU 8 GB không lợi gì khi chạy song song.
- **UI** chỉ gọi API qua HTTP, không import pipeline, nên chạy được trên máy không có GPU (`API_URL`).

### Luồng xử lý và guardrail

```
câu hỏi + history
  └─ route (1 lời gọi LLM, structured output)
       ├─ chitchat      → trả lời ngắn từ router, không nêu nội dung pháp lý
       ├─ out_of_scope  → câu từ chối cố định
       └─ legal         → câu hỏi độc lập + truy vấn thuật ngữ pháp lý
                            → dense + rerank → small-to-big + văn bản sửa đổi → generate (stream)
                            → kiểm tra đầu ra → event `warning` trong `done`
```

Đây là một **workflow có rẽ nhánh**, không phải agent tự do. Với một corpus nhỏ, domain hẹp, hành vi cần dự đoán được và đo được bằng eval, nên không có vòng lặp LLM tự gọi tool.

- **Router** gộp hai bước LLM trước đây thành một:
  - Viết lại câu hỏi nối tiếp thành câu độc lập.
  - Viết lại sang thuật ngữ pháp lý.

  Nhờ đó câu chào hỏi và câu ngoài phạm vi không tốn retrieval: khoảng 1,5–3,5s thay vì khoảng 7s. Câu hỏi luật cũng nhanh hơn vì bớt một lời gọi LLM. Khi phân vân, router chọn `legal`: chạy RAG thừa thì rẻ, bỏ sót câu hỏi thật thì đắt.

  Khác repo mẫu: câu ngoài phạm vi bị **từ chối**, chứ không để LLM tự trả lời mà không có căn cứ.
- **Che thông tin cá nhân ở đầu vào**: số CCCD (12 chữ số) thành `[CCCD]`; số điện thoại (`0…`, `+84`, `84`, có hoặc không có dấu cách / chấm / gạch) thành `[SĐT]`.
  - Bước này chạy trước mọi thứ, kể cả Langfuse, nên các số này không đến OpenAI và không nằm trong trace. Câu trả lời cũng không bao giờ cần đến chúng.
  - Regex được viết để không nuốt nhầm số liệu pháp lý: số tiền (`4.000.000`, `150000000`), năm, số hiệu văn bản.
- **Kiểm tra đầu ra** (tất định, khoảng 1ms, chạy sau khi stream xong):
  - Câu trả lời không phải từ chối thì phải có trích dẫn [n] hợp lệ.
  - Mọi số tiền (`4.000.000`, `4 triệu`) và số điểm trừ phải xuất hiện trong **đúng các đoạn được trích dẫn**.

  Nếu vi phạm, UI hiện cảnh báo "Cần kiểm tra lại" cạnh câu trả lời. Câu trả lời đã stream rồi nên không bị chặn; người dùng được báo và có sẵn đoạn văn bản để tự đối chiếu.

**Tracing (Langfuse)**: bật khi `.env` có `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` và `LANGFUSE_BASE_URL` (Langfuse Cloud hoặc self-host). Mỗi câu hỏi là một trace gồm:

- span route (định tuyến) và span retrieval;
- các lời gọi LLM, kèm prompt, token, chi phí và latency.

Không có key thì tracing tắt hoàn toàn, không tốn thêm chi phí.

## Evaluation

### Golden set

LLM (`gpt-5.5`) sinh bản nháp từ các chunk, sau đó **người review từng câu**:

```bash
uv run --env-file .env python eval/generate_golden.py   # -> eval/golden_draft.jsonl
uv run python eval/review.py                            # accept / edit / drop -> eval/golden.jsonl
```

| Nhóm | Kiểm tra gì |
|---|---|
| `fact` | Quy tắc trong Luật TTATGTĐB |
| `fine` | Mức phạt của một hành vi (NĐ 168) |
| `multi_hop` | Cần ≥ 2 khoản để trả lời: mức phạt + trừ điểm / tước bằng |
| `amended` | Đáp án đúng phải theo NĐ 238 (văn bản sửa đổi) |
| `out_of_scope` | Câu hỏi ngoài phạm vi, chatbot phải từ chối |

Câu hỏi được sinh ra theo **ngôn ngữ đời thường, không chép từ ngữ pháp lý**. Nếu câu hỏi lặp lại đúng từ trong văn bản, retrieval sẽ dễ một cách giả tạo.

### Retrieval

```bash
uv run python eval/run_eval.py --retriever bm25
```

Recall@k và MRR được tính ở mức **khoản** (khớp đúng chunk) và mức **Điều** (vì small-to-big đưa cả Điều cha vào context).

Kết quả ablation: 140 câu hỏi trong phạm vi, GPU RTX 4060 Laptop. Embedding dùng bge-m3, reranker dùng bge-reranker-v2-m3, vector DB là Qdrant.

| Retriever | khoản R@5 | khoản MRR | điều R@5 | multi_hop R@5 | amended R@5 | ms/query |
|---|---|---|---|---|---|---|
| BM25 (âm tiết) | 0.604 | 0.512 | 0.786 | 0.325 | 0.438 | 3 |
| dense | 0.748 | 0.665 | 0.914 | 0.425 | 0.510 | 44 |
| sparse (bge-m3) | 0.649 | 0.541 | 0.829 | 0.350 | 0.427 | 41 |
| hybrid (dense + sparse, RRF) | 0.715 | 0.637 | 0.904 | 0.450 | 0.385 | 41 |
| hybrid + rerank@30×1024 | 0.823 | 0.762 | 0.936 | 0.600 | 0.573 | 1368 |
| dense + rerank@30×1024 | 0.845 | 0.765 | 0.936 | 0.625 | 0.672 | 1205 |
| **dense + rerank@20×512** (mặc định) | **0.834** | **0.768** | 0.932 | 0.550 | 0.672 | **470** |
| + gắn văn bản sửa đổi | 0.818 | 0.752 | 0.918 | 0.500 | **0.786** | 446 |
| + query rewriting (LLM) | 0.830 | 0.768 | **0.950** | 0.525 | 0.672 | 3046 |

`rerank@N×L` là rerank N ứng viên, mỗi cặp câu hỏi–đoạn văn cắt tối đa L token.

Những gì số liệu cho thấy:

- **Reranker là bước có lợi lớn nhất**: khoản R@5 tăng khoảng 10 điểm.
- **Hybrid không giúp được gì.** Sparse của bge-m3 yếu hơn dense nhiều, nên khi gộp bằng RRF với trọng số ngang nhau thì kết quả còn kém dense đơn thuần. Vì vậy pipeline chỉ dùng dense.
- **Latency reranker giảm từ 2,2s xuống 0,47s mà chất lượng không đổi**, nhờ hai thay đổi:
  - Gọi model trực tiếp qua transformers thay cho `FlagReranker`: điểm số giữ nguyên, bớt khoảng 0,6s overhead.
  - Giảm từ 30 ứng viên × 1024 token xuống 20 × 512.
- **Gắn văn bản sửa đổi** làm R@5 nhóm `amended` tăng 0,67 → 0,79. Các nhóm khác giảm nhẹ vì chunk sửa đổi được chèn vào đẩy các kết quả khác xuống. Bước này dựng context cho LLM chứ không xếp hạng lại, nên đánh giá đúng nằm ở *context recall* trong eval generation.
- **Query rewriting** (LLM đổi câu hỏi đời thường sang thuật ngữ pháp lý, lấy hợp ứng viên của hai câu, rerank theo câu gốc) chỉ tăng điều R@5 0,932 → 0,950, khoản R@5 không đổi, nhưng tốn thêm khoảng 2,5s mỗi câu.
- Chênh lệch khoảng 0,02 tương ứng chừng 3 câu trên 140, chưa đủ để kết luận cấu hình nào hơn.

### Generation

```bash
uv run python eval/run_gen_eval.py            # --limit 5 để chạy thử
```

Mỗi câu hỏi được chạy qua toàn bộ pipeline. LLM-as-judge chấm hai tiêu chí: **correct** (đúng ý đáp án mẫu) và **faithful** (mọi ý trong câu trả lời đều có trong context). Ngoài ra đo các chỉ số không cần LLM:

- *context recall*: Điều đúng có nằm trong context không.
- *cite recall*: câu trả lời có trích dẫn [n] trỏ đúng Điều không.
- *false refusal*: câu trong phạm vi nhưng bị từ chối.

Câu ngoài phạm vi được tính đúng khi hệ thống từ chối.

| Lần chạy | correct | faithful | context recall | cite recall | false refusal |
|---|---|---|---|---|---|
| v1 | 0.891 | 0.771 | 0.907 | 0.886 | 0.071 |
| v2 | **0.902** | **0.971** | **0.924** | **0.896** | **0.058** |

v2 có 164 câu, trong đó 25 câu ngoài phạm vi đều bị từ chối đúng (1.0). Một câu lỗi API do bị bộ lọc an toàn của OpenAI chặn. Latency trung bình: retrieval 3,3s (gồm cả lời gọi rewrite), generation 3,5s.

Đọc từng câu faithful = false ở v1 cho thấy ba nguyên nhân. v2 sửa cả ba:

1. **LLM tự bịa ngày hiệu lực**, vì context không có ngày. Sửa: header của mỗi đoạn context ghi ngày hiệu lực của văn bản.
2. **Gán nhầm hình phạt bổ sung** (trừ điểm, tước bằng) cho hành vi không được khoản đó dẫn chiếu. Sửa: thêm quy tắc vào prompt, chỉ áp dụng khi khoản xử phạt dẫn chiếu đúng điểm/khoản.
3. **Câu hỏi đời thường lệch thuật ngữ pháp lý**, dẫn tới retrieve hụt. Sửa: query rewriting.

Faithful tăng chủ yếu nhờ (1) và (2). Hai bản sửa này chỉ đổi prompt và context, không làm chậm pipeline.

Lưu ý khi đọc số liệu:

- Judge và generator cùng là `gpt-5.6-luna`, nên có thể thiên vị câu trả lời của chính mình.
- Golden set vẫn là bản nháp do LLM sinh, chưa được người duyệt hết.

### Giới hạn đã biết

- NĐ 238 chưa được hợp nhất tự động vào NĐ 168; hai văn bản được liên kết qua metadata.
- **Bẫy từ vựng "xe máy"**:
  - Câu "xe máy vượt đèn đỏ" khớp mạnh với tiêu đề Điều 8 NĐ 168 ("xe **máy** chuyên dùng").
  - Điều 7 (xe mô tô, xe gắn máy, là Điều đúng) bị đẩy khỏi top 5, và hệ thống từ chối trả lời.
  - Reranker chấm theo câu gốc nên không sửa được lỗi này.
  - Đây là việc đầu tiên của giai đoạn tối ưu độ chính xác.
- Câu "ô tô không thắt dây an toàn" thiếu mức phạt cho người lái (Điều 6 NĐ 168 không được retrieve).
- **Guardrail chưa có**:
  - Che biển số xe, email.
  - Phát hiện prompt injection. Rủi ro thấp vì hệ thống không có tool và corpus là văn bản chính thức, nhưng client vẫn có thể giả lượt `assistant` trong history.
- Router và kiểm tra đầu ra chưa được đánh giá trên golden set. `run_gen_eval.py` đã chạy qua đúng pipeline này và báo thêm `routed_away` (câu trong phạm vi bị định tuyến nhầm) cùng `warned`.
- 14 khoản dài hơn 600 từ (liệt kê nhiều điểm). Chunk theo điểm hay theo khoản sẽ được quyết định bằng eval.
- Link tải trên Công báo (`g7.cdnchinhphu.vn`) có token. Nếu link hết hạn, cần lấy lại trên trang văn bản ở congbao.chinhphu.vn.
