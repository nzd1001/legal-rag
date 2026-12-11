# 7. Serving và observability

Đưa pipeline ra thành sản phẩm dùng được: một HTTP API stream câu trả lời, một giao diện chat, và tracing để xem từng câu hỏi đã đi qua những bước nào.

Code: [src/legal_rag/api.py](../src/legal_rag/api.py), [ui/app.py](../ui/app.py) · Test: [tests/test_api.py](../tests/test_api.py)

## Chạy

```bash
docker compose up -d                                           # Qdrant
uv run python -m legal_rag.retrieval                           # index (chỉ cần một lần)
uv run --env-file .env uvicorn legal_rag.api:app --port 8000   # API
uv run --group ui streamlit run ui/app.py                      # UI: http://localhost:8501
```

`.env` cần có `OPENAI_API_KEY`. Các biến tuỳ chọn:
- `LLM_MODEL`: model LLM, mặc định `gpt-5.6-luna`;
- `QDRANT_URL`;
- `API_URL`: địa chỉ API mà UI gọi tới;
- `LANGFUSE_*`: bật tracing (xem bên dưới).

## Kiến trúc

```
Streamlit UI ──HTTP/SSE──▶ FastAPI ──▶ pipeline (generation.py)
 (không cần GPU)               │            ├─▶ OpenAI (route, generate)
                               │            ├─▶ bge-m3 + reranker trên GPU (lock chung)
                               │            └─▶ Qdrant (Docker)
                               └─▶ Langfuse (tuỳ chọn)
```

Hệ thống là một process API và một UI riêng, không tách thành microservice. Retrieval và generation có chung vòng đời, chung tài nguyên GPU và luôn được deploy cùng nhau. Tách thành nhiều service chỉ thêm độ trễ mạng và điểm hỏng, mà không giải quyết bài toán nào đang có.

## API

`POST /chat`

```json
{"question": "còn xe máy thì sao?",
 "history": [{"role": "user", "content": "Ô tô vượt đèn đỏ bị phạt bao nhiêu?"},
             {"role": "assistant", "content": "Phạt từ 18.000.000 đến 20.000.000 đồng [1]..."}],
 "session_id": "3f2a9c..."}
```

- `history`: tối đa 20 tin nhắn, mỗi tin nhắn tối đa 8000 ký tự. Router dùng 6 tin nhắn gần nhất, LLM sinh câu trả lời dùng 2 tin nhắn gần nhất (xem [04-agentic-workflow.md](04-agentic-workflow.md#hội-thoại-nhiều-lượt-memory)).
- `session_id` (tuỳ chọn, chỉ gồm `A-Z a-z 0-9 _ -`, tối đa 100 ký tự): dùng để gom các trace của một cuộc chat trong Langfuse.

Phản hồi là **Server-Sent Events**, dùng `EventSourceResponse` có sẵn trong FastAPI 0.166. Mỗi `data` là một dòng JSON:

| Event | Data | Khi nào |
|---|---|---|
| `sources` | Danh sách chunk của context, phần tử thứ i ứng với `[i]` | Trước token đầu tiên |
| `token` | Một đoạn text của câu trả lời | Nhiều lần |
| `done` | `{route, question, citations, warnings}` | Cuối stream |
| `error` | `{message}`, thông báo chung | Khi có lỗi giữa chừng |

- **Gửi `sources` trước** để UI có sẵn dữ liệu, hiển thị căn cứ pháp lý đúng với số `[n]` ngay khi câu trả lời kết thúc.
- **Báo lỗi trong stream**: khi đã stream, status 200 đã được gửi đi, nên lỗi được báo bằng event `error`. Chi tiết chỉ ghi ở log server.
- **Server không lưu trạng thái**: history do client gửi lên mỗi lần, nên server không cần session store.
- `GET /health` trả `{"status": "ok"}`.

### Khởi động và tài nguyên

- **Nạp sẵn model khi khởi động**: hàm `lifespan` chạy một truy vấn tìm kiếm thử khi server bật. Truy vấn này nạp bge-m3 và reranker lên GPU, đồng thời kiểm tra Qdrant và collection. Mất khoảng 40s, và `/health` chỉ trả lời sau đó, nên:
  - request đầu tiên của người dùng không phải chờ nạp model;
  - thiếu index thì deploy lỗi ngay, không đợi tới request đầu tiên mới lỗi.
- **Thread**: endpoint là một sync generator, FastAPI chạy nó trong threadpool. Các lời gọi OpenAI và Qdrant chạy song song được; phần chạy model trên GPU đi qua một lock chung (xem [02-retrieval.md](02-retrieval.md#lock-gpu)).

## UI

Streamlit, chỉ gọi API qua HTTP, không import pipeline, nên chạy được trên máy không có GPU.

- Chat nhiều lượt. Lịch sử giữ trong `st.session_state`; mỗi request gửi **6 tin nhắn gần nhất** và một `session_id` (uuid, mỗi phiên trình duyệt một mã). Trước đây UI gửi toàn bộ lịch sử, nên từ câu hỏi thứ 11 request vượt giới hạn 20 tin nhắn và bị API trả 422.
- Spinner "Đang tra cứu văn bản…" hiện tới khi có token đầu tiên, rồi câu trả lời stream bằng `st.write_stream`.
- Mục **"Căn cứ pháp lý (n)"** mở ra được, chỉ chứa các đoạn **được trích dẫn**: tên văn bản, Điều, khoản, tiêu đề và nguyên văn.
- Cảnh báo từ bước kiểm tra đầu ra hiện dạng "⚠️ Cần kiểm tra lại: …".
- Có dòng disclaimer: chỉ mang tính tham khảo, không thay thế tư vấn pháp lý.

## Observability (Langfuse)

Tracing bật khi `.env` có `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` và `LANGFUSE_BASE_URL` (Langfuse Cloud hoặc tự host). Không có key thì code dùng client `openai` thường và `observe` không làm gì: không cảnh báo, không tốn thêm chi phí.

Mỗi câu hỏi là một trace `chat` gồm:
- span `route`: lời gọi LLM định tuyến, kèm structured output;
- span `retrieve` (loại retriever);
- generation của LLM sinh câu trả lời: prompt, token, chi phí, latency. Phần này được ghi tự động nhờ wrapper `langfuse.openai`.

Các trace của cùng một cuộc chat được gom theo **`session_id`**, đặt bằng `propagate_attributes()` ngay đầu thân generator `_stream_answer`. Wrapper của `observe` chạy mọi lần lặp của generator trong cùng một context, nên các span sinh ra sau `yield` (lời gọi LLM sinh câu trả lời) vẫn mang `session_id`. Đã kiểm tra bằng in-memory span exporter của OpenTelemetry: cả 4 span `chat`, `route`, `retrieve` và generation đều có `session.id`.

Đầu vào của trace là **câu hỏi đã che dữ liệu cá nhân** (xem [05-guardrails.md](05-guardrails.md#che-cccd-và-sđt)). Output của trace `chat` không được ghi (`capture_output=False`), vì phần này là toàn bộ context, quá lớn; text câu trả lời đã có trong generation của LLM.

Đã kiểm tra trên Langfuse tự host: một câu hỏi tạo một trace `chat` gồm `route`, generation của router, `retrieve` và generation sinh câu trả lời; mọi observation đều mang `session_id`.

## Latency đo thực tế

API chạy local, GPU RTX 4060 Laptop, `gpt-5.6-luna`:

| Nhánh | Thời gian đến khi trả lời xong |
|---|---|
| out_of_scope | 1,6s |
| chitchat | 3,5s |
| legal | 6–7s (route khoảng 1,5s, retrieve khoảng 0,5s, phần còn lại là sinh câu trả lời) |

## Chưa làm

- Docker image cho API và Compose gồm API, UI và Qdrant; CI chạy ruff và pytest.
- Rate limit và xác thực cho API.
- Liên kết kết quả eval với Langfuse (score theo trace) để theo dõi chất lượng theo thời gian.
