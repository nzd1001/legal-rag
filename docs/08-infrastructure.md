# 8. Infrastructure

Đóng gói và chạy toàn bộ hệ thống trên một máy có GPU bằng Docker Compose. CI kiểm tra lint, format và test ở mỗi lần push.

Code: [Dockerfile](../Dockerfile), [docker-compose.yml](../docker-compose.yml), [.dockerignore](../.dockerignore), [.github/workflows/ci.yml](../.github/workflows/ci.yml)

## Chạy bằng Docker Compose

Yêu cầu:
- Docker với GPU NVIDIA: Docker Desktop trên Windows/WSL2, hoặc Linux có `nvidia-container-toolkit`;
- file `.env` có `OPENAI_API_KEY`.

```bash
docker compose up -d --build                                # qdrant + api + ui
docker compose run --rm api python -m legal_rag.ingest      # lần đầu: tải PDF -> data/processed/chunks.jsonl
docker compose run --rm api python -m legal_rag.retrieval   # lần đầu: embed 799 chunk và index vào Qdrant
```

UI ở http://localhost:8501, API ở http://localhost:8000/docs.

Hai lệnh `run` chỉ cần chạy một lần: dữ liệu nằm trong `./data` trên máy host, index nằm trong volume `qdrant_data`.

| Service | Image | Port (host) | Ghi chú |
|---|---|---|---|
| `qdrant` | `qdrant/qdrant:v1.20.3` | `127.0.0.1:6333` | Volume `qdrant_data` |
| `api` | `legal-rag-api` (target `api`) | `127.0.0.1:8000` | GPU, mount `./data` và cache Hugging Face, healthcheck `/health` |
| `ui` | `legal-rag-ui` (target `ui`) | `8501` | Chỉ khởi động khi `api` đã healthy |

### Đo thực tế

Laptop RTX 4060 8 GB, Docker Desktop trên WSL2:

| | |
|---|---|
| Build lần đầu (cả hai image) | khoảng 7 phút, chủ yếu là tải torch và các gói CUDA |
| Build lại khi chỉ sửa code | vài giây (layer dependency được cache) |
| Image `api` / `ui` | 6,79 GB / 637 MB |
| API từ lúc start đến khi healthy (model đã có trong cache) | khoảng 45s |
| `ingest` / `retrieval` (index 799 chunk trên GPU) | vài giây / 53s |
| Một câu hỏi `legal` qua API trong container | 7,7s |

Đã kiểm tra trong container:
- `torch.cuda.is_available()` trả về True trên RTX 4060;
- process chạy bằng `uid=1000(app)`;
- file `chunks.jsonl` do container ghi ra có owner là 1000 trên host;
- UI gọi được `http://api:8000` qua DNS nội bộ của Compose.

**Sự cố đã gặp:** lần đầu `docker compose up` báo `Ports are not available … 127.0.0.1:6333`, dù không có tiến trình nào giữ port. Lúc đó cấu hình port của Qdrant vừa đổi từ `6333` sang `127.0.0.1:6333`, và Docker Desktop chưa nhả port của container cũ. Chạy lại `docker compose up -d` là được.

## Thiết kế image

**Một Dockerfile, hai target.**
- `api` chứa pipeline và torch.
- `ui` chỉ có streamlit và httpx (`uv sync --only-group ui`), không có torch.

UI không import pipeline nên không cần GPU. Image UI 637 MB, so với 6,8 GB của image API.

**Base là `python:3.12-slim` (bản của uv), không phải `nvidia/cuda`.** Wheel torch trên PyPI đã kèm CUDA runtime dưới dạng các gói `nvidia-*`. Máy host chỉ cần driver; Docker sẽ đưa driver vào container khi có `--gpus` hoặc `deploy.resources.reservations.devices`. Đã kiểm tra: container thấy RTX 4060 qua Docker Desktop trên WSL2.

**Thứ tự layer theo tần suất thay đổi:**
1. `uv sync --no-install-project` với `uv.lock` và `pyproject.toml` mount tạm. Layer này nặng nhất (torch và CUDA, vài GB) và chỉ build lại khi lock thay đổi.
2. `COPY src`, rồi cài project. Sửa code chỉ build lại layer này, mất vài giây.
3. Cache của uv được mount (`--mount=type=cache`), nên build lại sau khi đổi lock không phải tải lại wheel đã có.

**Không đưa vào image:**
- **Model** (bge-m3 và reranker, khoảng 6,5 GB): mount từ cache Hugging Face của host (`${HF_CACHE:-$HOME/.cache/huggingface}`). Lần chạy đầu trên máy mới, model được tải vào cache đó và dùng lại về sau. Nhét model vào image thì mỗi lần build lại phải đẩy thêm 6,5 GB.
- **Dữ liệu** (`./data`): mount từ host. Chunk sinh ra từ ingest, còn PDF tải từ Công báo bằng link có token, nên không thể tải lại một cách ổn định lúc build.
- **Secret**: `.env` nằm trong `.dockerignore` và chỉ được truyền lúc chạy qua `env_file`.

**Chạy bằng user thường** (`app`, uid 1000), không phải root. Uid trùng với user thường trên máy host, nên thư mục `data/` và cache mount vào vẫn ghi được mà không phải `chown`.

## Compose

- **Healthcheck API** gọi `/health` bằng `python -c` vì image slim không có curl. `/health` chỉ trả lời sau khi `lifespan` đã nạp model lên GPU và kết nối được Qdrant. `start_period: 300s` để lần chạy đầu còn đủ thời gian tải model.
- **UI chỉ khởi động khi API đã healthy** (`depends_on: condition: service_healthy`), nên người dùng không gặp lỗi khi API chưa sẵn sàng.
- **API khởi động trước khi Qdrant nhận kết nối** thì `lifespan` lỗi và container được restart (`restart: unless-stopped`). Cách này đơn giản hơn viết vòng chờ riêng.
- **Port:** Qdrant không có xác thực, nên chỉ mở trên `127.0.0.1`. API cũng vậy, vì chưa có rate limit hay xác thực. Chỉ UI mở ra ngoài.

## CI (GitHub Actions)

| Job | Làm gì |
|---|---|
| `test` | `uv sync --frozen` → `ruff check` → `ruff format --check` → `pytest` |
| `docker-ui` | Build image `ui` để bắt lỗi Dockerfile |

- Test **không cần GPU, Qdrant hay OpenAI key**. Các lời gọi model, DB và LLM đều được monkeypatch. Test parse PDF thật tự bỏ qua khi không có `data/raw/` (thư mục này bị git-ignore). Đã giả lập trên một bản clone sạch: 17 pass, 1 skip.
- Image `api` không được build trên CI. Torch kèm CUDA làm image quá lớn so với dung lượng đĩa của runner miễn phí; image này được build trên máy local.
- Điểm có thể cải thiện: `uv sync` trên CI vẫn tải torch kèm CUDA (khoảng 3 GB) dù test không dùng tới. Nếu thời gian CI thành vấn đề, có thể tách torch và FlagEmbedding sang một extra tuỳ chọn.

## Vì sao không dùng Kubernetes

Yêu cầu đặt ra từ đầu là chỉ dùng K8s nếu nó thực sự chứng minh được giá trị. Với hệ thống này, K8s không đáp ứng tiêu chí đó:

| K8s giải quyết | Hệ thống này |
|---|---|
| Scale ngang nhiều replica | Nút thắt là **một GPU** 8 GB; thêm replica API trên cùng GPU không tăng throughput, vì mọi lượt chạy model đã đi qua một lock chung |
| Tự khôi phục, rolling update giữa nhiều node | Chỉ có một máy; `restart: unless-stopped` và healthcheck của Compose đã đủ |
| Điều phối nhiều service | Có 3 service, và chỉ 1 service có trạng thái (Qdrant) |
| Service discovery, ingress | DNS nội bộ của Compose (`http://qdrant:6333`) đã đủ |

Thêm K8s lúc này nghĩa là thêm manifest, Helm, ingress và GPU operator, nhưng không có lợi ích đo được nào. Repo tham khảo dùng K8s cùng Helm chart cho từng service. Ở đây, quyết định không dùng là có chủ đích, dựa trên đặc điểm tải của hệ thống.

**Khi nào nên chuyển sang K8s:** khi cần nhiều GPU hoặc nhiều node, hoặc tách phần embedding và rerank thành một service riêng (ví dụ Text Embeddings Inference) để scale độc lập với API. Khi đó image và healthcheck hiện tại có thể dùng lại gần như nguyên vẹn trong Deployment, với readiness probe gọi `/health`.

## Chưa làm

- Rate limit và xác thực API: cần trước khi mở API ra ngoài.
- Đẩy image lên registry và deploy lên cloud (một VM có GPU, dùng Compose).
- Build image `api` trên CI, dùng runner lớn hơn hoặc runner tự host có GPU.
