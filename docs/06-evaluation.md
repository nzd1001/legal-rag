# 6. Evaluation

Mọi quyết định thiết kế trong dự án (chunk theo khoản, dense hay hybrid, cấu hình reranker, small-to-big, quy tắc trong prompt) đều dựa trên số liệu đo được. Phần này mô tả bộ dữ liệu đánh giá, các chỉ số, cách chạy và kết quả.

Code: [eval/](../eval/) · Test chỉ số: [tests/test_eval_metrics.py](../tests/test_eval_metrics.py)

## Golden set

Script: [eval/generate_golden.py](../eval/generate_golden.py), review bằng [eval/review.py](../eval/review.py).

```bash
uv run --env-file .env python eval/generate_golden.py   # -> eval/golden_draft.jsonl
uv run python eval/review.py                            # accept / edit / drop -> eval/golden.jsonl (chạy tiếp được nếu dừng giữa chừng)
```

**Cách tạo:** LLM sinh câu hỏi, đáp án và trích dẫn từ các chunk được chọn ngẫu nhiên (seed 42), dùng structured output. Mỗi nhóm có cách chọn chunk riêng:

| Nhóm | Số câu | Kiểm tra gì | Cách chọn chunk |
|---|---|---|---|
| `fact` | 46 | Quy tắc trong Luật TTATGTĐB | Khoản bất kỳ của Luật có từ 20 từ trở lên |
| `fine` | 58 | Mức phạt của một hành vi | Khoản của NĐ 168 có "Phạt tiền" |
| `multi_hop` | 20 | Cần ≥ 2 khoản: mức phạt + trừ điểm / tước bằng | Một khoản trừ điểm cộng tối đa 4 khoản mức phạt của cùng Điều |
| `amended` | 16 | Trả lời theo bản gốc NĐ 168 là sai, phải theo NĐ 238 | Điều NĐ 238 sửa đúng một Điều NĐ 168, cộng Điều gốc đó |
| `out_of_scope` | 25 | Phải từ chối | LLM sinh: một nửa thuộc lĩnh vực khác hẳn, một nửa gần chủ đề (đường thủy, đường sắt, luật nước ngoài, giá xăng…) |

Các nguyên tắc chống "eval dễ giả tạo":

- **Câu hỏi viết bằng ngôn ngữ đời thường**, không nhắc số Điều hay tên văn bản, không chép cụm từ pháp lý ("vượt đèn đỏ" chứ không phải "không chấp hành hiệu lệnh của đèn tín hiệu giao thông"). Nếu câu hỏi lặp lại đúng từ trong văn bản thì BM25 cũng tìm ra, và eval không còn phản ánh câu hỏi thật của người dùng.
- **Trích dẫn được kiểm tra**: LLM chỉ được trích ID nằm trong các đoạn đã đưa cho nó. Câu vi phạm, hoặc câu bị LLM tự đánh dấu `usable=false` (ví dụ đoạn chỉ là thủ tục nội bộ cơ quan nhà nước), bị loại.
- **Có bước người duyệt**: CLI cho phép accept, sửa hoặc drop từng câu. Hiện golden set **vẫn là bản nháp**, mới được xem lướt chứ chưa duyệt hết từng câu.

## Eval retrieval

Script: [eval/run_eval.py](../eval/run_eval.py). Chạy 140 câu trong phạm vi (bỏ nhóm `out_of_scope`).

```bash
uv run python eval/run_eval.py --retriever dense+rerank@20x512
uv run --env-file .env python eval/run_eval.py --retriever all   # cả bảng ablation -> eval/reports/ablation.md
```

| Chỉ số | Định nghĩa | Vì sao |
|---|---|---|
| khoản R@k (k = 1, 3, 5, 10) | Tỉ lệ khoản đúng nằm trong top k | Đo việc lấy đúng chunk |
| khoản MRR@10 | Trung bình của 1 / thứ hạng của khoản đúng đầu tiên | Đo khoản đúng có đứng đầu không |
| điều R@k, MRR | Như trên nhưng chỉ cần đúng Điều | Small-to-big mở rộng lên cả Điều, nên lấy đúng Điều là đủ cho generation |
| ms/query | Latency trung bình, sau một lần chạy làm nóng | Mọi cấu hình đều phải được cân với latency |

Câu có nhiều khoản đúng thì recall là tỉ lệ khoản đúng lấy được. Có một baseline **BM25 tách theo âm tiết** để có mốc so sánh.

Bảng ablation đầy đủ và các kết luận ở [02-retrieval.md](02-retrieval.md#ablation). Tóm tắt:

| | khoản R@5 | MRR | ms |
|---|---|---|---|
| BM25 | 0.604 | 0.512 | 3 |
| dense | 0.748 | 0.665 | 44 |
| **dense + rerank@20×512** | **0.834** | **0.768** | 470 |

## Eval generation

Script: [eval/run_gen_eval.py](../eval/run_gen_eval.py). Mỗi câu chạy qua **đúng pipeline production** (`answer()`: route → retrieve → generate → kiểm tra đầu ra), 8 request song song.

```bash
uv run --env-file .env python eval/run_gen_eval.py            # --limit 5: 5 câu mỗi nhóm để chạy thử
```

| Chỉ số | Cách đo | Cần LLM? |
|---|---|---|
| correct | Judge so với đáp án mẫu, đặc biệt các con số | có |
| faithful | Judge: mọi khẳng định đều có căn cứ trong context | có |
| context recall | Tỉ lệ khoản đúng nằm trong context đưa cho LLM | không |
| cite recall | Tỉ lệ Điều đúng được câu trả lời trích dẫn | không |
| refused / false refusal | Câu trả lời chứa câu từ chối; tính riêng trên câu trong phạm vi | không |
| routed_away | Câu trong phạm vi bị router đưa sang `chitchat` hoặc `out_of_scope` | không |
| warned | Câu bị bước kiểm tra đầu ra gắn cảnh báo | không |

- Câu `out_of_scope` được tính đúng khi bị từ chối.
- Judge dùng structured output `{correct, faithful, reason}`. Trường `reason` dùng để phân tích lỗi thủ công.
- Một lời gọi API lỗi (ví dụ bộ lọc an toàn của OpenAI chặn nhầm) được ghi lại dưới dạng `error`, không làm hỏng cả lượt chạy.
- Kết quả từng câu nằm ở `eval/reports/gen_items.jsonl`, bảng tổng hợp ở `eval/reports/generation.json`.

### Kết quả và phân tích lỗi

| Lần chạy | correct | faithful | context recall | cite recall | false refusal |
|---|---|---|---|---|---|
| v1 | 0.891 | 0.771 | 0.907 | 0.886 | 0.071 |
| v2 | **0.902** | **0.971** | **0.924** | **0.896** | **0.058** |

v2 theo nhóm (164 câu; một câu `multi_hop` bị loại vì bộ lọc an toàn của OpenAI chặn nhầm):

| Nhóm | n | correct | faithful |
|---|---|---|---|
| fact | 46 | 0.870 | 0.957 |
| fine | 58 | 0.931 | 0.983 |
| multi_hop | 19 | 0.842 | 1.000 |
| amended | 16 | 0.812 | 0.938 |
| out_of_scope | 25 | 1.000 (25/25 bị từ chối) | — |

Đọc từng câu có faithful = false ở v1 cho thấy ba nguyên nhân. Mỗi nguyên nhân có một bản sửa riêng:

1. **Bịa ngày hiệu lực**: LLM tự nêu ngày áp dụng của NĐ 238 khi context không có. Sửa bằng cách thêm ngày hiệu lực vào header của mỗi đoạn context.
2. **Gán nhầm chế tài bổ sung**: trừ điểm của điểm c bị gán cho hành vi ở điểm d. Sửa bằng quy tắc 4 trong prompt: chỉ nêu chế tài khi khoản chế tài dẫn chiếu đúng điểm, khoản của hành vi.
3. **Lệch từ vựng** giữa câu hỏi đời thường và văn bản. Sửa bằng query rewriting, nay đã gộp vào router.

Faithful tăng 0,771 → 0,971 chủ yếu nhờ (1) và (2), cả hai chỉ là thay đổi prompt và context.

v1 và v2 được đo với pipeline **trước khi có router**: condense và rewrite là hai lời gọi riêng, không có rẽ nhánh. Pipeline hiện tại (router, che dữ liệu cá nhân, kiểm tra đầu ra) chưa được chạy eval.

## Đọc số liệu thế nào cho đúng

- **Judge và generator cùng là `gpt-5.6-luna`**, nên có thể thiên vị câu trả lời của chính mình. Có thể đổi bằng biến `JUDGE_MODEL`; nên dùng một model khác họ để kiểm tra chéo.
- **Golden set do LLM sinh và chưa duyệt hết.** Đáp án mẫu có thể sai; kết quả "sai" cần đọc kèm `judge_reason`.
- **Mẫu nhỏ**: chênh lệch 0,02 trên 140 câu tương ứng chừng 3 câu. Nhóm `amended` (16 câu) và `multi_hop` (19 câu) dao động mạnh giữa các lần chạy.
- Một lần chạy eval generation đầy đủ tốn khoảng 445 lời gọi LLM: 140 câu trong phạm vi × (route + generate + judge), cộng 25 lời gọi route cho câu ngoài phạm vi. Nên dùng `--limit` khi đang thử nghiệm.

## Unit test

```bash
uv run pytest   # 18 test, không cần GPU, Qdrant hay OpenAI
```

| File | Kiểm tra |
|---|---|
| `test_ingest.py` | Cấu trúc, tách khoản, Điều có hậu tố chữ, khoản bị bãi bỏ, văn bản sửa đổi; số Điều trên PDF thật là 89 / 55 / 21 và không còn rác |
| `test_retrieval.py` | Thứ tự và loại trùng khi chèn văn bản sửa đổi |
| `test_generation.py` | Small-to-big và bước graph, parse trích dẫn giữa các khoản, ánh xạ trích dẫn, kiểm tra con số, che dữ liệu cá nhân, router bỏ qua RAG, luồng nhánh `legal`, lịch sử đưa cho LLM sinh câu trả lời (chỉ lượt cuối, bỏ `[n]` cũ) |
| `test_api.py` | Thứ tự event SSE, truyền `session_id`, báo lỗi trong stream không lộ chi tiết, validate đầu vào |
| `test_eval_metrics.py` | Cách tính recall và MRR ở hai mức, baseline BM25 |

## Việc tiếp theo

- Duyệt hết golden set, bổ sung câu hỏi viết tay cho các lỗi đã biết ("xe máy vượt đèn đỏ", "ô tô không thắt dây an toàn") và khoảng 15 câu chào hỏi.
- Chạy lại eval generation với pipeline hiện tại để có số liệu cho router (`routed_away`) và bước kiểm tra đầu ra (`warned`, tỉ lệ báo nhầm).
- Dùng judge khác họ với generator.
