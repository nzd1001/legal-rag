# 3. Generation

Từ các khoản đã retrieve, dựng context đầy đủ về mặt pháp lý rồi sinh câu trả lời ngắn gọn. Mỗi ý trong câu trả lời có trích dẫn `[n]` trỏ về đúng đoạn văn bản.

Code: [src/legal_rag/generation.py](../src/legal_rag/generation.py) · Test: [tests/test_generation.py](../tests/test_generation.py)

LLM mặc định là `gpt-5.6-luna`, gọi qua OpenAI API; đổi bằng biến `LLM_MODEL`.

## Dựng context: small-to-big

Retrieval trả về top 5 **khoản**, nhưng một khoản đứng riêng thường thiếu ý quan trọng:
- Mức phạt nằm ở khoản 7, nhưng **trừ điểm, tước giấy phép lái xe** nằm ở khoản 13 của cùng Điều ("Ngoài việc bị phạt tiền, người điều khiển xe thực hiện hành vi quy định tại điểm c khoản 7 … còn bị trừ điểm…").
- Điều kiện áp dụng và ngoại lệ có thể nằm ở khoản khác.

`build_context()` mở rộng mỗi khoản lấy được lên mức Điều:

| Điều chứa khoản | Đưa vào context |
|---|---|
| ≤ 1500 từ (152/165 Điều; trung vị 322 từ) | **Toàn bộ Điều** |
| > 1500 từ (13 Điều; dài nhất là NĐ 168 Điều 32, chủ phương tiện, 6.671 từ) | Khoản lấy được, cộng các **khoản chế tài** của Điều: khoản bắt đầu bằng "Ngoài việc bị…" hoặc "Tịch thu…" |

Sau đó:
- Các khoản trong cùng Điều được giữ **theo thứ tự trong văn bản**, không theo thứ tự điểm số.
- `with_amendments()` chèn đoạn sửa đổi của NĐ 238 ngay sau Điều bị sửa.

Trên eval v2, cách này cho context recall 0,924 với chỉ 5 lượt retrieve. Nhóm `multi_hop` có R@5 ở retrieval chỉ khoảng 0,55, nhưng context recall lên 0,895 nhờ small-to-big.

## Một bước đi trên đồ thị trích dẫn (reference graph)

Small-to-big chỉ đi một chiều: tìm được khoản **vi phạm** thì kéo theo khoản **chế tài** của Điều. Chiều ngược lại thì không được: retrieval tìm được khoản chế tài ("…hành vi quy định tại điểm b khoản 6 Điều này bị trừ 02 điểm") nhưng không tìm được khoản 6 chứa mức phạt. Ở Điều dài, khoản 6 sẽ không có trong context. Cả 4 câu `multi_hop` fail ở eval v2 đều thuộc trường hợp này.

Văn bản luật tự ghi rõ nó trích dẫn khoản nào, nên đồ thị được dựng bằng regex, không cần LLM:
- **Node**: các khoản (chunk) có sẵn.
- **Cạnh**: trích dẫn trong text: `điểm a khoản 4 Điều này`, `khoản 1 Điều 6 Nghị định này`, danh sách phân cách bằng `,` `;` `và` `hoặc`. Trích dẫn sang luật khác ("Điều 9 Luật Xử lý vi phạm hành chính") bị bỏ qua.
- Kết quả: 696 cạnh, 325 cạnh nối sang Điều khác. Dựng một lần khi khởi động (`cites()`, `links()`), lưu trong RAM, không cần graph database.

Khi dựng context: lấy hàng xóm (cả hai chiều) của 5 hit, bỏ những khoản đã có trong context, cho reranker chấm theo câu hỏi, rồi thêm **2 khoản tốt nhất** (`GRAPH_EXTRA`). Hàng xóm vẫn được xếp vào đúng Điều của nó, theo thứ tự trong văn bản.

So sánh trên cùng hits (140 câu, dense + rerank trên câu hỏi gốc, không gọi LLM; `eval/run_context_eval.py`):

| Cách dựng context | context recall | multi_hop | số đoạn | số từ |
|---|---|---|---|---|
| Chỉ hits | 0,847 | 0,550 | 6,4 | 1.441 |
| Small-to-big | 0,907 | 0,900 | 16,7 | 2.627 |
| **+ graph, top 2 (đang dùng)** | **0,914** | **0,950** | 18,8 | 3.500 |
| + graph, top 2, rerank cắt 512 token | 0,911 | 0,925 | 18,9 | 3.389 |
| + graph, top 5 | 0,914 | 0,950 | 21,0 | 4.281 |
| + graph, lấy hết hàng xóm | 0,918 | 0,975 | 24,0 | 5.196 |
| Graph thay regex chế tài, top 5 | 0,902 | 0,900 | 17,5 | 3.429 |
| Rerank mọi khoản trong Điều dài, top 5 (không graph) | 0,895 | 0,850 | 16,8 | 2.795 |

Đọc bảng:
- **Top 2 bằng top 5 về recall** nhưng ngắn hơn, nên chọn top 2. Lấy hết hàng xóm thêm được một câu nhưng context dài gấp đôi, vì một khoản chế tài có thể trích dẫn 9–11 khoản.
- **Reranker phải đọc tới 1024 token.** Khoản vi phạm thường liệt kê hơn 10 điểm; cắt ở 512 token thì điểm khớp với câu hỏi hay bị cắt mất (multi_hop 0,925 so với 0,950).
- **Regex chế tài vẫn cần giữ.** Bỏ nó và chỉ dùng graph thì recall thấp hơn.
- **Graph tốt hơn rerank mù trong Điều**: cạnh trích dẫn thu hẹp ứng viên về đúng những khoản có liên quan pháp lý.
- Chi phí: thêm khoảng 33% số từ trong context, và **trung vị 124 ms** (tối đa 739 ms) cho lượt rerank hàng xóm.

Còn lại 2 câu fail: `multi_hop-015` có khoản đúng trong số hàng xóm nhưng reranker xếp nó ngoài top 5; `multi_hop-012` không có hit nào nối tới khoản cần tìm, nên graph không có điểm xuất phát.

Lưu ý: context recall chỉ đo context có chứa khoản đúng hay không, không đo câu trả lời có đúng hay không. Context dài hơn có thể làm LLM dễ lấy nhầm con số. Cần chạy lại eval generation để xác nhận.

## Định dạng context

```
[3] NĐ 168/2024/NĐ-CP (hiệu lực từ 01/01/2025) - Điều 7 khoản 7. Xử phạt, trừ điểm giấy phép lái của người điều khiển xe mô tô...
7. Phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng ...
```

Header ghi số thứ tự `[n]`, tên văn bản, **ngày hiệu lực**, Điều, khoản và tiêu đề Điều. Ngày hiệu lực được thêm sau khi phân tích lỗi: ở v1, LLM tự bịa ngày hiệu lực của NĐ 238 vì context không có thông tin này (xem [06-evaluation.md](06-evaluation.md)).

Nếu có lịch sử hội thoại, lượt hỏi–đáp gần nhất được đặt trước context trong khối `<hội thoại trước>`; các `[n]` cũ bị xoá (xem [04-agentic-workflow.md](04-agentic-workflow.md#hội-thoại-nhiều-lượt-memory)).

## Prompt

System prompt có 8 quy tắc. Mỗi quy tắc nhắm vào một lỗi cụ thể:

| # | Quy tắc | Nhắm vào |
|---|---|---|
| 1 | Chỉ dùng `<context>`, không tự suy ra con số hay thủ tục | Bịa đặt |
| 2 | Mỗi ý kèm `[n]` ngay sau ý đó | Không kiểm chứng được |
| 3 | Có đoạn sửa đổi thì áp dụng bản đã sửa và nêu ngày hiệu lực ghi ở header; không có sửa đổi liên quan thì không nhắc ngày | Trả lời theo quy định cũ; nhắc ngày thừa |
| 4 | Nêu mức phạt tiền. Chỉ nêu trừ điểm, tước bằng, tịch thu khi khoản chế tài **dẫn chiếu đúng** điểm, khoản của hành vi | Gán nhầm chế tài, lỗi phổ biến nhất ở v1 |
| 5 | Giữ nguyên điều kiện áp dụng ("loại xe bắt buộc phải có…", "trừ trường hợp…") | Khái quát rộng hơn văn bản |
| 6 | Context không đủ căn cứ thì mở đầu bằng câu từ chối cố định `REFUSAL` | Trả lời khi không có căn cứ |
| 7 | Ngắn gọn; đáp án phụ thuộc yếu tố chưa biết (loại xe…) thì liệt kê từng trường hợp | Đoán thay người hỏi |
| 8 | `<hội thoại trước>` chỉ để hiểu người dùng nhắc tới gì; con số và trích dẫn chỉ lấy từ `<context>` | Lặp lại con số (có thể sai) của câu trả lời trước |

Câu từ chối là một chuỗi cố định ("Xin lỗi, tôi không tìm thấy căn cứ trong các văn bản hiện có"). Nhờ vậy eval và bước kiểm tra đầu ra nhận diện được việc từ chối bằng so khớp chuỗi, không cần LLM.

## Trích dẫn

- LLM viết `[n]`. Hàm `cited()` đổi các số này thành ID chunk theo thứ tự xuất hiện, bỏ số trùng và bỏ số nằm ngoài khoảng `1..len(context)`.
- API gửi event `sources` (toàn bộ context, đánh số đúng như `[n]`) **trước** token đầu tiên. Nhờ vậy UI hiển thị được căn cứ pháp lý đúng với số trích dẫn ngay khi câu trả lời đang stream.
- Trích dẫn còn là nền cho bước kiểm tra đầu ra: số tiền và số điểm trong câu trả lời phải nằm trong **đúng đoạn được trích** (xem [05-guardrails.md](05-guardrails.md)).

## Streaming

`generate_stream()` dùng `stream=True` của OpenAI và trả từng phần text. `stream_answer()` gom mọi thứ thành chuỗi event `sources → token… → done`. Chi tiết về luồng xử lý ở [04-agentic-workflow.md](04-agentic-workflow.md), về API ở [07-serving-observability.md](07-serving-observability.md).

## Kết quả

Đo trên 164 câu của golden set (chi tiết ở [06-evaluation.md](06-evaluation.md)):

| | v1 | v2 |
|---|---|---|
| correct | 0.891 | 0.902 |
| faithful | 0.771 | **0.971** |
| context recall | 0.907 | 0.924 |
| cite recall | 0.886 | 0.896 |
| false refusal | 0.071 | 0.058 |

Faithful tăng chủ yếu nhờ hai thay đổi: thêm ngày hiệu lực vào header context, và quy tắc 4 về dẫn chiếu chế tài. Cả hai đều không làm chậm pipeline.
