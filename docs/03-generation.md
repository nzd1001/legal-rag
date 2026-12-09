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
| ≤ 1500 từ (trung vị khoảng 470 từ) | **Toàn bộ Điều** |
| > 1500 từ (Điều dài nhất, mức phạt ô tô, khoảng 6,7k từ) | Khoản lấy được, cộng các **khoản chế tài** của Điều: khoản bắt đầu bằng "Ngoài việc bị…" hoặc "Tịch thu…" |

Sau đó:
- Các khoản trong cùng Điều được giữ **theo thứ tự trong văn bản**, không theo thứ tự điểm số.
- `with_amendments()` chèn đoạn sửa đổi của NĐ 238 ngay sau Điều bị sửa.

Trên eval v2, cách này cho context recall 0,924 với chỉ 5 lượt retrieve. Nhóm `multi_hop` có R@5 ở retrieval chỉ khoảng 0,55, nhưng context recall lên 0,895 nhờ small-to-big.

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
