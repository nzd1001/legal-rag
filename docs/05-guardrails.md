# 5. Guardrails

Các lớp bảo vệ ở đầu vào và đầu ra. Mục tiêu:
- không để lộ dữ liệu cá nhân;
- không trả lời ngoài phạm vi;
- không để một con số sai lọt đến người dùng mà không có cảnh báo.

Code: [src/legal_rag/generation.py](../src/legal_rag/generation.py) (`mask_pii`, `route`, `check_answer`), [src/legal_rag/api.py](../src/legal_rag/api.py) · Test: [tests/test_generation.py](../tests/test_generation.py), [tests/test_api.py](../tests/test_api.py)

## Tổng quan

| Lớp | Cơ chế | Chi phí | Trạng thái |
|---|---|---|---|
| **Đầu vào**: schema | Pydantic ở API: câu hỏi 1–1000 ký tự; history tối đa 20 lượt, mỗi lượt tối đa 8000 ký tự; role chỉ là `user` hoặc `assistant` | 0 | ✅ |
| Dữ liệu cá nhân | Regex che CCCD và SĐT trước khi gửi LLM và ghi trace | khoảng 0 | ✅ |
| Phạm vi | Router từ chối câu ngoài phạm vi; quy tắc 6 trong prompt sinh câu trả lời là lưới an toàn thứ hai | 1 lời gọi LLM, dùng chung với router | ✅ |
| Nội dung độc hại | Bộ lọc an toàn của OpenAI | 0 | ⚠️ chỉ dựa vào nhà cung cấp |
| Prompt injection | — | — | ❌ chưa có |
| **Đầu ra**: trích dẫn | Câu trả lời không phải từ chối thì phải có `[n]` hợp lệ | khoảng 1ms | ✅ |
| Con số có căn cứ | Số tiền và số điểm trừ phải có trong đoạn được trích dẫn | khoảng 1ms | ✅ |
| Lỗi giữa chừng | Báo bằng event `error` với thông báo chung; chi tiết chỉ ghi ở log server | 0 | ✅ |
| Disclaimer | UI ghi "chỉ mang tính tham khảo, không thay thế tư vấn pháp lý" | 0 | ✅ |

## Đầu vào

### Che CCCD và SĐT

Người hỏi thường kể tình huống của mình: "tôi bị giữ CCCD 0012…", "gọi tôi 0912 345 678". Câu trả lời pháp lý **không bao giờ cần** các số này, vậy không có lý do gì để gửi chúng sang OpenAI hay lưu trong trace Langfuse.

```python
PII = [
    (re.compile(r"(?<![\d.])\d{12}(?!\d)"), "[CCCD]"),
    (re.compile(r"(?<![\d.])(?:\+?84|0)[\s.-]?[2-9](?:[\s.-]?\d){8,9}(?!\d)"), "[SĐT]"),
]
```

- **CCCD**: đúng 12 chữ số. Không che CMND 9 số, vì CMND đã hết hiệu lực từ cuối 2024, trong khi che dãy 9 chữ số sẽ nuốt nhầm số tiền viết liền như `150000000`.
- **SĐT**: bắt đầu bằng `0`, `+84` hoặc `84`, sau đó 9–10 chữ số (di động 10 số, cố định 11 số), cho phép dấu cách, chấm, gạch ở giữa.
- **Không nuốt nhầm số liệu pháp lý**, nhờ hai quy tắc:
  - Không che khi ngay trước dãy số là dấu chấm, nên `1.084.123.456` vẫn nguyên.
  - Chữ số đầu tiên sau tiền tố phải từ 2 đến 9, nên `84.000.000.000` (một số tiền) không bị coi là số điện thoại.

  Test kiểm tra rằng số tiền, năm, số hiệu văn bản và số Điều đều được giữ nguyên.

**Vị trí đặt bước che:** đầu `stream_answer()`, cho cả câu hỏi và từng lượt history, **trước** hàm được bọc `@observe` của Langfuse. Decorator này ghi lại tham số đầu vào, nên nếu che bên trong hàm được bọc thì trace vẫn chứa bản gốc. Có một test riêng xác nhận router chỉ nhận bản đã che.

**Giới hạn:** regex không bắt được số viết bằng chữ ("không chín một hai…") hoặc viết rời bất thường. Biển số xe và email chưa được che.

### Phạm vi

Router phân loại `out_of_scope` (thuế, đất đai, giao thông đường thủy, đường sắt…) và trả câu từ chối cố định kèm danh sách văn bản đang hỗ trợ, không chạy RAG (xem [04-agentic-workflow.md](04-agentic-workflow.md)). Nếu router bỏ lọt, quy tắc 6 của prompt sinh câu trả lời buộc LLM từ chối khi context không đủ căn cứ. Trên eval v2, cả 25/25 câu ngoài phạm vi đều bị từ chối.

## Đầu ra

### Kiểm tra trích dẫn và con số

Rủi ro lớn nhất của chatbot pháp luật là **một con số sai trông như đáng tin**. Eval cho faithful 0,971, nghĩa là khoảng 3% câu trả lời có ít nhất một ý không có căn cứ. `check_answer()` bắt một phần lỗi này mà không cần LLM:

1. Câu trả lời không bắt đầu bằng câu từ chối thì **phải có ít nhất một `[n]` hợp lệ**.
2. Mọi **số tiền** trong câu trả lời phải xuất hiện trong **các đoạn được trích dẫn**, không chỉ ở đâu đó trong context. Số tiền nhận được cả hai dạng:
   - `4.000.000`: ba số một nhóm, ngăn cách bằng dấu chấm;
   - `4 triệu`, `1,5 triệu`: quy đổi ra đồng.
3. Mọi **số điểm trừ** (`4 điểm`, `04 điểm`) cũng phải có trong đoạn được trích, so sánh theo giá trị số. Cụm "điểm a", "điểm đ" là điểm của khoản, không bị coi là số điểm trừ.

Nếu vi phạm, event `done` mang danh sách `warnings` và UI hiện "⚠️ Cần kiểm tra lại: …" cạnh câu trả lời, kèm các đoạn văn bản được trích để người dùng tự đối chiếu.

**Vì sao so với đoạn được trích dẫn, không so với toàn bộ context:** người dùng chỉ thấy các đoạn được trích. Một con số có trong context nhưng không nằm trong đoạn được trích thì người dùng không thể tự kiểm chứng.

### Đánh đổi với streaming

Bước kiểm tra chạy **sau khi** stream xong, nên câu trả lời đã hiện trên màn hình rồi mới có cảnh báo. Có hai phương án khác, đều bị loại:

- **Đợi sinh xong toàn bộ rồi mới gửi**: mất streaming, người dùng phải chờ 3–5s trước khi thấy chữ đầu tiên.
- **Dùng LLM-judge kiểm tra lúc chạy**: thêm khoảng 3s và tốn thêm chi phí cho mọi câu hỏi.

Kiểm tra tất định gần như không tốn gì, và bắt đúng loại lỗi nguy hiểm nhất: sai con số.

### Lỗi giữa chừng

Khi stream đã bắt đầu, HTTP status 200 đã được gửi, nên lỗi (ví dụ OpenAI chặn bằng bộ lọc an toàn) được báo bằng event `error` với một thông báo chung. Chi tiết exception chỉ ghi ở log server, không gửi cho client.

## Chưa làm

- **Prompt injection.** Rủi ro hiện thấp:
  - hệ thống không có tool hay hành động nào có tác dụng phụ;
  - corpus là văn bản chính thức, không có nội dung do người dùng tạo;
  - câu trả lời bị ràng buộc bởi trích dẫn và bước kiểm tra con số.

  Tuy vậy client có thể **giả lượt `assistant`** trong history. History do client giữ, server không lưu trạng thái hội thoại. Nếu cần chặt hơn, server phải lưu history theo session.
- Che biển số xe và email.
- Nhánh `chitchat` được tự do sinh câu trả lời, chỉ bị ràng buộc bằng prompt. Chưa có kiểm tra đầu ra cho nhánh này.
- Các guardrail mới chỉ có unit test, chưa đo trên golden set: chưa biết bao nhiêu câu bị cảnh báo, và bao nhiêu trong số đó là báo nhầm.
