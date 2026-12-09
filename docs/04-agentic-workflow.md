# 4. Luồng xử lý (agentic workflow)

Quyết định với mỗi câu hỏi có cần tra cứu luật hay không, và nếu có thì tra bằng truy vấn nào.

Code: `route()`, `stream_answer()` trong [src/legal_rag/generation.py](../src/legal_rag/generation.py) · Test: [tests/test_generation.py](../tests/test_generation.py)

## Sơ đồ

```
câu hỏi + history
  │
  ├─ che CCCD / SĐT                                         (guardrail đầu vào, 05-guardrails.md)
  │
  └─ route()  ── 1 lời gọi LLM, structured output ──┐
                                                     │
       ┌─────────────────┬──────────────────────────┴──────────────────────────────┐
       ▼                 ▼                                                         ▼
   chitchat         out_of_scope                                                 legal
   trả lời ngắn     câu từ chối cố định                     standalone_question + legal_query
   từ router        + nêu phạm vi                                                  │
   (không nêu                                         retrieve: dense(question ∪ legal_query) → rerank
   nội dung                                                                        │
   pháp lý)                                           build_context: small-to-big + văn bản sửa đổi
                                                                                   │
                                                      generate_stream → token…
                                                                                   │
                                                      check_answer → cảnh báo trong `done`
```

## Router

Một lời gọi `chat.completions.parse` trả về một đối tượng Pydantic:

```python
class Route(BaseModel):
    route: Literal["legal", "chitchat", "out_of_scope"]
    standalone_question: str   # câu hỏi nối tiếp viết thành câu độc lập, dựa vào history
    legal_query: str           # chỉ với legal: viết lại bằng thuật ngữ pháp lý để retrieve
    reply: str                 # chỉ với chitchat: câu trả lời ngắn
```

Một lời gọi này làm ba việc mà trước đây cần hai lời gọi LLM riêng (condense và rewrite) và không có bước rẽ nhánh nào:

1. **Phân loại** câu hỏi để quyết định có chạy RAG hay không.
2. **Viết thành câu độc lập** từ history (6 lượt gần nhất): "còn xe máy thì sao?" thành "Người điều khiển xe máy … bị phạt bao nhiêu?".
3. **Viết lại sang thuật ngữ pháp lý**: "vượt đèn đỏ" thành "không chấp hành hiệu lệnh của đèn tín hiệu giao thông", "xe máy" thành "xe mô tô, xe gắn máy". Truy vấn này được dùng làm truy vấn mở rộng ở bước retrieval (xem [02-retrieval.md](02-retrieval.md)).

**Nguyên tắc khi phân vân thì chọn `legal`.** Hai kiểu sai có chi phí không cân xứng:
- Chạy RAG thừa cho một câu chào hỏi chỉ tốn vài giây; LLM sinh câu trả lời vẫn có quy tắc từ chối làm lưới an toàn.
- Định tuyến nhầm một câu hỏi luật sang `chitchat` hay `out_of_scope` thì câu đó bị từ chối oan, hoặc được trả lời mà không có căn cứ.

Nhánh `chitchat` bị cấm nêu quy định hay con số pháp lý trong prompt. Nếu router để trống `reply`, hệ thống dùng một câu giới thiệu cố định (`INTRO`).

### Latency đo thực tế (API, GPU RTX 4060 Laptop)

| Câu hỏi | Nhánh | Trước khi có router | Sau |
|---|---|---|---|
| "xin chào, bạn giúp được gì?" | chitchat | khoảng 7s\*, nhiều khả năng bị từ chối | 3,5s, tự giới thiệu phạm vi |
| "Thuế thu nhập cá nhân tính thế nào?" | out_of_scope | khoảng 7s\* | 1,6s |
| "Ô tô không thắt dây an toàn bị phạt bao nhiêu?" | legal | khoảng 10s | 6,2s |
| "còn xe máy không đội mũ bảo hiểm thì sao?" (có history) | legal | khoảng 10s | 6,9s |

\* Ước tính từ latency trung bình của eval v2 (retrieval 3,3s + generation 3,5s), không đo trực tiếp trên câu này.

Câu hỏi luật cũng nhanh hơn, vì condense và rewrite đã gộp thành một lời gọi.

## Hội thoại nhiều lượt (memory)

Memory **ngắn hạn**, do client giữ. Server không lưu trạng thái:

| Thành phần | Dùng bao nhiêu lịch sử | Để làm gì |
|---|---|---|
| UI | Giữ toàn bộ trong `st.session_state`; mỗi request chỉ gửi **6 tin nhắn gần nhất** kèm một `session_id` (uuid, mỗi phiên trình duyệt một mã) | |
| Router | 6 tin nhắn | Viết câu hỏi nối tiếp thành câu độc lập: "còn xe máy thì sao?" → "Người điều khiển xe máy … bị phạt bao nhiêu?" |
| LLM sinh câu trả lời | **2 tin nhắn** (lượt hỏi–đáp gần nhất), trong khối `<hội thoại trước>` | Hiểu "ý 2", "câu trên", "mức phạt vừa nêu" |
| Langfuse | `session_id` | Gom các trace của một cuộc chat để xem lại cả hội thoại |

Quy tắc 8 của prompt sinh câu trả lời: `<hội thoại trước>` **chỉ dùng để hiểu người dùng đang nhắc tới điều gì**; quy định, con số và trích dẫn vẫn chỉ lấy từ `<context>` mới. Nếu không có ràng buộc này, LLM có thể lặp lại con số của câu trả lời trước, kể cả khi con số đó sai. Ngoài ra, các `[n]` trong câu trả lời cũ bị xoá trước khi đưa vào prompt, vì chúng trỏ tới context của lượt trước chứ không phải context hiện tại.

Ví dụ chạy thật:

1. Lượt 1 hỏi về xe máy không đội mũ bảo hiểm và chở 3 người. Câu trả lời liệt kê 3 ý, ý thứ 2 là mức phạt khi chở từ 3 người.
2. Lượt 2 hỏi: "giải thích rõ hơn ý thứ 2, có ngoại lệ nào không?". Hệ thống nhận ra "ý thứ 2" là việc chở từ 3 người, retrieve lại, rồi trả lời kèm các trường hợp được chở tối đa 2 người (chở người bệnh đi cấp cứu, trẻ em dưới 12 tuổi…). Câu trả lời cũng nói rõ không có ngoại lệ nào cho việc chở từ 3 người trở lên.

**Vì sao không dùng memory dài hạn** (nhớ qua nhiều phiên, lưu vào DB): người hỏi luật hầu như không cần hệ thống nhớ các phiên trước, và lưu lịch sử chat là thêm một nơi chứa dữ liệu cá nhân phải bảo vệ.

**So với repo tham khảo:** repo đó không có memory. Request chỉ gồm `query` và `limit`, mọi lời gọi LLM chỉ có một tin nhắn. Vì vậy câu hỏi nối tiếp như "còn xe máy thì sao?" bị xử lý như một câu riêng lẻ.

## Vì sao là workflow có rẽ nhánh, không phải agent tự do

"Agentic" ở đây theo nghĩa **LLM quyết định luồng đi** (có tra cứu hay không, tra bằng truy vấn nào), nhưng trong một đồ thị cố định. Không có vòng lặp nào để LLM tự gọi tool bao nhiêu lần tuỳ ý. Lý do:

- **Domain hẹp, corpus nhỏ** (799 chunk, 3 văn bản). Một lượt retrieve có rerank đã đạt context recall 0,92. Không có nhiều nguồn hay nhiều tool để agent phải chọn.
- **Hành vi phải dự đoán được.** Đây là thông tin pháp lý: cùng một câu hỏi nên đi cùng một đường và có thể truy vết được.
- **Đo được bằng eval.** Mỗi nhánh có chỉ số riêng:
  - `routed_away`: câu trong phạm vi bị định tuyến sai;
  - `false_refusal`;
  - tỉ lệ câu ngoài phạm vi bị từ chối.

  Với một vòng lặp agent tự do, số bước thay đổi theo từng lần chạy nên rất khó quy lỗi về đúng bước.
- **Latency và chi phí có trần.** Mỗi câu tối đa 2 lời gọi LLM (route + generate) và 1 lượt retrieve.

### So với repo tham khảo

Repo tham khảo có hai thành phần "agentic":

1. **Router `USE_RAG`**: câu không liên quan luật giao thông thì LLM **tự trả lời bằng kiến thức của nó**. Với một chatbot pháp luật, đây là lỗ hổng: người dùng nhận câu trả lời không có căn cứ, trông như cũng đáng tin. Ở đây câu ngoài phạm vi được **từ chối** bằng một câu cố định, chỉ nhánh chào hỏi mới được trả lời tự do, và nhánh đó bị cấm nêu nội dung pháp lý.
2. **Vòng tự sửa query**: nếu LLM thấy context không đủ thì đề xuất query mới và retry. Ý tưởng hay, nhưng bản gốc parse "Refined Query:" bằng regex trên text tự do (dễ vỡ) và chưa đo hiệu quả. Ở đây router dùng structured output (Pydantic), nên không có bước parse nào có thể hỏng.

## Việc tiếp theo

- **Retrieval tự sửa (corrective retrieval)**: khi câu trả lời là từ chối, retry một lần với truy vấn được viết lại. Đây là ý tưởng hay nhất của repo tham khảo, nhắm vào false refusal 5,8% và bẫy "xe máy". Chỉ giữ lại nếu eval cho thấy cải thiện.
- Đánh giá router trên golden set. `run_gen_eval.py` đã báo `routed_away`; cần thêm khoảng 15 câu chào hỏi / hỏi về hệ thống để thử nhánh `chitchat`.
- Câu hỏi nối tiếp kiểu "giải thích rõ ý 2" hiện vẫn retrieve lại từ đầu. Có thể dùng lại context của lượt trước, nếu eval cho thấy retrieve lại làm mất căn cứ.
