# 2. Retrieval

Từ câu hỏi, tìm ra top 5 khoản liên quan nhất trong 799 chunk. Mọi lựa chọn trong pipeline đều được quyết định bằng một bảng ablation trên golden set, không chọn theo cảm tính.

Code: [src/legal_rag/retrieval.py](../src/legal_rag/retrieval.py) · Eval: [eval/run_eval.py](../eval/run_eval.py) · Test: [tests/test_retrieval.py](../tests/test_retrieval.py)

```bash
docker compose up -d                   # Qdrant
uv run python -m legal_rag.retrieval   # embed 799 chunk và index vào Qdrant
```

## Pipeline cuối cùng

```
câu hỏi ─┬─ bge-m3 dense ─┐
         │                ├─ hợp ứng viên (top 20 mỗi query) ─ bge-reranker-v2-m3 (chấm theo câu hỏi gốc) ─ top 5
truy vấn ┘                │
pháp lý  ─ bge-m3 dense ──┘
```

Truy vấn pháp lý là câu hỏi đã được router viết lại sang thuật ngữ pháp lý (xem [04-agentic-workflow.md](04-agentic-workflow.md)).

| Thành phần | Lựa chọn | Lý do |
|---|---|---|
| Embedding | `BAAI/bge-m3` (1024 chiều, fp16) | Đa ngôn ngữ, tiếng Việt tốt, ngữ cảnh 8k token, sinh cả dense lẫn sparse trong một lần chạy |
| Vector DB | Qdrant (Docker), named vectors `dense` (cosine) + `sparse` | Lưu được dense và sparse trong cùng một collection để so sánh hybrid; payload chứa toàn bộ chunk |
| Search | dense, lấy 20 ứng viên | Hybrid kém hơn dense (xem ablation) |
| Reranker | `BAAI/bge-reranker-v2-m3`, cross-encoder, fp16 | Bước có lợi lớn nhất: khoản R@5 tăng khoảng 9 điểm |
| Rerank | 20 ứng viên × tối đa 512 token mỗi cặp | Chất lượng như 30 × 1024 nhưng nhanh hơn khoảng 2,5 lần |

### Text dùng để embed

```python
f"{doc_short} - Điều {dieu}. {dieu_title}\n{text}"
```

Tiêu đề Điều được ghép vào trước nội dung khoản. Lý do: nhiều khoản chỉ ghi "Phạt tiền từ … đối với người điều khiển xe thực hiện một trong các hành vi sau", và **loại xe chỉ xuất hiện trong tiêu đề Điều** ("…xe mô tô, xe gắn máy"). Không ghép thì không phân biệt được mức phạt của ô tô với của xe máy.

Khi index, chunk được encode với `max_length=4096` vì khoản dài nhất khoảng 2,7k token. Khi tìm kiếm, câu hỏi được encode với `max_length=512`. ID của mỗi điểm trong Qdrant là `uuid5(chunk id)`, nên index lại không sinh bản trùng.

### Gắn văn bản sửa đổi

`with_amendments()` dùng bảng ánh xạ `(văn bản bị sửa, Điều) → các chunk sửa đổi` dựng từ trường `amends_dieu`. Mỗi chunk sửa đổi được chèn **ngay sau** lần đầu Điều bị sửa xuất hiện trong kết quả, và bỏ bản trùng. Hàm này được dùng khi dựng context cho LLM (xem [03-generation.md](03-generation.md)), không dùng để xếp hạng.

### Lock GPU

Mọi lượt chạy model (encode và rerank) đi qua một `threading.Lock` chung:
- tokenizer HF ném lỗi "Already borrowed" khi nhiều thread cùng dùng;
- một GPU 8 GB không lợi gì khi chạy hai lượt forward song song.

Mỗi lượt giữ lock khoảng 0,5s. Nếu lưu lượng tăng, bước tiếp theo là gom request thành batch.

## Ablation

140 câu hỏi trong phạm vi của golden set, GPU RTX 4060 Laptop 8 GB. Recall@k được tính ở hai mức (chi tiết ở [06-evaluation.md](06-evaluation.md)):
- **khoản**: lấy đúng chunk;
- **Điều**: lấy đúng Điều. Mức này đủ dùng vì small-to-big sẽ đưa thêm các khoản khác của Điều vào context.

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

**Kết luận:**

1. **Reranker quan trọng nhất.** Embedding chỉ so khớp ý nghĩa tổng quát, còn cross-encoder đọc cả câu hỏi lẫn đoạn văn nên phân biệt được "xe ô tô" với "xe mô tô", "người điều khiển" với "người được chở".
2. **Hybrid không giúp được gì trên corpus này.** Sparse của bge-m3 yếu hơn dense nhiều (0.649 so với 0.748). Khi gộp bằng RRF với trọng số ngang nhau, nhiễu từ sparse kéo kết quả xuống thấp hơn dense đơn thuần. Đây là điểm khác so với lời khuyên phổ biến "luôn dùng hybrid", và có số liệu để giải thích.
3. **Latency reranker giảm từ 2,2s xuống 0,47s**:
   - Profile cho thấy `FlagReranker` thêm khoảng 0,6s overhead. Gọi model trực tiếp qua `transformers` cho điểm số y hệt.
   - Giảm từ 30 × 1024 xuống 20 × 512 không làm giảm chất lượng một cách có ý nghĩa.
4. **Gắn văn bản sửa đổi** làm R@5 nhóm `amended` tăng 0,67 → 0,79. Các nhóm khác giảm nhẹ vì chunk chèn thêm đẩy kết quả khác xuống, nhưng bước này phục vụ dựng context nên chỉ số đúng để đánh giá nó là *context recall* ở eval generation.
5. **Query rewriting** chỉ tăng điều R@5 thêm 0,018, khoản R@5 không đổi, mà tốn thêm 2,5s khi là một lời gọi LLM riêng. Sau này rewriting được gộp vào router (vốn đã phải gọi LLM), nên không còn tốn thêm lời gọi nào.
6. Chênh lệch khoảng 0,02 tương ứng chừng 3 câu trên 140, chưa đủ để kết luận cấu hình nào hơn cấu hình nào.

## Giới hạn và việc tiếp theo

- **Bẫy từ vựng "xe máy"**:
  - "xe máy vượt đèn đỏ" khớp mạnh với tiêu đề Điều 8 NĐ 168 ("xe **máy** chuyên dùng").
  - Điều 7 (xe mô tô, xe gắn máy, là Điều đúng) bị đẩy khỏi top 5, và hệ thống từ chối trả lời.
  - Reranker chấm theo câu hỏi gốc nên không sửa được.
  - Hướng xử lý: rerank theo truy vấn pháp lý, hoặc lọc theo loại phương tiện trong metadata.
- "Ô tô không thắt dây an toàn": không lấy được Điều 6 NĐ 168 (mức phạt cho người lái).
- Nhóm `multi_hop` vẫn thấp (R@5 khoảng 0,55). Câu hỏi loại này cần cả khoản mức phạt lẫn khoản trừ điểm, mà top 5 thường chỉ có khoản mức phạt. Small-to-big ở bước generation bù lại một phần bằng cách thêm khoản chế tài của Điều.
