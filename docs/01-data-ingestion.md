# 1. Data ingestion

Biến PDF văn bản pháp luật chính thức thành các chunk theo **khoản**, mỗi chunk có đủ metadata để trích dẫn chính xác "Điều X khoản Y của văn bản Z".

Code: [src/legal_rag/ingest.py](../src/legal_rag/ingest.py) · Danh sách nguồn: [data/sources.toml](../data/sources.toml) · Test: [tests/test_ingest.py](../tests/test_ingest.py)

```bash
uv run python -m legal_rag.ingest   # tải PDF -> data/raw/, xuất -> data/processed/chunks.jsonl
```

## Nguồn dữ liệu

| Văn bản | Vai trò | Hiệu lực |
|---|---|---|
| Luật TTATGTĐB 36/2024/QH15 (văn bản hợp nhất, gồm sửa đổi của Luật 118/2025) | Quy tắc giao thông, giấy phép lái xe | 01/01/2025 |
| NĐ 168/2024/NĐ-CP | Mức phạt, trừ điểm giấy phép lái xe | 01/01/2025 |
| NĐ 238/2026/NĐ-CP | Sửa đổi, bổ sung NĐ 168 | 15/08/2026 |

Phạm vi chỉ gồm giao thông đường bộ. Một văn bản được khai báo trong `sources.toml` bằng các trường sau: `id`, tên ngắn để trích dẫn, ngày hiệu lực, danh sách file PDF kèm URL. Văn bản sửa đổi có thêm trường `amends = "<id văn bản bị sửa>"`. Muốn thêm văn bản chỉ cần thêm một khối `[[doc]]`, không phải sửa code.

**Vì sao lấy từ Công báo Chính phủ:**
- vbpl.vn chặn tải tự động (HTTP 403).
- Bản NĐ 168 trên datafiles là PDF scan, không có lớp text.
- Một bản văn bản hợp nhất khác bị lỗi font ở trang cuối.

PDF Công báo có lớp text sạch và là nguồn chính thức.

## Pipeline

### 1. Đọc PDF theo span, lọc bằng cỡ font

PyMuPDF trả về từng *span*, mỗi span có text, font, cỡ chữ và cờ in đậm. Thay vì viết regex dọn rác, bộ lọc dựa vào **cỡ chữ**:

| Thành phần | Cỡ chữ | Xử lý |
|---|---|---|
| Nội dung chính | 14pt | giữ |
| Footnote của văn bản hợp nhất | 12pt | bỏ |
| Số thứ tự footnote | 9pt | bỏ |
| Dấu chữ ký số | 8pt | bỏ |

Ngưỡng là `BODY_MIN_SIZE = 13`. Phần còn lại dọn bằng regex nhỏ:
- header "CÔNG BÁO/Số …" và số trang;
- dòng "(Xem tiếp Công báo…)" / "(Tiếp theo Công báo…)" khi một văn bản bị chia sang nhiều số Công báo. Từ file thứ 2 trở đi, bỏ phần đầu cho tới dòng "Tiếp theo";
- phần cuối văn bản (chữ ký "TM.", "XÁC THỰC VĂN BẢN HỢP NHẤT"), nhận diện bằng regex `END`.

Text được chuẩn hoá Unicode NFC, vì PDF tiếng Việt có thể chứa dấu tổ hợp, làm cùng một chữ được mã hoá theo hai cách. Một dòng được coi là in đậm khi hơn nửa số ký tự của nó in đậm.

### 2. Dựng cấu trúc Chương → Mục → Điều → Khoản

Một state machine duyệt từng dòng:

- **Heading được nhận diện bằng chữ in đậm cộng với regex.** "Điều 5." ở đầu dòng nhưng không in đậm thì không phải heading. Nhờ vậy parser không nhận nhầm các dòng như "theo quy định tại Điều 5." bị xuống hàng đúng chỗ.
- **Số Điều và số Khoản phải tăng tuần tự** (`_is_next`): chỉ chấp nhận 5 → 6 hoặc 5 → 5a. Quy tắc này loại hai loại lỗi:
  - dòng xuống hàng bắt đầu bằng số ("2024. Người lái xe…");
  - Điều được trích nguyên văn bên trong văn bản sửa đổi ("Điều 42. …" nằm trong ngoặc kép).
- Tiêu đề Điều dài nhiều dòng được nối lại cho đến dòng không in đậm đầu tiên. Dòng in đậm bắt đầu bằng dấu ngoặc kép là nội dung trích dẫn, không phải tiêu đề.

### 3. Chunk theo khoản

- **Một khoản là một chunk.** Khoản là đơn vị nhỏ nhất mà người hỏi cần trích dẫn: mỗi khoản thường quy định một mức phạt. Chunk theo số token cố định sẽ cắt ngang giữa danh sách điểm a, b, c.
- **Phần dẫn nhập của Điều** ("Trong Luật này, các từ ngữ dưới đây được hiểu như sau:") được gộp vào khoản 1 để không thành một chunk vô nghĩa.
- **Nối dòng:** các dòng bị xuống hàng được nối bằng dấu cách. Riêng trước mỗi điểm (`a)`, `b)`, `đ)`) giữ dấu xuống dòng, để LLM và người đọc thấy rõ cấu trúc liệt kê.
- **Khoản đã bị bãi bỏ** ("(được bãi bỏ)") được loại, vì giữ lại thì retrieval có thể trả về một quy định không còn hiệu lực.

Ví dụ một chunk:

```json
{"id": "nd-168-2024/d7/k7", "doc_id": "nd-168-2024", "doc_short": "NĐ 168/2024/NĐ-CP",
 "chuong": "Chương II ...", "muc": "Mục 1 ...", "dieu": "7",
 "dieu_title": "Xử phạt, trừ điểm giấy phép lái của người điều khiển xe mô tô, xe gắn máy ...",
 "khoan": "7", "text": "7. Phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng ...\na) ...", "amends_dieu": []}
```

### 4. Văn bản sửa đổi (NĐ 238)

NĐ 238 không tự đứng được: nó gồm các câu dạng "Sửa đổi khoản 3 Điều 7 như sau: …". Cách xử lý:

- Chunk **theo Điều**, không theo khoản: bên trong có trích nguyên văn khoản mới, nên tách theo khoản sẽ lẫn lộn hai hệ đánh số.
- Mỗi chunk có trường `amends_dieu`, là danh sách các Điều của NĐ 168 mà nó sửa. Danh sách lấy từ tham chiếu "Điều N" trong tiêu đề Điều của NĐ 238; nếu tiêu đề không có thì lấy từ phần thân.
- Ở bước retrieval, khi một Điều của NĐ 168 được lấy ra, chunk sửa đổi tương ứng được chèn ngay sau nó (xem [02-retrieval.md](02-retrieval.md#gắn-văn-bản-sửa-đổi)). Header của mỗi đoạn context ghi ngày hiệu lực, để LLM biết quy định nào mới hơn (xem [03-generation.md](03-generation.md)).

Phương án đã cân nhắc là tự động hợp nhất NĐ 238 vào NĐ 168, tức sinh ra văn bản NĐ 168 "đã sửa". Cách này cần hiểu các câu lệnh sửa đổi ("thay cụm từ X bằng Y", "bổ sung điểm đ") và rất dễ sai. Liên kết bằng metadata đơn giản hơn và trích dẫn vẫn trung thực, vì người dùng thấy cả bản gốc lẫn bản sửa.

## Kết quả

| Văn bản | Số Điều | Số chunk |
|---|---|---|
| Luật 36/2024 | 89 | 444 |
| NĐ 168/2024 | 55 | 334 |
| NĐ 238/2026 | 21 | 21 |
| **Tổng** | | **799** |

Test kiểm tra trên PDF thật:
- số Điều đúng bằng số Điều thực tế của văn bản (89 / 55 / 21);
- không chunk nào chứa header Công báo hay footnote;
- Điều có hậu tố chữ (5a) và khoản bị bãi bỏ được xử lý đúng.

## Giới hạn

- 14 khoản dài hơn 600 từ, chủ yếu là các khoản liệt kê nhiều điểm trong NĐ 168. Chưa quyết định có tách tiếp theo điểm hay không; việc này sẽ quyết định bằng eval.
- Link Công báo (`g7.cdnchinhphu.vn`) có token và có thể hết hạn. Khi đó cần lấy lại link trên congbao.chinhphu.vn.
- Parser dựa vào bố cục cụ thể của PDF Công báo (cỡ font 14pt, heading in đậm). Một nguồn có định dạng khác cần kiểm tra lại các ngưỡng này.
