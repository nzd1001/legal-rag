"""Generate a DRAFT golden set with an LLM. Every item must be human-reviewed afterwards (eval/review.py).

uv run --env-file .env python eval/generate_golden.py
"""

import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI
from pydantic import BaseModel

from legal_rag.ingest import CHUNKS_PATH

MODEL = "gpt-5.6-luna"
OUT = Path(__file__).parent / "golden_draft.jsonl"
N = {"fact": 50, "fine": 60, "multi_hop": 30, "out_of_scope": 25}  # ~1.3x target: review drops weak items
OOS_ANSWER = "Câu hỏi nằm ngoài phạm vi dữ liệu (Luật TTATGTĐB 2024, NĐ 168/2024 và NĐ 238/2026)."

STYLE = """Câu hỏi: viết như người dân bình thường hỏi trên diễn đàn — ngôn ngữ đời thường, có tình huống cụ thể,
KHÔNG nhắc số Điều/Khoản/tên văn bản, KHÔNG chép nguyên văn cụm từ pháp lý (vd. nói "vượt đèn đỏ" thay vì
"không chấp hành hiệu lệnh của đèn tín hiệu giao thông").
Câu trả lời: ngắn gọn, chính xác theo văn bản (đúng con số, mức phạt, điều kiện), chỉ dùng thông tin trong các đoạn
được cung cấp.
citations: id (trong ngoặc vuông) của MỌI đoạn cần để trả lời đầy đủ, và chỉ những đoạn đó."""

TASKS = {
    "fact": """Tạo 1 câu hỏi mà người dân thực sự có thể thắc mắc, trả lời được hoàn toàn bằng đoạn luật dưới đây.
Nếu đoạn chỉ là thủ tục nội bộ, trách nhiệm cơ quan nhà nước, hoặc "Chính phủ quy định chi tiết", đặt usable=false.""",
    "fine": """Đoạn dưới quy định một mức phạt cho nhiều hành vi (điểm a, b, c...). Chọn 1 hành vi, hỏi hành vi đó
(nêu rõ loại xe/đối tượng) bị phạt bao nhiêu tiền. Ưu tiên hành vi người dân hay gặp.""",
    "multi_hop": """Các đoạn dưới là các khoản của cùng một Điều. Tạo câu hỏi cần kết hợp ÍT NHẤT 2 khoản mới trả lời
đầy đủ — thường là: hành vi X bị phạt bao nhiêu VÀ có bị trừ điểm giấy phép lái xe / tước bằng / hình thức phạt bổ sung
không. Nếu không thể tạo câu hỏi như vậy, đặt usable=false.""",
    "amended": """Đoạn GỐC thuộc NĐ 168/2024. Đoạn SỬA ĐỔI thuộc NĐ 238/2026 (hiệu lực 15/08/2026), sửa đổi/bổ sung đoạn
gốc. Tạo câu hỏi mà câu trả lời đúng PHẢI dựa trên nội dung đã sửa đổi/bổ sung (trả lời theo bản gốc sẽ sai hoặc
thiếu). Trả lời theo quy định mới. citations: id đoạn sửa đổi + id khoản gốc bị sửa (nếu có khoản gốc tương ứng).
Nếu phần sửa đổi chỉ là thẩm quyền/thủ tục nội bộ ít liên quan người dân, đặt usable=false.""",
}


class QA(BaseModel):
    usable: bool
    question: str
    answer: str
    citations: list[str]


class Questions(BaseModel):
    questions: list[str]


def fmt(c: dict) -> str:
    return f"[{c['id']}] {c['doc_short']} - Điều {c['dieu']}. {c['dieu_title']}\n{c['text']}"


def build_tasks(chunks: list[dict], rng: random.Random) -> list[tuple[str, list[dict]]]:
    by_dieu = defaultdict(list)
    for c in chunks:
        by_dieu[(c["doc_id"], c["dieu"])].append(c)
    luat = [c for c in chunks if c["doc_id"] == "luat-36-2024" and len(c["text"].split()) >= 20]
    fines = [c for c in chunks if c["doc_id"] == "nd-168-2024" and "Phạt tiền" in c["text"]]
    tasks = [("fact", [c]) for c in rng.sample(luat, N["fact"])]
    tasks += [("fine", [c]) for c in rng.sample(fines, N["fine"])]
    # multi-hop: articles with both a fine and a point-deduction khoản; keep context small (deduction + 4 fines)
    multi = []
    for (doc, _), cs in by_dieu.items():
        deduct = [c for c in cs if "trừ điểm giấy phép lái xe" in c["text"] and "Phạt tiền" not in c["text"]]
        fine_cs = [c for c in cs if "Phạt tiền" in c["text"]]
        if doc == "nd-168-2024" and deduct and fine_cs:
            multi.append(deduct + rng.sample(fine_cs, min(4, len(fine_cs))))
    tasks += [("multi_hop", cs) for cs in rng.sample(multi, min(N["multi_hop"], len(multi)))]
    # amended: each NĐ 238 article with a single target article (skip bulk phrase edits / final provisions)
    for c in chunks:
        if c["doc_id"] == "nd-238-2026" and len(c["amends_dieu"]) == 1:
            tasks.append(("amended", by_dieu[("nd-168-2024", c["amends_dieu"][0])] + [c]))
    return tasks


def generate(category: str, passages: list[dict]) -> dict | None:
    if category == "amended":
        *orig, amend = passages
        body = "ĐOẠN GỐC:\n" + "\n\n".join(map(fmt, orig)) + "\n\nĐOẠN SỬA ĐỔI:\n" + fmt(amend)
    else:
        body = "\n\n".join(map(fmt, passages))
    resp = OpenAI().chat.completions.parse(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "Bạn tạo bộ dữ liệu đánh giá cho chatbot pháp luật giao thông VN.\n" + STYLE,
            },
            {"role": "user", "content": TASKS[category] + "\n\n" + body},
        ],
        response_format=QA,
    )
    qa = resp.choices[0].message.parsed
    allowed = {p["id"] for p in passages}
    if not qa or not qa.usable or not qa.citations or not set(qa.citations) <= allowed:
        return None
    return {"category": category, "question": qa.question, "answer": qa.answer, "citations": qa.citations}


def generate_out_of_scope() -> list[dict]:
    resp = OpenAI().chat.completions.parse(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": f"""Tạo {N["out_of_scope"]} câu hỏi tiếng Việt đời thường mà chatbot luật giao thông
ĐƯỜNG BỘ (chỉ có Luật Trật tự, an toàn giao thông đường bộ 2024 và nghị định xử phạt giao thông đường bộ) KHÔNG trả lời
được. Một nửa thuộc lĩnh vực luật khác hẳn (hôn nhân, đất đai, lao động, thuế...). Một nửa gần chủ đề nhưng vẫn ngoài
phạm vi: giao thông đường thủy, đường sắt, hàng không, luật giao thông nước ngoài, giá xăng, kỹ thuật sửa xe, phí bảo
hiểm. Không trùng ý nhau.""",
            }
        ],
        response_format=Questions,
    )
    return [
        {"category": "out_of_scope", "question": q, "answer": OOS_ANSWER, "citations": []}
        for q in resp.choices[0].message.parsed.questions
    ]


def main() -> None:
    chunks = [json.loads(line) for line in CHUNKS_PATH.open(encoding="utf-8")]
    tasks = build_tasks(chunks, random.Random(42))
    print(f"{len(tasks)} generation calls")
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda t: generate(*t), tasks))
    items = [r for r in results if r] + generate_out_of_scope()
    counts = defaultdict(int)
    with OUT.open("w", encoding="utf-8") as fh:
        for it in items:
            counts[it["category"]] += 1
            it = {
                "id": f"{it['category']}-{counts[it['category']]:03d}",
                **it,
                "status": "draft",
                "source": "llm",
            }
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(
        dict(counts), f"({len(tasks) - sum(1 for r in results if r)} skipped as unusable/invalid)", "->", OUT
    )


if __name__ == "__main__":
    main()
