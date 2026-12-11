"""Generation: retrieved hits -> legal context (small-to-big + amendments) -> answer with [n] citations."""

from __future__ import annotations

import os
import re
from collections import defaultdict
from collections.abc import Iterator
from contextlib import nullcontext
from functools import cache
from typing import Literal

from pydantic import BaseModel

from legal_rag.ingest import load_sources
from legal_rag.retrieval import chunks, embed_text, rerank_scores, search, with_amendments

# Tracing is on only when Langfuse is configured: its OpenAI drop-in records every LLM call (prompt, tokens, cost,
# latency) and @observe groups them with retrieval into one trace per question.
if os.environ.get("LANGFUSE_PUBLIC_KEY"):
    from langfuse import observe, propagate_attributes
    from langfuse.openai import OpenAI
else:
    from openai import OpenAI

    def observe(**_):
        return lambda f: f

    def propagate_attributes(**_):
        return nullcontext()


LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-5.6-luna")
TOP_K = 5
# Median article 322 words; 13 of 165 exceed this, the longest (NĐ 168 Điều 32, vehicle owners) 6.7k.
WHOLE_ARTICLE_MAX_WORDS = 1500
# Khoản holding additional sanctions (point deduction, licence suspension, confiscation) of an article.
SANCTION = re.compile(r"^\d+[a-z]?\.\s*(Ngoài việc bị|Tịch thu)")
# Graph hop (eval/run_context_eval.py, 140 golden questions): context recall .907 -> .914, multi_hop .900 -> .950,
# context +33% words. Top 2 neighbours recall as much as top 5. "All neighbours" reaches multi_hop .975 but doubles
# the context. Reranked at 1024 tokens: violation khoản list 10+ điểm, and at 512 the matching one is often cut off.
GRAPH_EXTRA = int(os.environ.get("GRAPH_EXTRA", 2))  # 0 turns the graph hop off (A/B eval)
GRAPH_RERANK_MAX_LENGTH = 1024
REFUSAL = "Xin lỗi, tôi không tìm thấy căn cứ trong các văn bản hiện có"

SYSTEM = f"""Bạn là trợ lý tra cứu pháp luật giao thông đường bộ Việt Nam, chỉ dựa trên các đoạn văn bản pháp luật \
được cung cấp trong <context>.

Quy tắc:
1. CHỈ dùng các đoạn trong <context>. Không dùng kiến thức bên ngoài, không tự suy ra con số hay thủ tục.
2. Mỗi ý phải kèm trích dẫn [n] (số thứ tự đoạn) ngay sau ý đó.
3. Nếu một đoạn sửa đổi, bổ sung đoạn khác mà câu trả lời dùng tới, áp dụng quy định ĐÃ SỬA ĐỔI và nêu ngày hiệu \
lực ghi ở đầu đoạn sửa đổi. Không nhắc ngày hiệu lực khi không có sửa đổi liên quan.
4. Câu hỏi về vi phạm: nêu mức phạt tiền. Chỉ nêu hình thức bổ sung (trừ điểm, tước giấy phép lái xe, tịch thu) khi \
khoản bổ sung dẫn chiếu ĐÚNG điểm, khoản của hành vi đó — kiểm tra kỹ dẫn chiếu trước khi nêu.
5. Giữ nguyên điều kiện áp dụng của quy định (vd. "loại xe bắt buộc phải có phanh", "trừ trường hợp..."), không \
khái quát rộng hơn văn bản.
6. Nếu context không đủ căn cứ, hoặc câu hỏi ngoài phạm vi giao thông đường bộ: mở đầu bằng đúng câu "{REFUSAL}." \
rồi giải thích ngắn, không trích dẫn.
7. Trả lời ngắn gọn, tiếng Việt dễ hiểu. Nếu đáp án phụ thuộc yếu tố người hỏi chưa nêu (loại xe, mức độ vi phạm), \
nêu từng trường hợp.
8. <hội thoại trước> (nếu có) CHỈ để hiểu người dùng đang nhắc tới điều gì (vd. "ý 2", "mức phạt vừa nêu"). Mọi quy \
định, con số và trích dẫn vẫn CHỈ lấy từ <context>; không lặp lại con số của câu trả lời trước nếu <context> không có."""

# Previous messages the answering LLM sees (the last exchange): enough to resolve "ý 2" / "câu trên"; the
# router already turned the question into a standalone one, so more history only adds tokens and stale claims.
GEN_HISTORY = 2
CITATION = re.compile(r"\s*\[\d+\]")  # [n] of an old answer points into an old context: drop it

SCOPE = (
    "Luật Trật tự, an toàn giao thông đường bộ 2024, Nghị định 168/2024/NĐ-CP (xử phạt, trừ điểm giấy phép lái xe) "
    "và Nghị định 238/2026/NĐ-CP (sửa đổi Nghị định 168)"
)
OUT_OF_SCOPE = f"{REFUSAL}. Tôi chỉ hỗ trợ tra cứu pháp luật giao thông đường bộ, dựa trên {SCOPE}."
INTRO = (
    f"Tôi là trợ lý tra cứu pháp luật giao thông đường bộ, trả lời dựa trên {SCOPE}. Bạn có thể hỏi về mức phạt, "
    "trừ điểm, giấy phép lái xe hay quy tắc tham gia giao thông."
)

ROUTE = f"""Bạn là bước định tuyến của trợ lý tra cứu pháp luật giao thông đường bộ Việt Nam ({SCOPE}). Đọc hội \
thoại và câu hỏi cuối của người dùng, điền các trường:

- route:
  - "legal": hỏi về giao thông đường bộ (quy tắc, mức phạt, trừ điểm, giấy phép lái xe, phương tiện, người tham gia \
giao thông...), kể cả câu hỏi nối tiếp. KHI PHÂN VÂN, CHỌN "legal".
  - "chitchat": chào hỏi, cảm ơn, hỏi trợ lý là ai hoặc dùng thế nào; không chứa câu hỏi pháp lý nào.
  - "out_of_scope": lĩnh vực khác (thuế, đất đai, giao thông đường sắt/đường thủy/hàng không...) hoặc yêu cầu \
không liên quan pháp luật giao thông đường bộ.
- standalone_question: câu hỏi cuối viết lại thành câu độc lập, đủ ngữ cảnh từ hội thoại (giữ loại xe, hành vi, \
tình huống đã nhắc); câu đã độc lập thì giữ nguyên.
- legal_query: chỉ khi "legal" (khác thì để trống): standalone_question viết thành truy vấn tra cứu văn bản, dùng \
thuật ngữ pháp lý tương ứng (vd. "vượt đèn đỏ" -> "không chấp hành hiệu lệnh của đèn tín hiệu giao thông"; \
"xe máy" -> "xe mô tô, xe gắn máy"; "bằng lái" -> "giấy phép lái xe"; "xi nhan" -> "tín hiệu báo hướng rẽ"), nêu rõ \
đối tượng, phương tiện, hành vi, trên một dòng.
- reply: chỉ khi "chitchat" (khác thì để trống): trả lời ngắn, thân thiện, giới thiệu phạm vi hỗ trợ nếu phù hợp. \
TUYỆT ĐỐI không nêu quy định, mức phạt hay con số pháp lý nào."""


class Route(BaseModel):
    route: Literal["legal", "chitchat", "out_of_scope"]
    standalone_question: str
    legal_query: str
    reply: str


# Output check: every amount / point count in the answer must appear in a passage it cites, so a hallucinated
# fine is flagged to the user instead of being trusted. Deterministic, ~1 ms, runs after streaming.
# 4.000.000; also matches 1.500 kg etc., which is fine: any large figure in an answer must be grounded.
AMOUNT = re.compile(r"\b\d{1,3}(?:\.\d{3})+\b")
MILLION = re.compile(r"\b(\d+(?:,\d+)?)\s*triệu")  # answers may say "4 triệu"
POINTS = re.compile(r"\b(\d+)\s*điểm(?!\s*[a-zđ]\b)")  # "04 điểm", not "điểm a" (a clause point)

# Input guard: personal identifiers never reach the LLM provider or the traces; answers never depend on them.
# Lookbehind on "." keeps grouped amounts like 1.084.123.456 intact. CMND (9 digits) expired end of 2024.
PII = [
    (re.compile(r"(?<![\d.])\d{12}(?!\d)"), "[CCCD]"),
    # 0xx / +84 / 84, then 9-10 digits (mobile 10, landline 11), optional space . - separators;
    # first digit after the prefix is 2-9, so 84.000.000.000 (an amount) is not a phone number
    (re.compile(r"(?<![\d.])(?:\+?84|0)[\s.-]?[2-9](?:[\s.-]?\d){8,9}(?!\d)"), "[SĐT]"),
]


def mask_pii(text: str) -> str:
    for pattern, placeholder in PII:
        text = pattern.sub(placeholder, text)
    return text


@cache
def llm() -> OpenAI:
    return OpenAI()


@cache
def articles() -> dict[tuple[str, str], list[dict]]:
    out = defaultdict(list)
    for c in chunks():
        out[(c["doc_id"], c["dieu"])].append(c)
    return out


# Reference graph: cross-references written in the law ("điểm a khoản 4 Điều này", "khoản 1 Điều 6 Nghị định này")
# become edges between khoản. References into other laws ("... Điều 5 Luật Xử lý vi phạm hành chính") are skipped.
REF = re.compile(
    # lists use , ; và hoặc: "điểm b khoản 3; khoản 5; điểm b, điểm c khoản 6 Điều này"
    r"((?:(?:các\s+)?(?:điểm|khoản)\s+\w+(?:\s*(?:,|;|và|hoặc)\s*(?:(?:các\s+)?(?:điểm|khoản)\s+)?\w+)*\s*)+)"
    r"(?:của\s+)?Điều\s+(này|\d+[a-z]?)(?!\w)(?!\s+(?:của\s+)?(?:Luật|Nghị định|Bộ luật)\s+(?!này))"
)
KHOAN_LIST = re.compile(r"khoản\s+(\d+[a-z]?(?:\s*(?:,|và|hoặc)\s*\d+[a-z]?)*)")  # "khoản 1, 2 và 3"


@cache
def cites() -> dict[str, set[str]]:
    """khoản id -> khoản ids its text references (same document only)."""
    ids = {c["id"] for c in chunks()}
    out = defaultdict(set)
    for c in chunks():
        for m in REF.finditer(c["text"]):
            dieu = c["dieu"] if m[2] == "này" else m[2]
            for group in KHOAN_LIST.findall(m[1]):
                for k in re.findall(r"\d+[a-z]?", group):
                    target = f"{c['doc_id']}/d{dieu}/k{k}"
                    if target in ids and target != c["id"]:
                        out[c["id"]].add(target)
    return out


@cache
def links() -> dict[str, set[str]]:
    """Undirected view of cites(): a sanction khoản cites the violation, and either one can be the retrieval hit."""
    out = defaultdict(set)
    for src, targets in cites().items():
        for t in targets:
            out[src].add(t)
            out[t].add(src)
    return out


@cache
def by_id() -> dict[str, dict]:
    return {c["id"]: c for c in chunks()}


def rerank_ids(question: str, ids: set[str], n: int, max_length: int = GRAPH_RERANK_MAX_LENGTH) -> list[str]:
    ids = sorted(ids)
    if not ids:
        return []
    scores = rerank_scores(question, [embed_text(by_id()[i]) for i in ids], max_length)
    return [i for _, i in sorted(zip(scores, ids, strict=True), reverse=True)[:n]]


def build_context(hits: list[dict], question: str = "") -> list[dict]:
    """Small-to-big: expand each hit to its whole article if short, else to the hit plus the article's
    sanction khoản. With a question, also one graph hop: the GRAPH_EXTRA neighbours (citation edges) of the
    hits that the reranker scores best. Document order inside an article; then attach amendments."""
    picked: dict[tuple[str, str], set[str]] = {}
    for h in hits:
        art = articles()[(h["doc_id"], h["dieu"])]
        ids = picked.setdefault((h["doc_id"], h["dieu"]), set())
        if sum(len(c["text"].split()) for c in art) <= WHOLE_ARTICLE_MAX_WORDS:
            ids.update(c["id"] for c in art)
        else:
            ids.update([h["id"], *(c["id"] for c in art if SANCTION.match(c["text"]))])
    if question:
        taken = set().union(*picked.values())
        for i in rerank_ids(
            question, {n for h in hits for n in links().get(h["id"], ())} - taken, GRAPH_EXTRA
        ):
            picked.setdefault((by_id()[i]["doc_id"], by_id()[i]["dieu"]), set()).add(i)
    return with_amendments([c for key, ids in picked.items() for c in articles()[key] if c["id"] in ids])


@cache
def effective_dates() -> dict[str, str]:
    """doc id -> "dd/mm/yyyy" effective date, so date claims in answers are grounded in the context."""
    return {d["id"]: "/".join(reversed(d["effective"].split("-"))) for d in load_sources()}


def format_context(ctx: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] {c['doc_short']} (hiệu lực từ {effective_dates()[c['doc_id']]}) - Điều {c['dieu']}"
        + (f" khoản {c['khoan']}" if c["khoan"] else "")
        + f". {c['dieu_title']}\n{c['text']}"
        for i, c in enumerate(ctx, 1)
    )


def cited(answer: str, ctx: list[dict]) -> list[str]:
    nums = dict.fromkeys(int(n) for n in re.findall(r"\[(\d+)\]", answer))
    return [ctx[n - 1]["id"] for n in nums if 1 <= n <= len(ctx)]


@observe(name="route")
def route(question: str, history: list[dict] | None = None) -> Route:
    """One structured LLM call that decides whether RAG is needed at all, and for legal questions returns the
    standalone question (follow-ups resolved from history) plus its legal-terminology rewrite for retrieval."""
    turns = "".join(f"{m['role']}: {m['content']}\n" for m in (history or [])[-6:])
    resp = llm().chat.completions.parse(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": ROUTE},
            {"role": "user", "content": f"<hội thoại>\n{turns}</hội thoại>\n\nCâu hỏi cuối: {question}"},
        ],
        response_format=Route,
    )
    return resp.choices[0].message.parsed


@observe(as_type="retriever")
def retrieve(question: str, legal_query: str = "") -> list[dict]:
    """Candidates of the question and of its legal rewrite are unioned, then reranked against the question."""
    hits = search(question, TOP_K, mode="dense", rerank=True, expansions=[legal_query] if legal_query else [])
    return build_context(hits, question)


def _figures(text: str) -> tuple[set[int], set[int]]:
    amounts = {int(m.replace(".", "")) for m in AMOUNT.findall(text)}
    amounts |= {round(float(m.replace(",", ".")) * 1_000_000) for m in MILLION.findall(text)}
    return amounts, {int(p) for p in POINTS.findall(text)}


def check_answer(text: str, ctx: list[dict], citations: list[str]) -> list[str]:
    """Warnings for the user when the answer is not verifiable against the passages it cites."""
    if not citations:
        return [] if text.lstrip().startswith(REFUSAL) else ["Câu trả lời không có trích dẫn văn bản."]
    amounts, points = _figures(text)
    src_amounts, src_points = _figures("\n".join(c["text"] for c in ctx if c["id"] in citations))
    warnings = []
    if missing := sorted(amounts - src_amounts):
        figs = ", ".join(f"{a:,}".replace(",", ".") for a in missing)
        warnings.append(f"Con số không có trong văn bản được trích dẫn: {figs}.")
    if missing := sorted(points - src_points):
        warnings.append(f"Số điểm trừ không có trong văn bản được trích dẫn: {', '.join(map(str, missing))}.")
    return warnings


def _messages(question: str, ctx: list[dict], history: list[dict] | None = None) -> list[dict]:
    prev = "".join(f"{m['role']}: {CITATION.sub('', m['content'])}\n" for m in (history or [])[-GEN_HISTORY:])
    user = f"<hội thoại trước>\n{prev}</hội thoại trước>\n\n" if prev else ""
    user += f"<context>\n{format_context(ctx)}\n</context>\n\nCâu hỏi: {question}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def generate_stream(question: str, ctx: list[dict], history: list[dict] | None = None) -> Iterator[str]:
    messages = _messages(question, ctx, history)
    stream = llm().chat.completions.create(model=LLM_MODEL, messages=messages, stream=True)
    for event in stream:
        if event.choices and event.choices[0].delta.content:
            yield event.choices[0].delta.content


def stream_answer(
    question: str, history: list[dict] | None = None, session_id: str | None = None
) -> Iterator[tuple[str, object]]:
    # Masked here, outside @observe, because the decorator records the traced function's arguments.
    history = [{**m, "content": mask_pii(m["content"])} for m in history or []]
    return _stream_answer(mask_pii(question), history, session_id)


@observe(name="chat", capture_output=False)
def _stream_answer(
    question: str, history: list[dict], session_id: str | None
) -> Iterator[tuple[str, object]]:
    """Events for a streaming client: ("sources", ctx) first so citations can render while tokens arrive,
    then ("token", delta)..., then ("done", {route, question, citations, warnings}).

    Only legal questions pay for retrieval + generation; greetings and out-of-scope questions are answered
    straight from the router (~1 LLM call instead of ~3 plus GPU work)."""
    # session_id groups the traces of one conversation in Langfuse. Entered inside the generator body: observe()
    # runs every iteration in one preserved context, so spans created after a yield still inherit it.
    with propagate_attributes(session_id=session_id):
        r = route(question, history)
        done = {
            "route": r.route,
            "question": r.standalone_question or question,
            "citations": [],
            "warnings": [],
        }
        if r.route != "legal":
            yield "sources", []
            yield "token", (r.reply.strip() or INTRO) if r.route == "chitchat" else OUT_OF_SCOPE
            yield "done", done
            return
        ctx = retrieve(done["question"], r.legal_query)
        yield "sources", ctx
        parts = []
        for delta in generate_stream(done["question"], ctx, history):
            parts.append(delta)
            yield "token", delta
        text = "".join(parts)
        done["citations"] = cited(text, ctx)
        done["warnings"] = check_answer(text, ctx, done["citations"])
        yield "done", done


def answer(question: str, history: list[dict] | None = None) -> dict:
    """Non-streaming form of stream_answer: {route, question, answer, citations, warnings, contexts}."""
    out = {"answer": "", "contexts": []}
    for event, data in stream_answer(question, history):
        if event == "token":
            out["answer"] += data
        elif event == "sources":
            out["contexts"] = data
        else:
            out |= data
    return out
