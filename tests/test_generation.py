from legal_rag import generation


def c(dieu, k, text, doc="nd"):
    return {"id": f"{doc}/d{dieu}/k{k}", "doc_id": doc, "dieu": dieu, "khoan": k, "text": text}


def test_build_context_small_to_big(monkeypatch):
    short = [c("1", "1", "1. ngắn"), c("1", "2", "2. cũng ngắn")]
    long_ = [
        c("2", "1", "1. Phạt tiền " + "x " * 900),
        c("2", "2", "2. Phạt tiền " + "y " * 900),
        c("2", "3", "3. Ngoài việc bị phạt tiền, còn bị trừ 04 điểm giấy phép lái xe"),
    ]
    monkeypatch.setattr(generation, "articles", lambda: {("nd", "1"): short, ("nd", "2"): long_})
    monkeypatch.setattr(generation, "with_amendments", lambda ctx: ctx)
    ctx = generation.build_context([long_[1], short[1]])
    # long article: hit + sanction khoản only (document order); short article: whole article
    assert [x["id"] for x in ctx] == ["nd/d2/k2", "nd/d2/k3", "nd/d1/k1", "nd/d1/k2"]

    # graph hop: the best-reranked neighbour of a hit joins its article in document order
    monkeypatch.setattr(generation, "links", lambda: {"nd/d2/k2": {"nd/d2/k1"}})
    monkeypatch.setattr(generation, "by_id", lambda: {x["id"]: x for x in long_})
    monkeypatch.setattr(generation, "rerank_ids", lambda q, ids, n: sorted(ids)[:n])
    ctx = generation.build_context([long_[1], short[1]], "câu hỏi")
    assert [x["id"] for x in ctx] == ["nd/d2/k1", "nd/d2/k2", "nd/d2/k3", "nd/d1/k1", "nd/d1/k2"]


def test_reference_graph_parses_citations(monkeypatch):
    chunks = [
        c("7", "4", "4. Phạt tiền đối với người điều khiển xe dùng điện thoại."),
        c("7", "5", "5. Phạt tiền đối với hành vi khác."),
        c(
            "7",
            "13",
            "13. Ngoài việc bị áp dụng hình thức xử phạt... a) Thực hiện hành vi quy định tại điểm b "
            "khoản 4; khoản 5 Điều này bị trừ 02 điểm; theo khoản 2 Điều 9 Luật Xử lý vi phạm hành chính.",
        ),
        c("8", "1", "1. Trừ trường hợp quy định tại điểm a, điểm b khoản 4 Điều 7 Nghị định này."),
    ]
    monkeypatch.setattr(generation, "chunks", lambda: chunks)
    generation.cites.cache_clear()
    try:
        # ";" lists, cross-article references, other laws skipped
        assert generation.cites() == {"nd/d7/k13": {"nd/d7/k4", "nd/d7/k5"}, "nd/d8/k1": {"nd/d7/k4"}}
    finally:
        generation.cites.cache_clear()


def test_cited_maps_numbers_to_context_ids():
    ctx = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    assert generation.cited("Phạt 1 triệu [2]. Trừ điểm [3][2]. Sai số [9].", ctx) == ["b", "c"]


def test_check_answer_flags_figures_not_in_cited_passages():
    ctx = [
        c("7", "7", "7. Phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng ... điểm c khoản 7 ..."),
        c("7", "13", "13. Ngoài việc bị phạt tiền, ... bị trừ điểm giấy phép lái xe 04 điểm"),
        c("8", "1", "1. Phạt tiền từ 800.000 đồng đến 1.000.000 đồng"),
    ]
    ok = "Phạt 4 triệu đến 6.000.000 đồng [1], trừ 4 điểm (điểm c khoản 7) [2]."
    assert generation.check_answer(ok, ctx, ["nd/d7/k7", "nd/d7/k13"]) == []
    # 800.000 exists in the context but not in a cited passage; 6 điểm is invented
    bad = "Phạt 800.000 đồng [1], trừ 6 điểm [2]."
    warnings = generation.check_answer(bad, ctx, ["nd/d7/k7", "nd/d7/k13"])
    assert len(warnings) == 2 and "800.000" in warnings[0] and "6" in warnings[1]
    assert generation.check_answer("Phạt 4 triệu.", ctx, []) == ["Câu trả lời không có trích dẫn văn bản."]
    assert generation.check_answer(f"{generation.REFUSAL}. Không có quy định.", ctx, []) == []


def test_mask_pii():
    m = generation.mask_pii
    assert m("CCCD 001203004567, gọi 0912 345 678") == "CCCD [CCCD], gọi [SĐT]"
    assert m("sđt +84 912.345.678 hoặc 84912345678, bàn 024-3826-1234") == "sđt [SĐT] hoặc [SĐT], bàn [SĐT]"
    # legal figures stay: amounts, years, articles, grouped and ungrouped
    keep = (
        "Phạt 4.000.000 đồng, 150000000 đồng, 84.000.000.000 đồng theo NĐ 168/2024, Điều 7 khoản 13 năm 2026"
    )
    assert m(keep) == keep


def test_stream_answer_masks_before_llm(monkeypatch):
    seen = {}

    def fake_route(q, h=None):
        seen["q"], seen["h"] = q, h
        return route("out_of_scope")

    monkeypatch.setattr(generation, "route", fake_route)
    generation.answer("CCCD 001203004567?", [{"role": "user", "content": "số tôi 0987654321"}])
    assert seen == {"q": "CCCD [CCCD]?", "h": [{"role": "user", "content": "số tôi [SĐT]"}]}


def route(kind, reply=""):
    return generation.Route(route=kind, standalone_question="q độc lập", legal_query="lq", reply=reply)


def test_stream_answer_skips_rag_unless_legal(monkeypatch):
    def no_rag(*_):
        raise AssertionError("retrieval must not run")

    monkeypatch.setattr(generation, "retrieve", no_rag)
    monkeypatch.setattr(generation, "route", lambda q, h=None: route("out_of_scope"))
    assert generation.answer("thuế TNCN?")["answer"] == generation.OUT_OF_SCOPE
    monkeypatch.setattr(generation, "route", lambda q, h=None: route("chitchat", "Chào bạn!"))
    assert generation.answer("xin chào")["answer"] == "Chào bạn!"
    monkeypatch.setattr(generation, "route", lambda q, h=None: route("chitchat"))
    assert generation.answer("xin chào")["answer"] == generation.INTRO  # empty reply -> fixed intro


def test_stream_answer_legal_path(monkeypatch):
    ctx = [c("7", "7", "7. Phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng")]
    monkeypatch.setattr(generation, "route", lambda q, h=None: route("legal"))
    monkeypatch.setattr(generation, "retrieve", lambda q, lq: ctx if (q, lq) == ("q độc lập", "lq") else [])
    monkeypatch.setattr(
        generation, "generate_stream", lambda q, ctx, h: iter(["Phạt 5.000.000 đồng ", "[1]."])
    )
    out = generation.answer("còn xe máy?", [{"role": "user", "content": "vượt đèn đỏ"}])
    assert out["route"] == "legal" and out["question"] == "q độc lập" and out["citations"] == ["nd/d7/k7"]
    assert out["warnings"] and "5.000.000" in out["warnings"][0]


def test_answering_llm_sees_only_last_exchange_without_old_citations(monkeypatch):
    monkeypatch.setattr(generation, "effective_dates", lambda: {"nd": "01/01/2025"})
    ctx = [{**c("7", "7", "7. Phạt tiền"), "doc_short": "NĐ", "dieu_title": "t"}]
    history = [
        {"role": "user", "content": "câu cũ nhất"},
        {"role": "user", "content": "xe máy vượt đèn đỏ?"},
        {"role": "assistant", "content": "1. Phạt 4 triệu [1].\n2. Trừ 4 điểm [2][3]."},
    ]
    user = generation._messages("giải thích ý 2", ctx, history)[1]["content"]
    assert "câu cũ nhất" not in user
    assert "assistant: 1. Phạt 4 triệu.\n2. Trừ 4 điểm.\n" in user  # old [n] point into an old context
    assert user.index("<hội thoại trước>") < user.index("<context>")
    assert "<hội thoại trước>" not in generation._messages("q", ctx)[1]["content"]
