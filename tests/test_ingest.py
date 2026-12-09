import pytest

from legal_rag.ingest import RAW, build_chunks, load_sources, parse

DOC = {"id": "luat", "short": "Luật X"}
AMENDING = {"id": "nd-sua", "short": "NĐ sửa", "amends": "nd-goc"}


def test_structure_and_khoan_split():
    lines = [
        ("LUẬT X", True),  # preamble before first article is ignored
        ("Căn cứ Hiến pháp;", False),
        ("Chương I", True),
        ("NHỮNG QUY ĐỊNH CHUNG", True),
        ("Điều 1. Phạm vi điều chỉnh của", True),
        ("Luật này", True),  # wrapped bold title
        ("Trong Luật này, các từ ngữ như sau:", False),
        ("1. Đường bộ gồm đường, cầu đường bộ, theo Nghị quyết năm", False),
        ("2024. Hết khoản 1.", False),  # wrapped line starting with a number, not the next khoản
        ("2. Xe là phương tiện;", False),
        ("a) xe ô tô;", False),
        ("b) xe mô tô.", False),
        ("Mục 1", True),
        ("QUY TẮC", True),
        ("Điều 2. Quy tắc chung", True),
        ("Người tham gia giao thông phải đi bên phải", False),
        ("5. không phải khoản vì không tuần tự", False),
        ("TM. CHÍNH PHỦ", False),
        ("Điều 3. Bị bỏ qua vì sau chữ ký", True),
    ]
    chunks = parse(lines, DOC)
    assert [c.id for c in chunks] == ["luat/d1/k1", "luat/d1/k2", "luat/d2"]
    k1, k2, d2 = chunks
    assert k1.dieu_title == "Phạm vi điều chỉnh của Luật này"
    assert k1.chuong == "Chương I NHỮNG QUY ĐỊNH CHUNG" and k1.muc == ""
    assert k1.text.startswith("Trong Luật này")  # lead-in merged into khoản 1
    assert k1.text.endswith("năm 2024. Hết khoản 1.")
    assert k2.text == "2. Xe là phương tiện;\na) xe ô tô;\nb) xe mô tô."
    assert d2.muc == "Mục 1 QUY TẮC" and d2.khoan is None
    assert "5. không phải khoản" in d2.text


def test_khoan_letter_suffix_and_repealed():
    lines = [
        ("Điều 1. A", True),
        ("1. một", False),
        ("1a. một a", False),
        ("2. (được bãi bỏ)", False),
        ("3. ba", False),
    ]
    assert [c.khoan for c in parse(lines, DOC)] == ["1", "1a", "3"]


def test_amending_doc_whole_article_and_targets():
    lines = [
        ("Điều 1. Sửa đổi, bổ sung Điều 42", True),
        ('"Điều 42. Thẩm quyền', True),  # quoted new article: not a new Điều, not part of the title
        ("1. Chủ tịch có quyền: phạt tiền.", False),
        ("Điều 2. Bổ sung, thay thế một số cụm từ", True),
        ("1. Bỏ cụm từ tại khoản 1 Điều 6.", False),
        ("2. Bỏ cụm từ tại Điều 7 và Điều 6.", False),
    ]
    d1, d2 = parse(lines, AMENDING)
    assert (d1.id, d1.dieu_title, d1.amends_dieu) == ("nd-sua/d1", "Sửa đổi, bổ sung Điều 42", ["42"])
    assert d1.text.startswith('"Điều 42.')
    assert d2.amends_dieu == ["6", "7"]  # no target in title -> refs from body, deduped


@pytest.mark.skipif(not (RAW / "238-2026-nd-cp.pdf").exists(), reason="run ingest first to download PDFs")
def test_real_documents():
    chunks = build_chunks(load_sources())
    expected = {"luat-36-2024": 89, "nd-168-2024": 55, "nd-238-2026": 21}  # article counts of the real texts
    assert {d: len({c.dieu for c in chunks if c.doc_id == d}) for d in expected} == expected
    assert len({c.id for c in chunks}) == len(chunks)
    for c in chunks:  # gazette headers, e-signatures, part markers and VBHN footnotes are gone
        assert not any(s in c.text for s in ("CÔNG BÁO", "Ký bởi", "Tiếp theo", "Xem tiếp", "203/2025/QH15"))
    by_id = {c.id: c for c in chunks}
    assert "200.000 đồng đến 400.000 đồng" in by_id["nd-168-2024/d7/k1"].text
    assert by_id["nd-168-2024/d39/k3"].text.startswith("3. Phạt tiền")  # khoản split across 2 gazette issues
    assert by_id["nd-238-2026/d7"].amends_dieu == ["20"]
