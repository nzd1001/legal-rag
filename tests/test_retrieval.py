from legal_rag import retrieval


def c(doc, dieu, k=None):
    return {"id": f"{doc}/d{dieu}" + (f"/k{k}" if k else ""), "doc_id": doc, "dieu": dieu}


def test_with_amendments_inserts_after_first_hit_without_duplicates(monkeypatch):
    amend7 = c("nd-238", "4")
    monkeypatch.setattr(retrieval, "amendment_map", lambda: {("nd-168", "7"): [amend7]})
    hits = [c("nd-168", "7", "1"), c("luat", "2"), c("nd-168", "7", "3"), amend7]
    assert [x["id"] for x in retrieval.with_amendments(hits)] == [
        "nd-168/d7/k1",
        "nd-238/d4",  # pulled up right after the article it amends
        "luat/d2",
        "nd-168/d7/k3",  # already-inserted amendment not repeated
    ]
