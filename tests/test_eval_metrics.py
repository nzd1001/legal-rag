import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "eval"))
from run_eval import bm25, score  # noqa: E402


def test_score_khoan_and_dieu_levels():
    gold = ["nd/d7/k1", "nd/d7/k9"]
    ranked = ["nd/d6/k2", "nd/d7/k3", "nd/d7/k1"]
    s = score(gold, ranked)
    assert s["khoan_R@1"] == 0 and s["khoan_R@5"] == 0.5 and s["khoan_MRR"] == 1 / 3
    # article level: ranking dedups to [nd/d6, nd/d7] -> gold article found at rank 2
    assert s["dieu_R@1"] == 0 and s["dieu_R@5"] == 1 and s["dieu_MRR"] == 0.5


def test_bm25_ranks_lexical_match_first():
    chunks = [
        {"id": "a", "dieu_title": "Tốc độ", "text": "chạy quá tốc độ bị phạt tiền"},
        {"id": "b", "dieu_title": "Nồng độ cồn", "text": "uống rượu bia nồng độ cồn"},
        {"id": "c", "dieu_title": "Đỗ xe", "text": "đỗ xe sai nơi quy định"},
    ]
    assert bm25(chunks)("phạt nồng độ cồn", 3)[0] == "b"
