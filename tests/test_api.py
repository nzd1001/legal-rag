import json

from fastapi.testclient import TestClient

from legal_rag import api

client = TestClient(api.app)  # not used as a context manager: lifespan (model warm-up) is skipped


def sse(text: str) -> list[tuple[str, object]]:
    out, event = [], None
    for line in text.splitlines():
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            out.append((event, json.loads(line[5:])))
    return out


def test_chat_streams_events_in_order(monkeypatch):
    def fake(question, history, session_id):
        assert history == [{"role": "user", "content": "trước"}] and session_id == "abc-123"
        yield "sources", [{"id": "a"}]
        yield "token", "Phạt\n"
        yield "token", "[1]"
        yield "done", {"question": question, "citations": ["a"]}

    monkeypatch.setattr(api, "stream_answer", fake)
    body = {"question": "q", "history": [{"role": "user", "content": "trước"}], "session_id": "abc-123"}
    r = client.post("/chat", json=body)
    assert r.headers["content-type"].startswith("text/event-stream")
    assert sse(r.text) == [
        ("sources", [{"id": "a"}]),
        ("token", "Phạt\n"),  # JSON data keeps newlines inside one SSE line
        ("token", "[1]"),
        ("done", {"question": "q", "citations": ["a"]}),
    ]


def test_chat_reports_failure_in_band(monkeypatch):
    def boom(question, history, session_id):
        yield "sources", []
        raise RuntimeError("openai down")

    monkeypatch.setattr(api, "stream_answer", boom)
    events = sse(client.post("/chat", json={"question": "q"}).text)
    assert events[-1][0] == "error" and "openai" not in events[-1][1]["message"]


def test_chat_validates_input():
    assert client.post("/chat", json={"question": ""}).status_code == 422
    bad_role = {"question": "q", "history": [{"role": "system", "content": "x"}]}
    assert client.post("/chat", json=bad_role).status_code == 422
    non_ascii_session = {"question": "q", "session_id": "phiên 1"}  # Langfuse requires ASCII
    assert client.post("/chat", json=non_ascii_session).status_code == 422
