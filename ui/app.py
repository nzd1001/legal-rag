"""Chat UI over the HTTP API (it never imports the RAG pipeline, so it can run on a box without a GPU).

Run: uv run --group ui streamlit run ui/app.py   (API_URL defaults to http://localhost:8000)
"""

import json
import os
import uuid
from itertools import chain

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")
HISTORY = 6  # messages sent with each question: what the router reads (the API caps history at 20)


def events(question: str, history: list[dict], session_id: str):
    """Parse the API's SSE stream: each event is one `event:` line plus one JSON `data:` line."""
    body = {"question": question, "history": history, "session_id": session_id}
    with httpx.stream("POST", f"{API_URL}/chat", json=body, timeout=120) as r:
        r.raise_for_status()
        event = None
        for line in r.iter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                yield event, json.loads(line[5:])


def show_meta(sources: list[dict], done: dict) -> None:
    """Output-check warnings, then the cited passages so the user can verify the answer."""
    for w in done.get("warnings", []):
        st.warning(f"Cần kiểm tra lại: {w}", icon="⚠️")
    cited = [(n, s) for n, s in enumerate(sources, 1) if s["id"] in done.get("citations", [])]
    if not cited:
        return
    with st.expander(f"Căn cứ pháp lý ({len(cited)})"):
        for n, s in cited:
            khoan = f" khoản {s['khoan']}" if s["khoan"] else ""
            st.markdown(f"**[{n}] {s['doc_short']} – Điều {s['dieu']}{khoan}.** {s['dieu_title']}")
            st.text(s["text"])


st.set_page_config(page_title="Hỏi đáp luật giao thông", page_icon="⚖️")
st.title("Hỏi đáp luật giao thông đường bộ")
st.caption(
    "Trả lời dựa trên Luật Trật tự, an toàn giao thông đường bộ 2024, NĐ 168/2024/NĐ-CP và NĐ 238/2026/NĐ-CP. "
    "Chỉ mang tính tham khảo, không thay thế tư vấn pháp lý."
)

messages = st.session_state.setdefault("messages", [])
session_id = st.session_state.setdefault("session_id", uuid.uuid4().hex)  # one per browser session
for m in messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        show_meta(m.get("sources", []), m.get("done", {}))

if question := st.chat_input("Hỏi về luật giao thông đường bộ, mức phạt, giấy phép lái xe..."):
    history = [{"role": m["role"], "content": m["content"]} for m in messages[-HISTORY:]]
    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        meta: dict = {}

        def tokens():
            for event, data in events(question, history, session_id):
                if event == "token":
                    yield data
                elif event == "error":
                    yield f"\n\n⚠️ {data['message']}"
                else:
                    meta[event] = data

        try:
            # Retrieval runs before the first token arrives: keep the spinner up until then.
            with st.spinner("Đang tra cứu văn bản..."):
                stream = tokens()
                first = next(stream, "")
            answer = st.write_stream(chain([first], stream))
        except httpx.HTTPError as e:
            st.error(f"Không kết nối được API ({API_URL}): {e}")
            st.stop()
        show_meta(meta.get("sources", []), meta.get("done", {}))
    messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": meta.get("sources", []),
            "done": meta.get("done", {}),
        }
    )
