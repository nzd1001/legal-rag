"""HTTP API. POST /chat streams Server-Sent Events: `sources` (context passages, numbered as cited [n]),
`token`* (answer deltas), then `done` ({question, citations}) or `error`.

Run: uv run --env-file .env uvicorn legal_rag.api:app --port 8000
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field

from legal_rag.generation import stream_answer
from legal_rag.retrieval import search

log = logging.getLogger(__name__)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    # Only the last 6 messages are used (router) and the last 2 (answer); the cap just bounds request size.
    history: list[Message] = Field(default=[], max_length=20)
    # Groups one conversation's traces in Langfuse; ASCII only (Langfuse requirement).
    session_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,100}$")


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load bge-m3 + reranker onto the GPU and touch Qdrant before serving, so the first user doesn't wait ~20s
    # and a missing index fails the deploy instead of the first request.
    search("khởi động", k=1, rerank=True)
    yield


app = FastAPI(title="legal-rag", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_class=EventSourceResponse)
def chat(req: ChatRequest) -> Iterator[ServerSentEvent]:
    try:
        history = [m.model_dump() for m in req.history]
        for event, data in stream_answer(req.question, history, req.session_id):
            yield ServerSentEvent(event=event, data=data)
    except Exception:  # status 200 is already sent once streaming starts: report the failure in-band
        log.exception("chat failed")  # details stay in server logs, not in the client
        yield ServerSentEvent(
            event="error", data={"message": "Đã có lỗi khi tạo câu trả lời, vui lòng thử lại."}
        )
