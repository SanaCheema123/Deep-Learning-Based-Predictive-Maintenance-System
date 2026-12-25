from __future__ import annotations

import asyncio

from backend.api.body_limit import RequestBodyLimitMiddleware


def test_request_body_limit_rejects_oversized_chunked_body_before_app():
    called = False
    messages = iter([
        {"type": "http.request", "body": b"1234", "more_body": True},
        {"type": "http.request", "body": b"5678", "more_body": True},
        {"type": "http.request", "body": b"9", "more_body": False},
    ])
    sent = []

    async def receive():
        return next(messages)

    async def send(message):
        sent.append(message)

    async def app(scope, receive, send):
        nonlocal called
        called = True

    middleware = RequestBodyLimitMiddleware(app, max_body_bytes=8)
    asyncio.run(middleware({"type": "http", "method": "POST", "headers": []}, receive, send))

    assert called is False
    assert sent[0]["status"] == 413
    assert b"request_body_too_large" in sent[1]["body"]


def test_request_body_limit_allows_chunked_body_at_limit_and_replays_it():
    received = bytearray()
    messages = iter([
        {"type": "http.request", "body": b"1234", "more_body": True},
        {"type": "http.request", "body": b"5678", "more_body": False},
    ])
    sent = []

    async def receive():
        return next(messages)

    async def send(message):
        sent.append(message)

    async def app(scope, downstream_receive, downstream_send):
        message = await downstream_receive()
        received.extend(message["body"])
        await downstream_send({"type": "http.response.start", "status": 200, "headers": []})
        await downstream_send({"type": "http.response.body", "body": b"ok"})

    middleware = RequestBodyLimitMiddleware(app, max_body_bytes=8)
    asyncio.run(middleware({"type": "http", "method": "POST", "headers": []}, receive, send))

    assert received == b"12345678"
    assert sent[0]["status"] == 200
