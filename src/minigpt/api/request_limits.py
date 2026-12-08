"""Fixed request limits for the public HTTP boundary."""

from __future__ import annotations

import json
from typing import Any, Awaitable, Callable


# 1 MiB accommodates a 33-message history with 4096-character UTF-8 messages,
# while placing a firm upper bound on the body buffered by the API.
MAX_REQUEST_BODY_BYTES = 1 * 1024 * 1024
MAX_MESSAGE_LENGTH = 4096
# 32 prior messages (16 complete turns) plus the current user message.
MAX_CHAT_HISTORY_MESSAGES = 33


class RequestBodyLimitMiddleware:
    """Reject oversized HTTP bodies, including bodies without Content-Length."""

    def __init__(self, app: Callable[..., Awaitable[Any]], max_body_bytes: int = MAX_REQUEST_BODY_BYTES):
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", ()))
        content_length = headers.get(b"content-length")
        if content_length is not None:
            try:
                declared_length = int(content_length)
            except ValueError:
                declared_length = None
            if declared_length is not None and declared_length > self.max_body_bytes:
                await self._send_too_large(send)
                return

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue

            body.extend(message.get("body", b""))
            if len(body) > self.max_body_bytes:
                await self._send_too_large(send)
                return
            if not message.get("more_body", False):
                break

        replayed = False

        async def replay_receive():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {
                    "type": "http.request",
                    "body": bytes(body),
                    "more_body": False,
                }
            return await receive()

        await self.app(scope, replay_receive, send)

    async def _send_too_large(self, send) -> None:
        payload = json.dumps(
            {
                "detail": (
                    "Request body exceeds the maximum allowed size "
                    f"of {self.max_body_bytes} bytes."
                )
            }
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(payload)).encode("ascii")),
                    (b"connection", b"close"),
                ],
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": payload,
                "more_body": False,
            }
        )
