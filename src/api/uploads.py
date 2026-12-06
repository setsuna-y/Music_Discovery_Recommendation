"""Bound multipart request bodies before a multipart parser can spool them to disk."""

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send


class UploadLimit:
    """Allow a limited amount of form framing beyond the configured file size."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] != "/songs/import" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        file_limit = scope["app"].state.config["api"]["max_upload_bytes"]
        max_body = file_limit + 65536  # multipart boundary, headers and filename
        length = dict(scope.get("headers", [])).get(b"content-length", b"")
        oversize = length.isdigit() and int(length) > max_body
        body = bytearray()
        while not oversize:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            part = message.get("body", b"")
            oversize = len(body) + len(part) > max_body
            if not oversize:
                body.extend(part)
            if not message.get("more_body", False):
                break
        if oversize:
            error = JSONResponse(
                status_code=413, content={"detail": f"Upload limit is {file_limit} bytes."}
            )
            await error(scope, receive, send)
            return

        async def replay() -> Message:
            nonlocal body
            if body is not None:
                data, body = bytes(body), None
                return {"type": "http.request", "body": data, "more_body": False}
            return await receive()

        await self.app(scope, replay, send)
