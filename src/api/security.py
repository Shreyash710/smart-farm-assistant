"""Request boundaries for the local Smart Farm API."""
from fastapi import HTTPException
from PIL import Image
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

LOCAL_ORIGINS = [
    f"http://{host}:{port}"
    for host in ("localhost", "127.0.0.1")
    for port in (3000, 5173, 8000)
]
MAX_IMAGE = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000
FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG",
           ".bmp": "BMP", ".webp": "WEBP"}


class LocalRequestGuard:
    def __init__(self, app):
        self.app = TrustedHostMiddleware(
            app, allowed_hosts=["localhost", "127.0.0.1", "testserver"],
            www_redirect=False,
        )

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        if any(origin not in LOCAL_ORIGINS for origin in headers.getlist("origin")):
            return await JSONResponse({"detail": "Origin denied."}, 403)(scope, receive, send)
        if scope["method"] != "POST":
            return await self.app(scope, receive, send)

        # Bound actual bytes before multipart parsing, including chunked uploads.
        limit = MAX_IMAGE + 65536 if scope["path"].rstrip("/") == "/scan" else 262144
        body = bytearray()
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return
            chunk = event.get("body", b"")
            if len(body) + len(chunk) > limit:
                return await JSONResponse({"detail": "Request too large."}, 413)(scope, receive, send)
            body.extend(chunk)
            if not event.get("more_body"):
                break

        async def replay():
            nonlocal body
            if body is None:
                return await receive()
            content = bytes(body)
            body = None
            return {"type": "http.request", "body": content, "more_body": False}

        return await self.app(scope, replay, send)


def validate_image(stream, extension):
    try:
        if stream.seek(0, 2) > MAX_IMAGE:
            raise HTTPException(413, "Image exceeds 10 MiB.")
        stream.seek(0)
        with Image.open(stream, formats=[FORMATS[extension]]) as image:
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, "Image exceeds 25 megapixels.")
            if getattr(image, "is_animated", False):
                raise HTTPException(400, "Upload a single still image.")
            image.load()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, "Invalid or mismatched image.") from exc
    finally:
        stream.seek(0)
