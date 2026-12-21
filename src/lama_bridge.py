"""Use a private GPU socket for inpainting. Only the LAN host typesets text."""

import io
import logging

import httpx
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from PIL import Image

from src.lama import Lama

logger = logging.getLogger(__name__)
ENDPOINT = "/internal/lama/inpaint"
MAX_BYTES = 1200 * 1024
private_router = APIRouter(include_in_schema=False)


def _png(image):
    buffer = io.BytesIO()
    image.save(buffer, "PNG", compress_level=2)
    return buffer.getvalue()


def _decode(data, mode):
    if not 0 < len(data) <= MAX_BYTES:
        raise ValueError("Invalid tile length")
    with Image.open(io.BytesIO(data), formats=["PNG"]) as tile:
        if tile.size != (512, 512) or tile.mode != mode or tile.is_animated:
            raise ValueError("Invalid tile format")
        return tile.copy()


def _restore(model, data):
    try:
        tile = _decode(data, "RGBA")
    except (OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(422, "Invalid LaMa tile") from None
    result = model.inpaint(tile.convert("RGB"), tile.getchannel("A"))
    return _png(result)


@private_router.post(ENDPOINT)
async def restore_tile(request: Request):
    """Mount only on the GPU host's private Unix socket, never on the LAN app."""
    if request.headers.get("content-type") != "image/png":
        raise HTTPException(415)
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_BYTES:
            raise HTTPException(413)
        data.extend(chunk)
    model = request.app.state.edits.generate
    png = await run_in_threadpool(_restore, model, data)
    return Response(png, media_type="image/png", headers={"Cache-Control": "no-store"})


class RemoteLama(Lama):
    """Share the remote session pool and keep the result cache on the LAN host."""

    remote = True

    def __init__(self, client, info, fallback):
        self.client = client
        self.fallback = fallback
        self.font = fallback.font
        self.workers = info["workers"]
        self.gpus = info["gpus"]
        self.device = "cuda"
        if not (1 <= self.gpus <= self.workers <= 8) or self.workers % self.gpus:
            raise ValueError("Unexpected GPU worker configuration")

    @property
    def configured(self):
        return bool(self.font)

    def close(self):
        self.client.close()

    def inpaint(self, square, mask):
        tile = square.copy()
        tile.putalpha(mask)
        try:
            response = self.client.post(
                ENDPOINT, content=_png(tile), headers={"Content-Type": "image/png"}
            )
            response.raise_for_status()
            return _decode(response.content, "RGB")
        except (httpx.HTTPError, OSError, ValueError, Image.DecompressionBombError):
            if not self.fallback.configured:
                raise
            logger.warning("LaMa socket unavailable, restoring the tile locally")
            return self.fallback.inpaint(square, mask)


def connect(socket_path, fallback):
    client = httpx.Client(
        transport=httpx.HTTPTransport(uds=socket_path),
        base_url="http://localhost",
        timeout=httpx.Timeout(12, connect=2),
    )
    try:
        info = client.get("/api/editor").raise_for_status().json()
        if info.get("name") != "LaMa" or info.get("device") != "cuda":
            raise ValueError("Expected a LaMa GPU service")
        return RemoteLama(client, info, fallback)
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        client.close()
        if not fallback.configured:
            raise
        logger.warning("Starting with local LaMa because the GPU socket is unavailable")
        return fallback
