"""Private reference images. Only the fixed public portrait is cached on disk."""

import base64
import hashlib
import io
import re
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx
from PIL import Image, ImageOps

MAX_BYTES = 1 << 20
MAX_BASE64 = 4 * ((MAX_BYTES + 2) // 3)
# Evgeny Sokolov © HSE University, https://www.hse.ru/news/life/1211467864.html
PORTRAIT_URL = (
    "https://www.hse.ru/pubs/share/thumb/1211512328:c1152x1152+492+56:r768x768!.jpeg"
)
PORTRAIT_SHA256 = "80ac5560a473087b4fec1acceeb2b3d7f2587ef73334ff65937cc6bbdb6abd1d"
PORTRAIT_FILE = Path("data/private/references") / f"sokolov-{PORTRAIT_SHA256[:12]}.jpg"
SURNAME = re.compile(r"\bсоколов(?:а|у|ым|е)?\b", re.IGNORECASE)


def mentions_sokolov(*texts):
    return any(SURNAME.search(text) for text in texts)


@lru_cache(maxsize=1)
def portrait():
    """Verify the published HSE portrait before using it as a reference."""
    cached = PORTRAIT_FILE.is_file()
    if cached:
        raw = PORTRAIT_FILE.read_bytes()
    else:
        with httpx.stream("GET", PORTRAIT_URL, timeout=8, trust_env=False) as response:
            response.raise_for_status()
            buf = bytearray()
            for chunk in response.iter_bytes():
                if len(buf) + len(chunk) > MAX_BYTES:
                    raise ValueError("Unexpected portrait size")
                buf.extend(chunk)
            raw = bytes(buf)
    if hashlib.sha256(raw).hexdigest() != PORTRAIT_SHA256:
        raise ValueError("Unexpected reference portrait")
    if not cached:
        PORTRAIT_FILE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=PORTRAIT_FILE.parent, delete=False) as out:
            out.write(raw)
        Path(out.name).replace(PORTRAIT_FILE)
    return raw


def decode_upload(value):
    """Bound decoded pixels and strip profiles, location and other metadata."""
    if not isinstance(value, str) or not 1 <= len(value) <= MAX_BASE64:
        raise ValueError
    try:
        raw = base64.b64decode(value, validate=True)
        if len(raw) > MAX_BYTES:
            raise ValueError
        with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as source:
            if max(source.size) > 1024 or getattr(source, "is_animated", False):
                raise ValueError
            rgba = ImageOps.exif_transpose(source).convert("RGBA")
            image = Image.new("RGB", rgba.size, "white")
            image.paste(rgba, mask=rgba.getchannel("A"))
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=92)
        if buf.tell() > MAX_BYTES:
            raise ValueError
        return buf.getvalue()
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError from exc


if __name__ == "__main__":
    portrait()
    print(PORTRAIT_FILE)
