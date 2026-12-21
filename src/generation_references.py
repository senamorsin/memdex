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
# https://www.hse.ru/staff/esokolov/ and https://github.com/esokolov/ml-course-hse
PORTRAIT_URL = "https://avatars.githubusercontent.com/u/1822514?v=4"
PORTRAIT_SHA256 = "d8f0523504071e0d18c6161443353e811068c32b65eb4e06bd4bc00fc4f5a7d4"
PORTRAIT_FILE = Path("data/private/references/sokolov.jpg")
SURNAME = re.compile(r"\bсоколов(?:а|у|ым|е)?\b", re.IGNORECASE)


def mentions_sokolov(*texts):
    return any(SURNAME.search(text) for text in texts)


@lru_cache(maxsize=1)
def portrait():
    """Pin the exact public image so a later avatar change can't alter the subject."""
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
