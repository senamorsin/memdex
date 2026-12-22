"""Private reference images. Only the fixed public portrait is cached on disk."""

import base64
import hashlib
import io
import re
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx
from PIL import Image, ImageDraw, ImageFilter, ImageOps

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


def validate_pose(pose, pose_from_reference, *, sokolov, uploaded):
    """Check that the requested pose has the references FLUX will need."""
    if not isinstance(pose, str) or len(pose) > 160 or not pose.isprintable():
        raise ValueError("Опишите позу одной строкой до 160 символов.")
    pose = pose.strip()
    if type(pose_from_reference) is not bool or (
        pose_from_reference and (pose or not uploaded)
    ):
        raise ValueError("Задайте позу словами или приложите фото для позы.")
    if (pose or pose_from_reference) and not sokolov:
        raise ValueError("Укажите Соколова в сцене, теме или надписи.")
    return pose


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


@lru_cache(maxsize=2)
def face_portrait(*, full_body=False):
    """Keep Sokolov's features while removing the tilt and most of the jacket."""
    # Eye midpoint, roll and crop are specific to the pinned 768 px HSE photo.
    with Image.open(io.BytesIO(portrait())) as source:
        if source.size != (768, 768):
            raise ValueError("Unexpected portrait dimensions")
        level = source.rotate(-22, Image.Resampling.BICUBIC, center=(400, 338))
        # 7:8 fits the worker's 16 px grid at both 512 and 384 px heights.
        face = level.crop((149, 64, 611, 592)).convert("RGB")
        # The rotated wall trim otherwise tilts the entire generated scene.
        # Feather this portrait's outline to remove the wall and shoulders.
        mask = Image.new("L", face.size)
        ImageDraw.Draw(mask).polygon(
            [
                (35, 155),
                (73, 79),
                (180, 8),
                (323, 40),
                (428, 142),
                (394, 254),
                (401, 303),
                (375, 370),
                (354, 450),
                (286, 519),
                (209, 521),
                (145, 479),
                (96, 330),
                (57, 300),
            ],
            fill=255,
        )
        face = Image.composite(
            face,
            Image.new("RGB", face.size, "#dcdad4"),
            mask.filter(ImageFilter.GaussianBlur(10)),
        )
        # Fewer image tokens keep the close-up from dictating the new framing.
        if full_body:
            face = face.resize((112, 128), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        face.save(buf, "JPEG", quality=95, subsampling=0)
        return buf.getvalue()


def standing_guide(image):
    """Reduce competing facial detail for a standing figure on a plain backdrop."""
    import numpy as np

    sample = image.convert("RGB")
    sample.thumbnail((256, 256))
    pixels = np.asarray(sample, dtype=np.int16)
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    mask = np.max(np.abs(pixels - np.median(border, axis=0)), axis=2) > 40
    bounds = Image.fromarray(mask).getbbox()
    if not bounds:
        return None
    left, top, right, bottom = bounds
    width, height = right - left, bottom - top
    if (
        left == 0
        or top == 0
        or right == sample.width
        or bottom == sample.height
        or height < 64
        or height < 1.5 * width
    ):
        return None
    # Two distinct legs should be visible across most rows below the knees.
    legs = mask[top + height * 3 // 4 : top + height * 9 // 10]
    starts = np.count_nonzero(legs[:, 1:] & ~legs[:, :-1], axis=1)
    if np.mean(starts == 2) <= 0.6:
        return None
    scale = image.height / sample.height
    guide = image.convert("L")
    head = (
        round(left * scale),
        round(top * scale),
        round(right * scale),
        round((top + height * 0.15) * scale),
    )
    guide.paste(
        guide.crop(head).filter(ImageFilter.GaussianBlur(height * scale / 75)), head
    )
    buf = io.BytesIO()
    guide.save(buf, "JPEG", quality=94)
    return buf.getvalue()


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
