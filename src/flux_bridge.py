"""Private FLUX bridge. Send a scene only, filter the PNG, then add literal captions."""

import hashlib
import io
import logging
import os
import re
import threading
import time
import unicodedata
from dataclasses import dataclass

import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

from src import moderation
from src.lama import font_path

SIDE = 768
MODERATION_ERROR = "Не удалось пропустить мем через фильтр. Измените описание или подпись. Попытка сохранена."
STYLES = {
    "comic": "Expressive hand-drawn comic illustration, rich colors, clear outlines, visual comedy",
    "photo": "Candid comedic photograph, natural daylight, believable textures and expressive faces",
    "pixel": "Playful retro pixel art, bold silhouettes, crisp pixel clusters, limited palette",
    "clay": "Charming hand-crafted stop-motion clay figures, miniature props, soft studio lighting",
    "lowres": "Early internet reaction meme, candid snapshot from a cheap compact camera, direct flash, exaggerated expression, bold simple composition",
}
RESTRICTED = re.compile(
    r"\b(?:undress\w*|без одежды|раздет\w*|раздева\w*|раздень\w*|нагишом|"
    r"гол(?:ого|ых|ыми|ой|ая|ою|ому|ым|ышом)|топлес|бикини|topless|lingerie|"
    r"обнаж\w*|полугол\w*|fetish\w*|эроти\w*|фетиш\w*|lewd|explicit|porn\w*|"
    r"bikini|hentai|xxx|erotic\w*|deepfake\w*|дипфейк\w*|генитал\w*|"
    r"breasts?|nipples?|соск(?:и|ов|ами)|кровав\w*|расчлен\w*)\b"
)


def validate_prompt(prompt, caption):
    for text in (prompt, caption):
        text = moderation.norm(text)
        text = "".join(c for c in text if unicodedata.category(c) != "Cf")
        clean = re.sub(r"[\W_]+", " ", text)
        for pattern in (
            moderation.AGE,
            moderation.GRAPHIC,
            moderation.SENSITIVE,
            RESTRICTED,
        ):
            if pattern.search(text) or pattern.search(clean):
                raise ValueError(MODERATION_ERROR)


class Screen:
    """Apply the catalogue's pinned five-class model in memory, without a cache."""

    def __init__(self):
        import onnxruntime as ort

        weights = moderation.MODEL.read_bytes()
        if hashlib.sha256(weights).hexdigest() != moderation.WEIGHTS:
            raise ValueError("Unexpected screening model")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.model = ort.InferenceSession(
            weights, opts, providers=["CPUExecutionProvider"]
        )
        self.entry = self.model.get_inputs()[0].name

    def __call__(self, image):
        tile = image.resize((224, 224), Image.Resampling.BILINEAR)
        pixels = np.asarray(tile, dtype=np.float32) / np.float32(255)
        scores = self.model.run(None, {self.entry: pixels[None]})[0]
        if (
            scores.shape != (1, 5)
            or not np.isclose(scores.sum(), 1, atol=1e-3)
            or not np.all((scores >= 0) & (scores <= 1))
            or scores[0, [1, 3, 4]].sum() >= moderation.REVIEW
        ):
            raise ValueError(MODERATION_ERROR)


def _label(draw, text, top, font_file):
    # Find the largest word-wrapped size that fits the margin. Keep the centre
    # free for the subject, even when OCR returned many lines.
    low, high, best = 1, 82, None
    while low <= high:
        size = (low + high) // 2
        font = ImageFont.truetype(font_file, size)
        options = {
            "font": font,
            "stroke_width": max(1, round(size * 0.065)),
            "align": "center",
            "spacing": max(2, size // 9),
        }
        lines = []
        for word in text.split():
            if lines and font.getlength(lines[-1] + " " + word) <= SIDE - 72:
                lines[-1] += " " + word
            else:
                lines.append(word)
        label = "\n".join(lines)
        l, t, r, b = draw.multiline_textbbox((0, 0), label, **options)
        if r - l <= SIDE - 48 and b - t <= SIDE * 0.285:
            best = (
                ((SIDE - r - l) // 2, 24 - t if top else SIDE - 24 - b),
                label,
                options,
            )
            low = size + 1
        else:
            high = size - 1
    if not best:
        raise ValueError("Caption does not fit")
    position, label, options = best
    draw.multiline_text(position, label, fill="white", stroke_fill="#121316", **options)


@dataclass(frozen=True)
class Rendered:
    png: bytes
    background: bytes | None


def _low_resolution(image):
    # Reposting at two different sizes leaves overlapping JPEG blocks and
    # ringing around letters. Restore the canvas size with visible pixels.
    for size, quality in ((192, 16), (256, 10)):
        reduced = image.resize((size, size), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        reduced.save(buf, "JPEG", quality=quality, subsampling=2)
        with Image.open(buf, formats=["JPEG"]) as jpeg:
            image = jpeg.copy()
    return image.resize((SIDE, SIDE), Image.Resampling.NEAREST)


def _encoded(image, lowres):
    if lowres:
        image = _low_resolution(image)
    image.info.clear()
    png_info = PngImagePlugin.PngInfo()
    png_info.add_text("Software", "Memdex / FLUX 3 Klein (AI-generated image)")
    out = io.BytesIO()
    image.save(out, "PNG", pnginfo=png_info, compress_level=3)
    return out.getvalue()


def compose(data, caption, screen, font_file, *, lowres=False):
    if not 0 < len(data) < 4 << 20:
        raise ValueError("Unexpected image length")
    with Image.open(io.BytesIO(data), formats=["PNG"]) as source:
        if source.size != (SIDE, SIDE) or source.mode != "RGB" or source.is_animated:
            raise ValueError("Unexpected FLUX result")
        image = source.copy()
    screen(image)
    parts = [line.strip() for line in caption.splitlines() if line.strip()]
    background = _encoded(image, lowres) if parts else None
    draw = ImageDraw.Draw(image)
    if len(parts) > 1:
        _label(draw, parts.pop(0), True, font_file)
    if parts:
        _label(draw, " ".join(parts), False, font_file)
    return Rendered(_encoded(image, lowres), background)


class Flux:
    def __init__(self, socket, fallback=None):
        self.font = font_path()
        if not self.font:
            raise ValueError("Missing caption font")
        self.screen = Screen()
        self.clients = tuple(
            httpx.Client(
                transport=httpx.HTTPTransport(uds=path),
                base_url="http://localhost",
                timeout=httpx.Timeout(150, connect=3),
                trust_env=False,
            )
            for path in dict.fromkeys((socket, fallback))
            if path
        )
        self.check_lock = threading.Lock()
        self.active = None
        self.until = 0

    def _choose(self, skip=None):
        for client in self.clients:
            if client is skip:
                continue
            try:
                reply = client.get("/health", timeout=2).raise_for_status().json()
                if reply.get("size") == SIDE and reply.get("available") is True:
                    return client
            except (httpx.HTTPError, ValueError, RuntimeError, AttributeError):
                continue
        return None

    def _preferred(self):
        # Share the preferred healthy socket across all polling tabs.
        if self.until <= time.monotonic() and self.check_lock.acquire(blocking=False):
            try:
                self.active = self._choose()
            finally:
                self.until = time.monotonic() + 4
                self.check_lock.release()
        return self.active

    @property
    def available(self):
        return self._preferred() is not None

    def _render(self, scene):
        client = self.clients[0] if len(self.clients) == 1 else self._preferred()
        if client is None:
            raise httpx.ConnectError("No FLUX worker available")
        try:
            return client.post("/render", json={"prompt": scene}).raise_for_status()
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.HTTPStatusError) as exc:
            # Only a failed connection or rejection before the worker took its
            # lock is safe to repeat. A 503 may mean inference already ran.
            if (
                isinstance(exc, httpx.HTTPStatusError)
                and exc.response.status_code != 429
            ):
                raise
            self.until = 0
            other = self._choose(skip=client)
            if other is None:
                raise
            return other.post("/render", json={"prompt": scene}).raise_for_status()

    def __call__(self, prompt, caption, style):
        validate_prompt(prompt, caption)
        scene = (
            f"{STYLES[style]}. Create an original family-friendly meme scene. "
            f"{prompt}. All people fully clothed. Center the main subject with breathing room "
            "above and below. Plain background at the top and bottom. No text, lettering, signage or watermark."
        )
        try:
            response = self._render(scene)
        except httpx.HTTPError:
            self.until = 0
            raise
        return compose(
            response.content, caption, self.screen, self.font, lowres=style == "lowres"
        )

    def close(self):
        for client in self.clients:
            client.close()


def configured():
    socket = os.environ.get("MEMDEX_FLUX_SOCKET")
    if socket:
        try:
            return Flux(socket, os.environ.get("MEMDEX_FLUX_FALLBACK_SOCKET"))
        except (OSError, ValueError, ImportError) as exc:
            logging.getLogger(__name__).error("FLUX disabled (%s)", type(exc).__name__)
    return None
