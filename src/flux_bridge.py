"""Private FLUX bridge. Send a scene only, filter the PNG, then add literal captions."""

import base64
import hashlib
import io
import logging
import os
import re
import threading
import time
import unicodedata
from dataclasses import dataclass, field

import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

from src import (
    generation_poses,
    generation_references,
    generation_translation,
    moderation,
)
from src.lama import font_path

SIDE = 768
MODERATION_ERROR = "Не удалось пропустить мем через фильтр. Измените описание или подпись. Попытка сохранена."
STYLES = {
    "comic": "Single-panel editorial cartoon, bold ink contours, flat limited colors, halftone shadows. Convey the joke through the action and a deadpan reaction. Simple background, no speech bubbles",
    "photo": "Photorealistic candid photograph, natural lighting, believable textures and proportions",
    "pixel": "Playful retro pixel art, bold silhouettes, crisp pixel clusters, limited palette",
    "clay": "Charming hand-crafted stop-motion clay figures, miniature props, soft studio lighting",
    "lowres": "Early internet reaction meme, candid snapshot from a cheap compact camera, direct flash, exaggerated expression, bold simple composition",
    "watercolor": "Loose watercolor sketch on textured paper, expressive ink accents and soft washes",
    "cutout": "Handmade cut-paper collage, layered shapes, crisp paper edges and soft shadows",
    "engraving": "Antique copperplate illustration, crosshatching on ivory paper, intricate details",
    "retro": "Surreal 1980s airbrush illustration, neon rim lighting, dramatic perspective",
}
DEFAULT_STRENGTH = 65


def build_scene(
    prompt,
    style,
    custom_style="",
    *,
    sokolov=False,
    uploaded=False,
    pose="",
    pose_from_reference=False,
    full_body=False,
):
    instructions = []
    if pose_from_reference:
        if full_body:
            instructions.append(
                "Full length in color, head to toe with both shoes visible"
            )
        instructions.append(
            "Edit image 1. Keep the exact pose, framing, hands and feet in place. "
            "Use Evgeny Sokolov's entire head from image 2, matching his face, hair, "
            "round glasses and beard. Change his outfit and surroundings as requested"
        )
    elif sokolov and (full_body or pose):
        if full_body:
            instructions.append("Wide full-body shot from a distance")
        if pose:
            instructions.append(pose.rstrip(". ") or pose)
        if full_body:
            instructions.append(
                "Keep the entire gesture and all limbs within the frame, including fingertips"
            )
        else:
            instructions.append("Frame the entire requested gesture")
    elif sokolov:
        instructions.append(
            "Show Evgeny Sokolov in a new scene. Use image 1 for his identity only. "
            "Preserve his facial proportions, eyes, round wire glasses, hairline and beard"
        )
        instructions.append(
            "Pose his head and body naturally for the action in the scene"
        )
    instructions.append(prompt.rstrip(". ") or prompt)
    if sokolov and not pose_from_reference and (full_body or pose):
        instructions.append(
            "Use the man in image 1 for his identity only, preserving his glasses, hair and beard"
        )
    if uploaded and not pose_from_reference:
        instructions.append(
            "Use image 2 for the requested scene details while keeping Sokolov's face from image 1"
            if sokolov
            else "Use the attached reference as the visual basis for the subject and details requested in the scene"
        )
    look = custom_style if style == "custom" else STYLES[style]
    # A candid snapshot with an exaggerated expression fights explicit poses.
    # Lowres still uses the selected compression on the returned pixels.
    if (pose or full_body or pose_from_reference) and style in ("photo", "lowres"):
        look = "Natural color photograph"
    if look:
        instructions.append("Visual style: " + look.rstrip(". "))
    if pose or full_body:
        instructions.append(
            "Keep all people fully clothed. No text, lettering, signage or watermark."
        )
        return ". ".join(instructions)
    instructions.append(
        "Show only the specified subjects and actions. No extra people or posed group portraits. "
        "Keep all people fully clothed. Leave clear space at the top and bottom. "
        "No text, lettering, signage or watermark."
    )
    return ". ".join(instructions)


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


def _fit_label(draw, text, font_file, width, max_height, *, inset=24):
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
            if lines and font.getlength(lines[-1] + " " + word) <= width - inset:
                lines[-1] += " " + word
            else:
                lines.append(word)
        label = "\n".join(lines)
        l, t, r, b = draw.multiline_textbbox((0, 0), label, **options)
        if r - l <= width and b - t <= max_height:
            best = ((l, t, r, b), label, options)
            low = size + 1
        else:
            high = size - 1
    return best


def _caption_space(image, width, height, max_height):
    # Inspect the top and bottom margins on an 8:1 thumbnail. Edges pick up
    # fine detail, tone variation also catches large flat shapes in cartoons.
    grey = image.convert("L").resize((SIDE // 8, SIDE // 8), Image.Resampling.BOX)
    tone = np.asarray(grey, dtype=np.float32)
    dy, dx = np.gradient(tone)
    edges = np.minimum(np.hypot(dx, dy) / 32, 1)
    best = None
    for scale in (1, 0.875, 0.75, 0.625, 0.5):
        w = round(width * scale)
        # A narrower column can accommodate another wrapped line.
        limit = min(max_height, height / scale)
        for h in (round(limit), round(limit * 0.82), round(limit * 0.66)):
            for y in (SIDE - 24 - h, 24):
                for x in ((SIDE - w) // 2, 24, SIDE - 24 - w):
                    region = np.s_[
                        y // 8 - 1 : (y + h) // 8 + 1,
                        x // 8 - 1 : (x + w) // 8 + 1,
                    ]
                    pixels = tone[region]
                    score = edges[region].mean() + pixels.std() / 255
                    if best is None and score < 0.02:
                        return x, y, w, h, pixels.mean() > 176
                    # Preserve large bottom-centred type unless moving or
                    # shrinking it buys noticeably more uninterrupted space.
                    score += 0.12 * (1 - w * h / (width * height))
                    score += 0.08 * (1 - scale)
                    score += 0.02 * (y == 24) + 0.03 * (x != (SIDE - w) // 2)
                    if best is None or score < best[0]:
                        best = (score, x, y, w, h, pixels.mean() > 176)
    return best[1:]


def _label(draw, text, top, font_file, *, max_height=SIDE * 0.285, background=None):
    layout = _fit_label(draw, text, font_file, SIDE - 48, max_height)
    if not layout:
        raise ValueError("Caption does not fit")
    center, dark = SIDE // 2, False
    if background is not None:
        l, t, r, b = layout[0]
        width, height = max(1, round(r - l)), max(1, round(b - t))
        x, y, w, h, bright = _caption_space(background, width, height, max_height)
        candidate = layout
        if w < width or h < height:
            candidate = _fit_label(draw, text, font_file, w, h, inset=8)
        # A long unbreakable word may only fit a corner in tiny type.
        if candidate and candidate[2]["font"].size >= min(32, layout[2]["font"].size):
            layout = candidate
            center, top, dark = x + w / 2, y == 24, bright
    (l, t, r, b), label, options = layout
    position = ((2 * center - r - l) // 2, 24 - t if top else SIDE - 24 - b)
    fill, outline = ("#121316", "white") if dark else ("white", "#121316")
    draw.multiline_text(position, label, fill=fill, stroke_fill=outline, **options)


@dataclass(frozen=True)
class Rendered:
    png: bytes
    background: bytes | None
    flux_prompt: str | None = field(default=None, repr=False, compare=False)


def _low_resolution(image, strength):
    # Reposting at two different sizes leaves overlapping JPEG blocks and
    # ringing around letters. Restore the canvas size with visible pixels.
    delta = DEFAULT_STRENGTH - strength
    side = 192 + round(delta * (4 if delta > 0 else 2.5))
    adjust = round(delta * (0.65 if delta > 0 else 0.2))
    for size, quality in ((side, 16 + adjust), (round(side * 4 / 3), 10 + adjust)):
        reduced = image.resize((size, size), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        reduced.save(buf, "JPEG", quality=quality, subsampling=2)
        with Image.open(buf, formats=["JPEG"]) as jpeg:
            image = jpeg.copy()
    return image.resize((SIDE, SIDE), Image.Resampling.NEAREST)


def _encoded(image, strength):
    if strength:
        image = _low_resolution(image, strength)
    image.info.clear()
    png_info = PngImagePlugin.PngInfo()
    png_info.add_text("Software", "Memdex / FLUX 3 Klein (AI-generated image)")
    out = io.BytesIO()
    image.save(out, "PNG", pnginfo=png_info, compress_level=3)
    return out.getvalue()


def compose(
    data,
    caption,
    screen,
    font_file,
    *,
    lowres=False,
    strength=DEFAULT_STRENGTH,
    full_body=False,
    flux_prompt=None,
):
    if not 0 < len(data) < 4 << 20:
        raise ValueError("Unexpected image length")
    with Image.open(io.BytesIO(data), formats=["PNG"]) as source:
        if source.size != (SIDE, SIDE) or source.mode != "RGB" or source.is_animated:
            raise ValueError("Unexpected FLUX result")
        image = source.copy()
    screen(image)
    parts = [line.strip() for line in caption.splitlines() if line.strip()]
    strength = strength if lowres else 0
    background = _encoded(image, strength) if parts else None
    label_options = {}
    if full_body and parts:
        # Preserve the full stance in the meme as well as the plain download.
        # Fit the square proportionally and extend its edges under the labels.
        bottom = 128
        top = bottom if len(parts) > 1 else 0
        pad = (top + bottom) // 2
        side = SIDE - top - bottom
        inset = image.resize((side, side), Image.Resampling.LANCZOS)
        image = Image.fromarray(
            np.pad(np.asarray(inset), ((top, bottom), (pad, pad), (0, 0)), mode="edge")
        )
        label_options["max_height"] = bottom - 36
    elif len(parts) == 1:
        label_options["background"] = image
    draw = ImageDraw.Draw(image)
    if len(parts) > 1:
        _label(draw, parts.pop(0), True, font_file, **label_options)
    if parts:
        _label(draw, " ".join(parts), False, font_file, **label_options)
    return Rendered(_encoded(image, strength), background, flux_prompt)


class CapacityTimeout(RuntimeError):
    """No worker accepted this request within the queue budget."""


class Flux:
    wait_seconds = 120
    poll_seconds = 2
    recovery_seconds = 1

    def __init__(self, socket, fallback=None, *, translate=False):
        self.translate = translate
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
        self.stopping = threading.Event()
        self.waiting = False
        self.check_lock = threading.Lock()
        self.active = None
        self.ever_ready = False
        self.until = 0

    def _choose(
        self, skip=None, *, images=0, idle_only=False, last_failed=None, timeout=6
    ):
        busy = None
        # A worker may keep reporting idle while rejecting POSTs. Give its
        # peer first refusal on the next poll, even after the initial failover.
        candidates = [c for c in self.clients if c is not skip]
        candidates.sort(key=lambda c: c is last_failed)
        # Fail over quickly, but give the last worker the rest of the health
        # check budget. A slow SSH link can still carry a successful render.
        started = time.monotonic()
        for index, client in enumerate(candidates):
            remaining = timeout - (time.monotonic() - started)
            if remaining <= 0:
                break
            limit = min(remaining, 2) if index + 1 < len(candidates) else remaining
            try:
                reply = client.get("/health", timeout=limit).raise_for_status().json()
                supported = reply.get("max_images", 0)
                if (
                    reply.get("size") == SIDE
                    and reply.get("available") is True
                    and (not images or (type(supported) is int and supported >= images))
                ):
                    # Busy workers are healthy but should lose to an idle peer.
                    if reply.get("busy") is not True:
                        return client
                    if busy is None:
                        busy = client
            except (httpx.HTTPError, ValueError, RuntimeError, AttributeError):
                continue
        return None if idle_only else busy

    def _preferred(self, *, retry_missing=False):
        # All polling tabs share one check, including the first failed sweep.
        with self.check_lock:
            started = time.monotonic()
            if started < self.until and not (retry_missing and self.active is None):
                return self.active
            was_ready = self.active is not None
            candidate = self._choose()
            # Confirm a brief disconnect without repeating slow health checks
            # or serving the last good status while the workers are unreachable.
            if (
                was_ready
                and candidate is None
                and time.monotonic() - started < 0.25
                and not self.stopping.wait(0.25)
            ):
                candidate = self._choose(timeout=0.25)
            lost = was_ready and candidate is None
            if lost:
                logging.getLogger(__name__).warning("FLUX unavailable")
            elif candidate is not None and not was_ready:
                self.ever_ready = True
                logging.getLogger(__name__).info("FLUX available")
            self.active = candidate
            self.until = time.monotonic() + (self.recovery_seconds if lost else 4)
            return self.active

    @property
    def available(self):
        return self._preferred() is not None

    def _route(self, image_count, *, retry_missing=False):
        if image_count:
            # An older worker can ignore extra fields. Require explicit support.
            return self._choose(images=image_count)
        if len(self.clients) == 1:
            return self.clients[0]
        return self._preferred(retry_missing=retry_missing)

    def _render(self, scene, images):
        body = {"prompt": scene}
        if images:
            body["images"] = [base64.b64encode(raw).decode("ascii") for raw in images]
        client = self._route(len(images))
        try:
            # A queued job may outlive the health check at admission. Only
            # the worker thread waits here, before submitting anything.
            if client is None and self.ever_ready:
                self.waiting = True
                if not self.stopping.wait(self.recovery_seconds):
                    client = self._route(len(images), retry_missing=True)
            if client is None:
                raise httpx.ConnectError("No FLUX worker available")
            # A 429 is emitted before the worker takes its render lock. A lost
            # response, read timeout or 503 may mean inference already ran.
            deadline = time.monotonic() + self.wait_seconds
            first_attempt = True
            while not self.stopping.is_set():
                if not first_attempt and time.monotonic() >= deadline:
                    break
                self.waiting = False
                try:
                    return client.post("/render", json=body).raise_for_status()
                except (
                    httpx.ConnectError,
                    httpx.ConnectTimeout,
                    httpx.HTTPStatusError,
                ) as exc:
                    if (
                        isinstance(exc, httpx.HTTPStatusError)
                        and exc.response.status_code != 429
                    ):
                        raise
                    self.until = 0
                if time.monotonic() >= deadline:
                    break
                # One immediate failover, then wait for a healthy
                # idle worker instead of replaying the POST in a tight loop.
                self.waiting = True
                if first_attempt:
                    first_attempt = False
                    peer = self._choose(skip=client, images=len(images), idle_only=True)
                    if peer is not None:
                        client = peer
                        continue
                last_failed = client
                while True:
                    remaining = deadline - time.monotonic()
                    if (
                        remaining <= 0
                        or self.stopping.wait(min(remaining, self.poll_seconds))
                        or time.monotonic() >= deadline
                    ):
                        raise CapacityTimeout
                    client = self._choose(
                        images=len(images), idle_only=True, last_failed=last_failed
                    )
                    if client is not None:
                        break
            raise CapacityTimeout
        finally:
            self.waiting = False

    def __call__(
        self,
        prompt,
        caption,
        style,
        *,
        custom_style="",
        lowres_strength=DEFAULT_STRENGTH,
        reference=None,
        topic="",
        pose="",
        pose_from_reference=False,
        prepared=None,
    ):
        validate_prompt(prompt, caption)
        validate_prompt(custom_style, topic)
        sokolov = generation_references.mentions_sokolov(prompt, caption, topic)
        pose = generation_references.validate_pose(
            pose, pose_from_reference, sokolov=sokolov, uploaded=bool(reference)
        )
        if pose:
            validate_prompt(pose, "")
        full_body = False
        if sokolov and not pose_from_reference:
            pose, full_body = generation_poses.directions(prompt, pose)
            if pose:
                validate_prompt(pose, "")
        images = []
        if sokolov:
            images.append(generation_references.face_portrait(full_body=full_body))
        if reference:
            with Image.open(io.BytesIO(reference), formats=["JPEG"]) as image:
                self.screen(image)
                if pose_from_reference:
                    guide = generation_references.standing_guide(image)
                    full_body = guide is not None
                    images.insert(0, guide or reference)
                else:
                    images.append(reference)
        if self.translate and not images:
            candidate = (
                prepared.result()
                if prepared is not None and prepared.prompt == prompt
                else generation_translation.translate(prompt)
            )
            if candidate != prompt:
                try:
                    validate_prompt(candidate, "")
                except ValueError:
                    pass  # The original was already screened.
                else:
                    prompt = candidate
        scene = build_scene(
            prompt,
            style,
            custom_style,
            sokolov=sokolov,
            uploaded=bool(reference),
            pose=pose,
            pose_from_reference=pose_from_reference,
            full_body=full_body,
        )
        try:
            response = self._render(scene, images)
        except httpx.HTTPError:
            self.until = 0
            raise
        return compose(
            response.content,
            caption,
            self.screen,
            self.font,
            lowres=style == "lowres",
            strength=lowres_strength,
            full_body=full_body,
            flux_prompt=scene,
        )

    def close(self):
        self.stopping.set()
        for client in self.clients:
            client.close()


def configured():
    socket = os.environ.get("MEMDEX_FLUX_SOCKET")
    if socket:
        try:
            return Flux(
                socket,
                os.environ.get("MEMDEX_FLUX_FALLBACK_SOCKET"),
                translate=os.environ.get("MEMDEX_FLUX_TRANSLATE", "1") == "1",
            )
        except (OSError, ValueError, ImportError) as exc:
            logging.getLogger(__name__).error("FLUX disabled (%s)", type(exc).__name__)
    return None
