"""LaMa inpainting and Cyrillic typesetting for the Memdex edit queue."""

import io
import os
import threading
from pathlib import Path
from queue import SimpleQueue

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageStat


def font_path():
    for path in (
        os.getenv("MEMDEX_FONT"),
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
    ):
        if path and Path(path).is_file():
            return path
    return None


def typeset(patch, text, font_file):
    """Fit whole words, choosing contrast from the reconstructed background."""
    grey = patch.convert("L")
    stats = ImageStat.Stat(grey)
    light = stats.median[0] >= 150
    fill, outline = ("black", "white") if light else ("white", "black")
    width, height = patch.size
    draw = ImageDraw.Draw(patch)
    best = None
    low, high = 1, min(1024, height * 2)
    while low <= high:
        size = (low + high) // 2
        font = ImageFont.truetype(font_file, size)
        stroke = max(1, round(size * 0.05)) if stats.stddev[0] > 28 else 0
        lines = []
        for word in text.split():
            if (
                lines
                and font.getlength(lines[-1] + " " + word) <= width * 0.95 - 2 * stroke
            ):
                lines[-1] += " " + word
            else:
                lines.append(word)
        label = "\n".join(lines)
        options = {
            "font": font,
            "spacing": round(size * 0.12),
            "align": "center",
            "stroke_width": stroke,
        }
        l, t, r, b = draw.multiline_textbbox((0, 0), label, **options)
        if r - l <= width * 0.96 and b - t <= height * 0.88:
            best = ((width - r - l) // 2, (height - b - t) // 2), label, options
            low = size + 1
        else:
            high = size - 1
    if best is None:
        raise ValueError("Text does not fit the selected area")
    xy, label, options = best
    draw.multiline_text(xy, label, fill=fill, stroke_fill=outline, **options)


def _count(name, default):
    value = int(os.getenv(name, str(default)))
    if not 1 <= value <= 8:
        raise ValueError(f"{name} must be between 1 and 8")
    return value


class SessionPool:
    """Lease an exclusive ONNX session per inference, including on CUDA."""

    def __init__(self, sessions):
        self._idle = SimpleQueue()
        for session in sessions:
            self._idle.put(session)
        if self._idle.empty():
            raise ValueError("LaMa needs at least one session")

    def run(self, outputs, inputs):
        # Concurrent Run on one CUDA session can cause cudaErrorIllegalAddress.
        session = self._idle.get()
        try:
            return session.run(outputs, inputs)
        finally:
            self._idle.put(session)


class Lama:
    name = "LaMa"

    def __init__(self):
        self.weights = Path(os.getenv("MEMDEX_LAMA", "models/lama/lama_fp32.onnx"))
        self.font = font_path()
        self.device = os.getenv("MEMDEX_LAMA_DEVICE", "cpu").lower()
        if self.device not in ("cpu", "cuda"):
            raise ValueError("MEMDEX_LAMA_DEVICE must be cpu or cuda")
        self.workers = _count("MEMDEX_LAMA_WORKERS", 1)
        self.gpus = _count("MEMDEX_LAMA_GPUS", 1) if self.device == "cuda" else 0
        if self.gpus and self.workers % self.gpus:
            raise ValueError(
                "MEMDEX_LAMA_WORKERS must be a multiple of MEMDEX_LAMA_GPUS"
            )
        default_threads = 1 if self.device == "cuda" else min(os.cpu_count() or 1, 4)
        self.threads = _count("MEMDEX_LAMA_THREADS", default_threads)
        self._pool = None
        self._init_lock = threading.Lock()

    @property
    def configured(self):
        return self.weights.is_file() and bool(self.font)

    @property
    def session(self):
        # The standalone editor initializes this at startup. Guard lazy callers too.
        with self._init_lock:
            if self._pool is None:
                # Interleave visible GPUs in the FIFO so short bursts spread out too.
                self._pool = SessionPool(
                    self._create_session(i % self.gpus if self.gpus else None)
                    for i in range(self.workers)
                )
            return self._pool

    def _create_session(self, device_id):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        if self.device == "cpu":
            return ort.InferenceSession(
                str(self.weights), options, providers=["CPUExecutionProvider"]
            )

        provider = "CUDAExecutionProvider"
        if provider not in ort.get_available_providers():
            raise RuntimeError("LaMa CUDA requires onnxruntime-gpu and CUDA libraries")
        session = ort.InferenceSession(
            str(self.weights),
            options,
            providers=[
                (
                    provider,
                    {"device_id": device_id, "cudnn_conv_algo_search": "HEURISTIC"},
                ),
                "CPUExecutionProvider",
            ],
        )
        if session.get_providers()[0] != provider:
            raise RuntimeError("LaMa could not initialize CUDAExecutionProvider")
        actual = session.get_provider_options()[provider].get("device_id")
        if str(actual) != str(device_id):
            raise RuntimeError(f"LaMa expected CUDA device {device_id}, got {actual}")
        # Retain CPU graph partitions, but never silently rerun the model on CPU.
        session.disable_fallback()
        # Initialize CUDA kernels on every session before accepting jobs.
        session.run(
            None,
            {
                "image": np.zeros((1, 3, 512, 512), dtype=np.float32),
                "mask": np.zeros((1, 1, 512, 512), dtype=np.float32),
            },
        )
        return session

    def restore(self, image, box):
        x, y, r, b = box
        # Keep a generous context around small captions. Extend edges outside the frame.
        side = min(max(image.size), max(128, 2 * max(r - x, b - y)))
        left = max(0, min((x + r - side) // 2, image.width - side))
        top = max(0, min((y + b - side) // 2, image.height - side))
        crop = image.crop(
            (left, top, min(left + side, image.width), min(top + side, image.height))
        )
        pixels = np.pad(
            np.asarray(crop),
            ((0, side - crop.height), (0, side - crop.width), (0, 0)),
            mode="edge",
        )
        square = Image.fromarray(pixels).resize((512, 512), Image.Resampling.LANCZOS)
        local = (x - left, y - top, r - left, b - top)
        mask = Image.new("L", (side, side))
        mask.paste(255, local)
        mask = mask.resize((512, 512), Image.Resampling.BOX)
        restored = self.inpaint(square, mask)
        return restored.resize((side, side), Image.Resampling.LANCZOS).crop(local)

    def inpaint(self, square, mask):
        """Restore one normalized 512 x 512 tile, before drawing the new text."""
        (output,) = self.session.run(
            None,
            {
                "image": np.asarray(square, dtype=np.float32).transpose(2, 0, 1)[None]
                / 255,
                "mask": (np.asarray(mask) > 0).astype(np.float32)[None, None],
            },
        )
        rgb = output[0].transpose(1, 2, 0).clip(0, 255).round().astype(np.uint8)
        return Image.fromarray(rgb)

    def __call__(self, path, edit):
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        w, h = image.size
        box = (
            int(edit.left * w),
            int(edit.top * h),
            round(edit.right * w),
            round(edit.bottom * h),
        )
        patch = self.restore(image, box)
        typeset(patch, edit.text, self.font)
        image.paste(patch, box)
        output = io.BytesIO()
        # A lower lossless compression level frees the worker for the next edit sooner.
        image.save(output, "PNG", compress_level=3)
        return output.getvalue()
