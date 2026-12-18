"""Memdex text, image and joint representations from Qwen3-VL-Embedding-2B.

See experiments/qwen_embed.md. No Python module from the checkpoint is imported.
"""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "models/Qwen3-VL-Embedding-2B"
REVISION = "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda"
MODEL_SHA = "c73fa9caeddeb3ff831d46c085a7a5708343248ca777e90f2d486964464509c1"
INSTRUCTION = "Represent the user's input."
TEXT_LIMIT = 256
MIN_PIXELS = 4096
MAX_PIXELS = 512**2


def _verify_files(weights=True):
    """Pin inputs to the same HF snapshot as experiments/evidence/qv_weights.py."""
    manifest = json.loads((ROOT / "experiments/evidence/qv.json").read_text())
    if manifest["sha"] != REVISION or manifest["id"] != "Qwen/Qwen3-VL-Embedding-2B":
        raise RuntimeError("Unexpected Qwen embedding revision")
    needed = {
        "config.json",
        "chat_template.jinja",
        "preprocessor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "added_tokens.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
    }
    if weights:
        needed.add("model.safetensors")
    index = {x["rfilename"]: x for x in manifest["siblings"]}
    for name in sorted(needed):
        item, path = index[name], FOLDER / name
        if not path.is_file() or path.stat().st_size != item["size"]:
            raise FileNotFoundError(f"Incomplete or missing Qwen file: {path}")
        if "lfs" in item:
            digest = MODEL_SHA if name == "model.safetensors" else item["lfs"]["sha256"]
            with path.open("rb") as source:
                match = hashlib.file_digest(source, "sha256").hexdigest() == digest
        else:
            data = path.read_bytes()
            match = (
                hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
                == item["blobId"]
            )
        if not match:
            raise ValueError(f"Qwen file checksum mismatch: {path}")


def _processor():
    from transformers import AutoTokenizer, Qwen2VLImageProcessorPil, Qwen3VLProcessor
    from transformers.video_processing_utils import VideoProcessorMixin

    # Transformers 5.27 looks up a video class even in image-only applications.
    # Resolve its base class directly to avoid importing the optional torchvision backend.
    class ImageTextProcessor(Qwen3VLProcessor):
        @classmethod
        def get_possibly_dynamic_module(cls, name):
            if name == "VideoProcessorMixin":
                return VideoProcessorMixin
            return super().get_possibly_dynamic_module(name)

    tokenizer = AutoTokenizer.from_pretrained(
        FOLDER, local_files_only=True, trust_remote_code=False, padding_side="right"
    )
    images = Qwen2VLImageProcessorPil.from_pretrained(FOLDER, local_files_only=True)
    return ImageTextProcessor(
        image_processor=images,
        tokenizer=tokenizer,
        video_processor=VideoProcessorMixin(),
        chat_template=(FOLDER / "chat_template.jinja").read_text(),
    )


def _rgb(source):
    """Load a single local image, respecting its EXIF display orientation."""
    if isinstance(source, (str, os.PathLike)):
        with Image.open(source) as image:
            return _rgb(image)
    if isinstance(source, np.ndarray):
        source = Image.fromarray(source)
    if not isinstance(source, Image.Image):
        raise TypeError("Expected a local image path, PIL image or RGB array")
    image = ImageOps.exif_transpose(source)
    if image.has_transparency_data:
        rgba = image.convert("RGBA")
        rgb = Image.new("RGB", rgba.size, "white")
        rgb.paste(rgba, mask=rgba.getchannel("A"))
        return rgb
    return image.convert("RGB")


def _image(source, max_pixels):
    image = _rgb(source)
    if max(image.size) / min(image.size) > min(200, max_pixels // 1024):
        # A visual token covers 32 x 32 pixels. Qwen's resize rejects ratios
        # above 200:1. Keep the entire strip and center it on a white margin.
        bound = 32 * min(200, max_pixels // 1024)
        image.thumbnail((bound, bound), Image.Resampling.BICUBIC)
        target = tuple(max(32, edge) for edge in image.size)
        canvas = Image.new("RGB", target, "white")
        canvas.paste(
            image, ((target[0] - image.width) // 2, (target[1] - image.height) // 2)
        )
        return canvas
    return image


def _load_model(path, device):
    import torch
    from transformers import Qwen3VLModel

    dtype = torch.float32
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model, info = Qwen3VLModel.from_pretrained(
        path,
        dtype=dtype,
        local_files_only=True,
        use_safetensors=True,
        output_loading_info=True,
        attn_implementation="sdpa",
    )
    if any(
        info.get(k)
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise RuntimeError(f"Incomplete Qwen embedding model load: {str(info)[:800]}")
    return model.eval().to(device)


class QwenEncoder:
    name = "qv"
    dimension = 2048

    def __init__(self):
        import torch

        _verify_files()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = _processor()
        self.tokenizer = self.processor.tokenizer
        self.model = _load_model(FOLDER, self.device)
        if self.model.config.text_config.hidden_size != self.dimension:
            raise RuntimeError("Unexpected Qwen embedding dimension")

    def _prompts(self, texts, with_images):
        # Encode user content as data, even if a meme quotes a Qwen control token.
        texts = [s.replace("<|", "<\u200b|") for s in texts]
        offsets = self.tokenizer(
            texts,
            add_special_tokens=False,
            return_offsets_mapping=True,
            return_attention_mask=False,
        )["offset_mapping"]
        conversations = []
        for text, spans in zip(texts, offsets, strict=True):
            if len(spans) > TEXT_LIMIT:
                # Cut at a character boundary, before adding image tokens and the assistant trailer.
                text = text[: spans[TEXT_LIMIT][0]]
            content = [{"type": "image"}] if with_images else []
            if text:
                content.append({"type": "text", "text": text})
            conversations.append(
                [
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": INSTRUCTION}],
                    },
                    {"role": "user", "content": content},
                ]
            )
        return self.processor.apply_chat_template(
            conversations, tokenize=False, add_generation_prompt=True
        )

    def _inputs(self, texts, paths=None, max_pixels=MAX_PIXELS):
        rendered = self._prompts(texts, with_images=paths is not None)
        kwargs = {}
        if paths is not None:
            images = [_image(p, max_pixels) for p in paths]
            kwargs["images"] = images
            kwargs["images_kwargs"] = {
                "size": {"shortest_edge": MIN_PIXELS, "longest_edge": max_pixels}
            }
        return self.processor(
            text=rendered, padding=True, return_tensors="pt", **kwargs
        )

    def _batch(self, texts, paths, max_pixels):
        import torch

        with torch.inference_mode():
            inputs = self._inputs(texts, paths, max_pixels).to(self.device)
            hidden = self.model(
                **inputs, return_dict=True, use_cache=False
            ).last_hidden_state
            mask = inputs["attention_mask"]
            col = mask.shape[1] - 1 - mask.flip(1).argmax(dim=1)
            rows = torch.arange(len(texts), device=hidden.device)
            pooled = hidden[rows, col].float()
            result = torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy()
        if result.shape != (len(texts), self.dimension) or not np.allclose(
            np.linalg.norm(result, axis=1), 1.0, atol=1e-5
        ):
            raise ValueError("Invalid Qwen embedding shape or norm")
        return result

    def _encode(self, texts, paths, batch, max_pixels):
        import torch

        if batch < 1:
            raise ValueError("batch must be positive")
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        out = []
        start = 0
        while start < len(texts):
            size = min(batch, len(texts) - start)
            block = slice(start, start + size)
            try:
                result = self._batch(
                    texts[block], None if paths is None else paths[block], max_pixels
                )
            except torch.cuda.OutOfMemoryError:
                if size == 1 or self.device != "cuda":
                    raise
                batch = size // 2
                warnings.warn(f"Retrying Qwen embeddings with batch size {batch}")
            else:
                out.append(result)
                start += size
                continue
            torch.cuda.empty_cache()
        return np.concatenate(out)

    def encode(self, texts, query=False, batch=32):
        """The published default instruction is identical for queries and passages."""
        texts = [texts] if isinstance(texts, str) else list(texts)
        if any(not isinstance(s, str) or not s.strip() for s in texts):
            raise ValueError("Omit empty text from the text index")
        return self._encode(texts, None, batch, MAX_PIXELS)

    def encode_images(self, paths, texts=None, batch=4, max_pixels=MAX_PIXELS):
        """One vector per image. Absent or blank text selects the image-only prompt."""
        if isinstance(paths, (str, os.PathLike, Image.Image, np.ndarray)):
            paths = [paths]
        else:
            paths = list(paths)
        if texts is None:
            texts = [""] * len(paths)
        elif isinstance(texts, str):
            texts = [texts]
        else:
            texts = list(texts)
        if len(texts) != len(paths):
            raise ValueError("Each image needs one corresponding text or None")
        if max_pixels < MIN_PIXELS:
            raise ValueError(f"max_pixels must be at least {MIN_PIXELS}")
        texts = [s if s is not None and s.strip() else "" for s in texts]
        return self._encode(texts, paths, batch, max_pixels)
