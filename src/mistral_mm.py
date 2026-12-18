"""Local Clipstral adapter. Reviewed source and reproducible setup in experiments/mistral_mm.md."""

import hashlib
import json
import sys
import tempfile
from functools import lru_cache
from importlib import import_module
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "models/Mistral-Multimodal-Embed-1B"
REVISION = "bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff"
WEIGHT_SHA = "e1ce98fbbe92b6110f5ce54a6e3dcc80d045f0b85409c63fae2358eb36e00641"
REVIEWED = {
    "configuration_mistral_contrastive.py": "1e66800303b96941504458cb4704c9e658d7d9439795ae58810c538206d4b5b5",
    "modeling_mistral_contrastive.py": "bfffb4d59837780fb2ba188c673549ba1bffa16d583c9e9a8692fd2d233457fe",
    "config.json": "f8306d1cbdb96398bb60968cc9077f50b6b398c1a3d8c4812493248249b6fe65",
    "tokenizer.json": "4cf03ba7a9f5527b5fb6f948b14d683a17a12e152ff9c7195aef3964b2e98471",
    "tokenizer_config.json": "a55e663ce45dd79e88cf0360c67d6c37735851b3b77b9cb149ee22615e80a98a",
    "special_tokens_map.json": "519458cfd4f17687d907ac4b50d8e2fc7aef5dd3b8e92ff340988b96539264af",
}
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


@lru_cache(maxsize=1)
def _reviewed():
    """Only import the two audited Python modules, never a remote loader or local .pyc."""
    tmp = tempfile.TemporaryDirectory(prefix="memdex-clipstral-")
    package = "_clipstral_" + REVISION[:12] + "_" + Path(tmp.name).name.split("-")[-1]
    folder = Path(tmp.name, package)
    token_dir = folder / "tokenizer"
    token_dir.mkdir(parents=True)
    for name, digest in REVIEWED.items():
        data = (FOLDER / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unverified Clipstral file {name}")
        target = folder if name.endswith(".py") or name == "config.json" else token_dir
        (target / name).write_bytes(data)
    (folder / "__init__.py").touch()
    sys.path.insert(0, tmp.name)
    try:
        model = import_module(package + ".modeling_mistral_contrastive")
    finally:
        sys.path.remove(tmp.name)
    return tmp, folder, model


def _tokenizer(folder):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        folder / "tokenizer", local_files_only=True, trust_remote_code=False
    )
    if tokenizer.padding_side != "right" or tokenizer.eos_token_id != 2:
        raise ValueError("Expected right padding and Clipstral EOS token")
    return tokenizer


def _load(module, config, weights, device, dtype):
    import torch
    from safetensors.torch import load_file

    # Allocate parameters only once. No alternative checkpoint formats are consulted.
    with torch.device("meta"):
        model = module.MistralContrastiveModel(module.MistralContrastiveConfig(**config))
    model.load_state_dict(load_file(weights, device="cpu"), strict=True, assign=True)
    return model.eval().to(device=device, dtype=dtype)


@lru_cache(maxsize=1)
def _opencv():
    location = str(ROOT / ".venv/mistral-libs")
    sys.path.insert(0, location)
    try:
        import cv2
    finally:
        sys.path.remove(location)
    if cv2.__version__ != "5.1.0":
        raise RuntimeError("Expected opencv-python-headless==5.1.0.95")
    return cv2


def _pixels(image):
    """The official keep_ratio at 448 px, including float conversion before INTER_AREA."""
    import torch

    if not isinstance(image, Image.Image):
        with Image.open(image) as opened:
            return _pixels(opened)
    cv2 = _opencv()
    values = np.array(image.convert("RGB"), dtype=np.uint8)
    width, height = image.size
    scale = 448 / max(width, height)
    size = tuple(28 * ((max(round(length * scale), 1) + 27) // 28) for length in (width, height))
    rgb = torch.from_numpy(values).float().div_(255).numpy()
    resized = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(resized).permute(2, 0, 1).contiguous()
    return t.sub_(t.new_tensor(MEAN)[:, None, None]).div_(t.new_tensor(STD)[:, None, None])


class MistralEncoder:
    name = "mistral"
    dimension = 1024

    def __init__(self):
        import torch

        weights = FOLDER / "model.safetensors"
        if not weights.is_file() or weights.stat().st_size != 2_483_290_508:
            raise FileNotFoundError(f"Incomplete Clipstral weights at {weights}")
        with weights.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHT_SHA:
                raise ValueError("Clipstral weight checksum mismatch")
        _, folder, module = _reviewed()
        self.tokenizer = _tokenizer(folder)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        config = json.loads((folder / "config.json").read_text())
        self.model = _load(module, config, weights, self.device, self.dtype)

    def _text(self, batch):
        tok = self.tokenizer(
            batch, padding=True, truncation=True, max_length=256, return_tensors="pt"
        )
        return self.model.get_text_features(
            tok.input_ids.to(self.device), tok.attention_mask.to(self.device)
        )

    def _images(self, batch):
        values = [_pixels(im).to(device=self.device, dtype=self.dtype) for im in batch]
        return self.model.get_image_features(values)

    def _encode(self, items, batch, forward):
        import torch

        if batch < 1:
            raise ValueError("Batch size must be positive")
        result = np.empty((len(items), self.dimension), dtype=np.float32)
        start = 0
        with torch.inference_mode():
            while start < len(items):
                block = items[start : start + batch]
                try:
                    features = forward(block).float().cpu().numpy()
                except torch.cuda.OutOfMemoryError:
                    if batch == 1 or self.device != "cuda":
                        raise
                    batch //= 2
                    torch.cuda.empty_cache()
                    continue
                if features.shape != (len(block), self.dimension) or not np.allclose(
                    np.linalg.norm(features, axis=1), 1, atol=2e-6
                ):
                    raise ValueError("Invalid Clipstral embeddings")
                result[start : start + len(block)] = features
                start += len(block)
        return result

    def encode(self, texts, query=False, batch=8):
        """Both query and OCR use unprefixed strings and the same EOS pooling."""
        inputs = [texts] if isinstance(texts, str) else list(texts)
        if any(not t.strip() for t in inputs):
            raise ValueError("Exclude blank text before indexing OCR")
        return self._encode(inputs, batch, self._text)

    def encode_images(self, paths, batch=4):
        inputs = [paths] if isinstance(paths, (str, Path, Image.Image)) else list(paths)
        return self._encode(inputs, batch, self._images)
