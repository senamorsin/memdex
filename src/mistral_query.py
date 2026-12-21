"""Mistral query tower for serving the precomputed multimodal index."""

import hashlib
import json

from src.mistral_mm import FOLDER, WEIGHT_SHA, MistralEncoder, _reviewed, _tokenizer


class MistralQueryEncoder(MistralEncoder):
    """Keep only Clipstral's text parameters. Reuse its tokenization and batch checks."""

    name = "mistral"

    def __init__(self, device=None):
        import torch
        from safetensors import safe_open

        weights = FOLDER / "model.safetensors"
        with weights.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != WEIGHT_SHA:
                raise ValueError("Clipstral weight checksum mismatch")
        _, folder, module = _reviewed()
        self.tokenizer = _tokenizer(folder)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float32
        if torch.device(self.device).type == "cuda":
            major, _ = torch.cuda.get_device_capability(self.device)
            self.dtype = torch.bfloat16 if major >= 8 else torch.float16
        config = json.loads((folder / "config.json").read_text())
        with torch.device("meta"):
            self.model = module.MistralContrastiveTextModel(
                module.MistralContrastiveConfig(**config)
            )
        prefix = "text_model."
        with safe_open(weights, framework="pt", device="cpu") as checkpoint:
            state = {
                key.removeprefix(prefix): checkpoint.get_tensor(key)
                for key in checkpoint.offset_keys()
                if key.startswith(prefix)
            }
            self.model.load_state_dict(state, strict=True, assign=True)
        self.model.eval().to(device=self.device, dtype=self.dtype)

    def _text(self, batch):
        tok = self.tokenizer(
            batch, padding=True, truncation=True, max_length=256, return_tensors="pt"
        )
        return self.model(
            tok.input_ids.to(self.device), tok.attention_mask.to(self.device)
        )

    def encode_images(self, paths, batch=4):
        raise NotImplementedError("Use MistralEncoder for offline image indexing")
