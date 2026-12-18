"""Local iMiW/Giga-Embeddings-instruct-4bit-nf4 adapter for Memdex.

The checkpoint uses its own Gigar model code. Load the reviewed bytes only,
without Transformers' remote module loader. See experiments/nf4.md.
"""

import hashlib
import json
import os
import sys
import tempfile
import warnings
from functools import lru_cache
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "models/Giga-Embeddings-instruct-4bit-nf4"
LIBS = ROOT / ".nf4-libs"
REVISION = "5293b92a33f94e5ee52707af4b37e5b7fb13b835"
WEIGHT_SHA = "4fde33de39f7749887f5487b85af2672683bf875d68b40c46039b1ac435691e2"
REVIEWED = {
    "configuration_gigarembed.py": "0b34786d1c8ee25c2df02d427657a89b2bfad4c4cf8f4858f2007bb223668962",
    "modeling_gigarembed.py": "823a719bae64cc7d032e24592f6ccca417a9fed2d672dbc670a4487ed9897e46",
    "config.json": "63eec367c72db19c1b4232e0ba9d26808b020e897ce373b27b124527aabce97e",
    "tokenizer.json": "0ec0a1cffcc9192f5ee3d7b273673a062918055238bda3d23cfb6d2512e947ff",
    "tokenizer_config.json": "a903febd7a49167f53e7e30abd4be00c407b24ea2e0afd241c3472105708048c",
    "special_tokens_map.json": "7df9ebc543a0f1a8ac54fd979387f97e324f99c8339da718243fd58889ee8060",
}
INSTRUCTION = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "


def _setup():
    if not LIBS.is_dir():
        raise RuntimeError("Run bash experiments/nf4.sh before loading NF4")
    headers = LIBS / "headers/usr/include"
    if (headers / "python3.12/Python.h").exists():
        extra = [str(headers / "python3.12"), str(headers)]
        if os.environ.get("CPATH"):
            extra.append(os.environ["CPATH"])
        os.environ["CPATH"] = os.pathsep.join(extra)
    if str(LIBS) not in sys.path:
        sys.path.insert(0, str(LIBS))
    for module, expected in (
        ("transformers", "4.57.6"),
        ("tokenizers", "0.22.2"),
        ("huggingface_hub", "0.36.2"),
        ("bitsandbytes", "0.51.0"),
    ):
        loaded = sys.modules.get(module)
        if (
            version(module) != expected
            or getattr(loaded, "__version__", expected) != expected
        ):
            raise RuntimeError(
                f"Expected {module} {expected}. Start a fresh process with PYTHONPATH=.nf4-libs"
            )
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


@lru_cache(maxsize=1)
def _reviewed():
    """Private package excludes local pickle files, extra Python modules and stale pyc."""
    _setup()
    tmp = tempfile.TemporaryDirectory(prefix="memdex-nf4-")
    package = "_memdex_giga_" + REVISION[:12]
    path = Path(tmp.name, package)
    path.mkdir()
    for name, digest in REVIEWED.items():
        data = (FOLDER / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unreviewed NF4 file {name}")
        (path / name).write_bytes(data)
    (path / "__init__.py").touch()
    sys.path.insert(0, tmp.name)
    try:
        model = import_module(package + ".modeling_gigarembed")
    finally:
        sys.path.remove(tmp.name)
    # Keep the private package alive for the lifetime of the loaded class.
    return tmp, path, model


def _config(path):
    cfg = json.loads((path / "config.json").read_text())
    # The wrapper instantiates a second tokenizer from this path in __init__.
    cfg["text_config"]["_name_or_path"] = str(path)
    return cfg


def _weights():
    file = FOLDER / "model.safetensors"
    if not file.is_file() or file.stat().st_size != 2_172_114_460:
        raise FileNotFoundError(f"Incomplete Giga NF4 checkpoint at {file}")
    with file.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHT_SHA:
            raise ValueError("Giga NF4 weight checksum mismatch")
    return file


class NF4Encoder:
    name = "nf4"
    device = "cuda"
    dimension = 2048

    def __init__(self):
        weights = _weights()
        _, path, giga = _reviewed()
        import bitsandbytes as bnb
        import torch

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Giga NF4 requires a CUDA device with BF16 support")
        target = path / weights.name
        if not target.exists():
            target.symlink_to(weights)
        cfg = giga.GigarEmbedConfig(**_config(path))
        self.model, info = giga.GigarEmbedModel.from_pretrained(
            path,
            config=cfg,
            use_safetensors=True,
            local_files_only=True,
            device_map={"": torch.cuda.current_device()},
            dtype=torch.bfloat16,
            output_loading_info=True,
        )
        if any(
            info.get(k)
            for k in (
                "missing_keys",
                "mismatched_keys",
                "unexpected_keys",
                "error_msgs",
            )
        ):
            raise RuntimeError(f"Incomplete Giga NF4 model load: {str(info)[:800]}")
        layers = [m for m in self.model.modules() if isinstance(m, bnb.nn.Linear4bit)]
        if len(layers) != 330 or any(
            m.weight.quant_state.quant_type != "nf4" for m in layers
        ):
            raise RuntimeError(
                "Expected 330 NF4 projections from the pinned checkpoint"
            )
        self.model.eval()
        self.tokenizer = self.model.tokenizer
        self.max_batch = 32

    def _batch(self, texts):
        import torch

        tokens = self.tokenizer(
            texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
        )
        with torch.inference_mode():
            vec = self.model(**tokens.to(self.device), return_embeddings=True).float()
            result = torch.nn.functional.normalize(vec, dim=1).cpu().numpy()
        if result.shape != (len(texts), self.dimension) or not np.allclose(
            np.linalg.norm(result, axis=1), 1.0, atol=1e-5
        ):
            raise ValueError("Invalid Giga embedding shape or norm")
        return result

    def encode(self, texts, query=False, batch=32):
        import torch

        if batch < 1 or any(not t.strip() for t in texts):
            raise ValueError("Expected a positive batch size and non-blank input")
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        prefix = INSTRUCTION if query else ""
        out = []
        start = 0
        while start < len(texts):
            size = min(self.max_batch, batch, len(texts) - start)
            try:
                encoded = self._batch([prefix + t for t in texts[start : start + size]])
            except torch.cuda.OutOfMemoryError:
                if size == 1:
                    raise
                self.max_batch = size // 2
                warnings.warn(f"Retrying Giga NF4 with batches of {self.max_batch}")
            else:
                out.append(encoded)
                start += size
                continue
            torch.cuda.empty_cache()
        return np.concatenate(out)
