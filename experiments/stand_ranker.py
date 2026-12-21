"""Listwise Chopper adapter for the isolated hybrid-search stand."""

import hashlib
import sys
from pathlib import Path

import numpy as np

from experiments import validation5000_chopper as benchmark
from src.fusion import HybridIndex, refine
from src.rerank import document


class _CudaChopper(benchmark.Chopper):
    """Keep the benchmark scorer and load the encoder directly in the target dtype."""

    def __init__(self, device, dtype):
        # The frozen benchmark loader hardcodes BF16 for CUDA. Keep its file
        # checks here too, before loading the same weights in FP16 on Turing.
        root = benchmark.MODEL.resolve()
        for name, digest in (
            ("encoder/model.safetensors", benchmark.WEIGHTS),
            ("encoder/tokenizer.json", benchmark.TOKENIZER),
            ("heads.safetensors", benchmark.HEADS),
        ):
            with (root / "mmbert-base" / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise RuntimeError(f"Unexpected {name} checksum")

        libs = str(Path(".chopper-libs").resolve())
        if libs not in sys.path:
            sys.path.insert(0, libs)
        import chopper_rag

        if chopper_rag.__version__ != "0.1.12":
            raise RuntimeError("Expected chopper-rag 0.1.12")
        self.engine = chopper_rag.Chopper.from_pretrained(
            repo=str(root),
            variant="base",
            device=device,
            dtype=dtype,
            window_chars=None,
        )


def make_chopper(device="cuda"):
    """Use native BF16 on Ampere or newer, FP16 on Turing and FP32 on CPU."""
    import torch

    target = torch.device(device)
    if target.type == "cpu":
        return benchmark.Chopper(device="cpu")
    if target.type != "cuda":
        raise ValueError("Chopper stand supports CPU and CUDA")
    major, _ = torch.cuda.get_device_capability(target)
    dtype = torch.bfloat16 if major >= 8 else torch.float16
    return _CudaChopper(str(target), dtype)


class StandHybrid(HybridIndex):
    """Rerank the same prefix as Edge, scoring all documents in one call."""

    def rerank(self, q, ids, scores, edge, records):
        depth = self.spec["depth"]
        if depth != 20:
            raise ValueError("Chopper requires a depth of 20")
        if len(ids) < depth:
            # A narrow emotion filter can leave fewer than 20 candidates.
            # Padding a listwise model would change all relevance scores.
            return ids
        docs = [document(records[key]) for key in ids[:depth]]
        logits = np.asarray(edge.score(q, docs), dtype=np.float32)
        if logits.shape != (depth,) or not np.isfinite(logits).all():
            raise ValueError("Invalid Chopper passage scores")
        order = refine(
            scores, logits, depth, self.spec["alpha"], self.spec["keep_first"]
        )
        return [ids[i] for i in order] + ids[depth:]
