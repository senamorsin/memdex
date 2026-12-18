"""Query-only CPU worker for the same Giga NF4 checkpoint as src.nf4.

Run in a separate process with CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4.
The 330 nested NF4 projections are unpacked only once, directly into CPU BF16.
"""

import os

from src.nf4 import NF4Encoder, _config, _reviewed, _weights

_STATS = (
    "absmax",
    "quant_map",
    "nested_absmax",
    "nested_quant_map",
    "quant_state.bitsandbytes__nf4",
)


def _unpack(weights, model):
    import torch
    from bitsandbytes.functional import QuantState, dequantize_4bit
    from safetensors import safe_open

    # Read a projection at a time, keeping neither packed pages nor an FP32 model.
    count = 0
    with safe_open(weights, framework="pt", device="cpu", backend="pread") as source:
        remaining = set(source.keys())

        def read(key):
            remaining.remove(key)
            return source.get_tensor(key)

        for key, parameter in list(model.named_parameters()):
            module, _, field = key.rpartition(".")
            layer = model.get_submodule(module)
            value = read(key)
            if isinstance(layer, torch.nn.Linear) and field == "weight":
                stats = {suffix: read(f"{key}.{suffix}") for suffix in _STATS}
                state = QuantState.from_dict(stats, device=torch.device("cpu"))
                if state.quant_type != "nf4" or not state.nested or state.shape != parameter.shape:
                    raise ValueError(f"Unexpected NF4 statistics for {key}")
                # The GPU gemm_4bit fallback unpacks to the activation dtype,
                # irrespective of the FP16 source dtype in the NF4 metadata.
                state.dtype = torch.bfloat16
                value = dequantize_4bit(value, state)
                count += 1
            if value.shape != parameter.shape or not value.is_floating_point():
                raise ValueError(f"Unexpected tensor for {key}")
            value = value.to(torch.bfloat16)
            setattr(layer, field, torch.nn.Parameter(value, requires_grad=False))
        if remaining or count != 330:
            raise ValueError(f"Incomplete Giga CPU load: {count} projections, {len(remaining)} extras")


def _cache_latents(model):
    """Giga projects the same 512 learned latents to keys/values for every query."""
    import torch

    block = model.latent_attention_model
    cross = block.cross_attend_blocks[0]

    class FixedKV(torch.nn.Module):
        def forward(self, context):
            return self.kv.expand(context.size(0), -1, -1)

    with torch.inference_mode():
        cached = FixedKV()
        cached.register_buffer("kv", cross.to_kv(block.latents.repeat(1, 1, 1)), persistent=False)
        cross.to_kv = cached


class NF4CPUQueryEncoder(NF4Encoder):
    """Same tokenizer, instruction, 256-token limit, latent pooling and L2 as NF4Encoder."""

    device = "cpu"

    def __init__(self):
        # The reviewed model contains a CUDA autocast context. In this dedicated
        # CPU worker, disable CUDA visibility before importing torch or bitsandbytes.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        weights = _weights()
        _, path, giga = _reviewed()
        from accelerate import init_empty_weights

        config = _config(path)
        # Standard nn.Linear layers hold the unpacked weights. RoPE buffers stay on CPU.
        config.pop("quantization_config")
        with init_empty_weights(include_buffers=False):
            self.model = giga.GigarEmbedModel(giga.GigarEmbedConfig(**config))
        _unpack(weights, self.model)
        _cache_latents(self.model)
        self.model.eval()
        self.tokenizer = self.model.tokenizer
        self.max_batch = 1

    def encode(self, texts, query=True, batch=1):
        if not query:
            raise ValueError("This worker only encodes search queries")
        return super().encode(texts, query=True, batch=batch)


if __name__ == "__main__":
    import resource
    import sys
    import time

    import numpy as np

    started = time.perf_counter()
    encoder = NF4CPUQueryEncoder()
    print(f"Load: {time.perf_counter() - started:.2f} s", flush=True)
    for text in sys.argv[1:] or ["сонный кот перед работой", "когда снова понедельник"]:
        started = time.perf_counter()
        vec = encoder.encode([text], query=True)
        ms = (time.perf_counter() - started) * 1000
        print(f"{ms:.2f} ms  {vec.shape} {vec.dtype}  L2={np.linalg.norm(vec):.8f}", flush=True)
    print(f"Peak RSS: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MiB")
