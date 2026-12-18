#!/usr/bin/env bash
# Install Giga NF4's Python libraries outside the project environment, reusing its CUDA torch.
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CONCURRENT_DOWNLOADS=1
uv pip install --python .venv/bin/python --target .nf4-libs --no-deps \
    transformers==4.57.6 tokenizers==0.22.2 huggingface-hub==0.36.2 \
    accelerate==1.16.0 bitsandbytes==0.51.0 einops==0.8.2 psutil==7.2.2
# This check is entirely offline. It runs before the 2.17 GB checkpoint is available.
if [[ "${1:-}" == --check ]]; then
    CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false \
        HF_HUB_OFFLINE=1 .venv/bin/python -B - <<'PY'
from src import nf4
import json
import numpy as np

_, path, giga = nf4._reviewed()
import accelerate
import bitsandbytes as bnb
import torch
from safetensors.torch import save_file
assert not torch.cuda.is_available()
base = nf4._config(path)
with accelerate.init_empty_weights():
    full = giga.GigarEmbedModel(giga.GigarEmbedConfig(**base))
params = dict(full.named_parameters())
assert len(params) == 513 and sum(p.numel() for p in params.values()) == 3_449_624_576
linear = {name + '.weight' for name, layer in full.named_modules() if isinstance(layer, torch.nn.Linear)}
assert len(linear) == 330
print("Meta model OK, 513 tensors and 330 linear projections")
# Inspect only the bounded JSON header. No tensor values are read or loaded from the download.
source = nf4.FOLDER / 'model.safetensors'
if not source.exists():
    source = source.with_suffix('.safetensors.part')
if source.exists() and source.stat().st_size >= 258_320:
    with source.open('rb') as f:
        assert int.from_bytes(f.read(8), 'little') == 258_312
        header = json.loads(f.read(258_312))
    packed = {k.removesuffix('.quant_state.bitsandbytes__nf4') for k in header if k.endswith('.quant_state.bitsandbytes__nf4')}
    assert linear == packed
    for name, p in params.items():
        if name in packed:
            assert header[name]['dtype'] == 'U8' and np.prod(header[name]['shape']) * 2 == p.numel()
        else:
            assert header[name]['shape'] == list(p.shape)
    print("Checkpoint header matches the model")

# Small random CPU model checks pooling, padding, quantization and loading, not retrieval quality.
torch.manual_seed(20261217)
tiny = nf4._config(path)
quant = tiny.pop('quantization_config')
tiny['hidden_size'] = 128
tiny['latent_attention_config'].update(hidden_dim=128, latent_dim=128, cross_dim_head=64,
    num_cross_heads=2, num_latents_value=8, mult=2)
mla = dict(kv_lora_rank=64, qk_nope_head_dim=32, qk_rope_head_dim=32, v_head_dim=64)
tiny['text_config'].update(hidden_size=128, intermediate_size=256, num_hidden_layers=1,
    num_attention_heads=2, num_key_value_heads=2, head_dim=32, init_device='cpu', **mla)
tiny['text_config']['mla_config'].update(mla)
stub = nf4.NF4Encoder.__new__(nf4.NF4Encoder)
stub.device, stub.max_batch, stub.dimension = 'cpu', 32, 128
stub.model = giga.GigarEmbedModel(giga.GigarEmbedConfig(**tiny)).eval()
stub.tokenizer = stub.model.tokenizer
samples = ['кот', 'Ещё одно сообщение 😼', 'Проверка латиницы abc 123', 'текст ' * 512]
a = stub.encode(samples)
assert a.shape == (4, 128) and a.dtype == np.float32
assert np.allclose(a, stub.encode(samples, batch=1), atol=1e-4)
assert not np.allclose(a, stub.encode(samples, query=True))
weights = {}
for k, value in stub.model.state_dict().items():
    value = value.contiguous().half()
    if k in linear:
        value, state = bnb.functional.quantize_4bit(value, compress_statistics=True, quant_type='nf4')
        weights.update({k + '.' + suffix: t for suffix, t in state.as_dict(packed=True).items()})
    weights[k] = value
# path is a private temporary directory, never the download directory.
assert path != nf4.FOLDER and not (path / 'model.safetensors').exists()
save_file(weights, path / 'model.safetensors', metadata={'format': 'pt'})
tiny['quantization_config'] = quant
stub.model, info = giga.GigarEmbedModel.from_pretrained(path, config=giga.GigarEmbedConfig(**tiny),
    local_files_only=True, use_safetensors=True, device_map={'': 'cpu'},
    dtype=torch.bfloat16, output_loading_info=True)
assert not any(info.values()), info
stub.model.eval()
stub.tokenizer = stub.model.tokenizer
layers = [m for m in stub.model.modules() if isinstance(m, bnb.nn.Linear4bit)]
assert len(layers) == 15 and all(m.weight.quant_state.quant_type == 'nf4' for m in layers)
assert stub.encode(samples[:2]).shape == (2, 128)
print("Temporary CPU NF4 model OK, 15 quantized layers, no checkpoint weights used")
PY
fi
