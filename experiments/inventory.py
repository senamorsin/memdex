"""Reproducibility manifest for text encoders including actual local file hashes."""

import hashlib
import json
import subprocess
from importlib.metadata import version
from pathlib import Path

from experiments.quantized import models
from src.embeddings import NAMES


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


versions = {
    pkg: version(pkg)
    for pkg in [
        "torch",
        "transformers",
        "onnxruntime",
        "numpy",
        "pyarrow",
        "bm25s",
        "pymorphy3",
        "tokenizers",
    ]
}
boards = {
    k: json.loads(Path(f"experiments/evidence/{i}.json").read_text())
    for k, i in [("kasya", 0), ("giga", 1), ("mini", 2), ("qv", "qv")]
}
refs = {
    "bge": ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181"),
    **{key: (d["id"], d["sha"]) for key, d in boards.items()},
}
for k, (name, rev) in models.items():
    refs["arctic" if k.startswith("Snowflake") else "e5"] = (k, rev)
specs = {
    "bge": ("FP16", "CLS", 1024),
    "bgecpu": ("FP32", "CLS", 1024),
    "bge8": ("dynamic Linear INT8", "CLS", 1024),
    "arctic": ("ONNX INT8", "CLS", 1024),
    "e5": ("ONNX QINT8", "mean", 384),
    "giga": ("BF16", "mean", 1024),
    "kasya": ("ONNX W8A32", "mean + linear", 768),
    "kasya16": ("FP16", "mean + linear", 768),
    "mini": ("FP16", "mean", 312),
    "qv": ("BF16", "last attended token", 2048),
}
if Path("models/Giga-Embeddings-instruct-4bit-nf4/model.safetensors").exists():
    nf = json.loads(Path("experiments/evidence/topq.json").read_text())
    refs["nf4"] = (nf["id"], nf["sha"])
    specs["nf4"] = ("NF4", "latent attention", 2048)
    NAMES["nf4"] = "Giga-Embeddings-instruct-4bit-nf4"
refs["kasya16"] = refs["kasya"]
seen = {}
out = {}
for name, (prec, pool, dim) in specs.items():
    repo, rev = refs["bge" if name.startswith("bge") else name]
    root = Path("models") / NAMES[name]
    if root not in seen:
        paths = [
            p
            for p in root.rglob("*")
            if p.is_file()
            and not p.name.endswith(".part")
            and ".cache" not in p.parts
            and ".chunks" not in p.parts
            and "__pycache__" not in p.parts
            and p.suffix
            in [".model", ".onnx", ".safetensors", ".bin", ".json", ".txt", ".py", ".jinja"]
        ]
        assert any(
            p.suffix in [".onnx", ".bin", ".safetensors"] and p.stat().st_size > 10_000_000
            for p in paths
        ), name
        seen[root] = {str(p.relative_to(root)): digest(p) for p in paths}
    out[name] = dict(
        repo=repo, revision=rev, precision=prec, pooling=pool, dimension=dim, sha256=seen[root]
    )
    vec = Path("artifacts/embeddings") / name / "v5_mobile_original_512_cpu/vectors.npy"
    if vec.exists():
        import numpy as np

        assert np.load(vec).shape[1] == dim, name
meta = dict(
    software=versions,
    models=out,
    encoding=dict(batch=32, query_batch=1, max_length=256, dtype="float32", l2=True),
    gpu=subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"], text=True
    ).splitlines()[-1],
)
Path("experiments/encoders.json").write_text(json.dumps(meta, indent=2))
