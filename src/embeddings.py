"""One resident encoder. Empty documents are omitted from vector matrices."""

from pathlib import Path

import numpy as np

NAMES = {
    "qv": "Qwen3-VL-Embedding-2B",
    "bgecpu": "bge-m3",
    "bge8": "bge-m3",
    "mini": "rubert-mini-frida",
    "kasya": "Kasya-embed-150M",
    "kasya16": "Kasya-embed-150M",
    "giga": "Giga-Embeddings-instruct-480M-0826",
    "bge": "bge-m3",
    "e5": "multilingual-e5-small",
    "arctic": "snowflake-arctic-embed-l-v2.0",
}


class Encoder:
    def __new__(cls, name):
        if name == "mistral":
            from src.mistral_mm import MistralEncoder

            return MistralEncoder()
        if name == "qv":
            from src.qwen_embed import QwenEncoder

            return QwenEncoder()
        if name == "nf4":
            from src.nf4 import NF4Encoder

            return NF4Encoder()
        return super().__new__(cls)

    def __init__(self, name):
        self.name = name
        from transformers import AutoTokenizer

        folder = Path("models") / NAMES[name]
        self.tokenizer = AutoTokenizer.from_pretrained(
            folder, local_files_only=True, trust_remote_code=False
        )
        if name in ("bge", "giga", "mini", "bgecpu", "bge8", "kasya16"):
            import torch
            from transformers import AutoModel

            self.device = (
                "cuda" if name not in ("bgecpu", "bge8") and torch.cuda.is_available() else "cpu"
            )
            opts = dict(
                local_files_only=True,
                dtype=(torch.bfloat16 if name == "giga" else torch.float16)
                if self.device == "cuda"
                else torch.float32,
            )
            if name == "kasya16":
                opts.update(variant="fp16", attn_implementation="sdpa")
            if name == "giga":
                # Require the exact reviewed bidirectional wrapper before importing it.
                for file, review in [
                    ("modeling_gigarembed.py", "giga480_model.txt"),
                    ("configuration_gigarembed.py", "giga480_cfg.txt"),
                ]:
                    if (folder / file).read_bytes() != (
                        Path("experiments/evidence") / review
                    ).read_bytes():
                        raise ValueError("Unverified Giga source")
                opts.update(trust_remote_code=True, attn_implementation="sdpa")
            self.model = AutoModel.from_pretrained(folder, **opts).eval().to(self.device)
            if name == "bge8":
                from torch.ao.quantization import quantize_dynamic

                self.model = quantize_dynamic(
                    self.model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True
                )
                self.int8_layers = sum(
                    "DynamicQuantizedLinear" in str(type(m))
                    or type(m).__module__.startswith("torch.ao.nn.quantized.dynamic")
                    for m in self.model.modules()
                )
                assert self.int8_layers > 0
        else:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            self.model = ort.InferenceSession(
                str(next(folder.glob("*.onnx"))), opts, providers=["CPUExecutionProvider"]
            )
            self.inputs = {t.name for t in self.model.get_inputs()}
        if name.startswith("kasya"):
            from safetensors.numpy import load_file

            self.proj = load_file(folder / "2_Dense/model.safetensors")

    def encode(self, texts, query=False, batch=32):
        assert all(t.strip() for t in texts)
        prefix = {
            "giga": "Instruct: Given a query, retrieve relevant passages\nQuery: " if query else "",
            "mini": "search_query: " if query else "search_document: ",
            "kasya": "Instruct: Given a query, retrieve relevant passages\nQuery: "
            if query
            else "",
            "e5": ("query: " if query else "passage: "),
            "arctic": "query: " if query else "",
        }.get("kasya" if self.name.startswith("kasya") else self.name, "")
        out = []
        for i in range(0, len(texts), batch):
            tokens = self.tokenizer(
                [prefix + t for t in texts[i : i + batch]],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="np",
            )
            if self.name in ("bge", "giga", "mini", "bgecpu", "bge8", "kasya16"):
                import torch

                with torch.inference_mode():
                    features = self.model(
                        **{k: torch.as_tensor(v, device=self.device) for k, v in tokens.items()}
                    ).last_hidden_state
                    if self.name.startswith("bge"):
                        mat = features[:, 0]
                    else:
                        mask = torch.as_tensor(
                            tokens["attention_mask"], device=self.device
                        ).unsqueeze(-1)
                        mat = (features.float() * mask).sum(1) / mask.sum(1)
                    mat = mat.float().cpu().numpy()
            else:
                if "token_type_ids" in self.inputs:
                    tokens.setdefault("token_type_ids", np.zeros_like(tokens["input_ids"]))
                states = self.model.run(None, {k: tokens[k] for k in self.inputs})[0]
                if states.ndim == 2:
                    mat = states
                elif self.name in ("e5", "kasya"):
                    mask = tokens["attention_mask"][..., None].astype("float32")
                    mat = (states * mask).sum(1) / mask.sum(1)
                else:
                    mat = states[:, 0]
            if self.name.startswith("kasya"):
                mat = mat @ self.proj["linear.weight"].T + self.proj["linear.bias"]
            mat = np.ascontiguousarray(mat, dtype=np.float32)
            mat /= np.linalg.norm(mat, axis=1, keepdims=True)
            assert np.isfinite(mat).all()
            out.append(mat)
        return np.concatenate(out)


def vectors(encoder, items, folder, refresh=False, readonly=False):
    """Atomic batch checkpoints keyed by ids AND text."""
    import hashlib
    import json

    folder = Path(folder)
    items = [(k, t) for k, t in items if t and t.strip()]
    if readonly:
        # Test uses the exact dev matrix, also consumed by the reranker.
        ids = json.loads((folder / "ids.json").read_text())
        mat = np.load(folder / "vectors.npy")
        mat.setflags(write=False)
        if (
            refresh
            or ids != [k for k, _ in items]
            or mat.ndim != 2
            or mat.shape[0] != len(ids)
            or mat.dtype != np.float32
            or not np.allclose(np.linalg.norm(mat, axis=1), 1, atol=2e-6)
        ):
            raise ValueError(f"Invalid sealed document vectors in {folder}")
        return ids, mat
    folder.mkdir(parents=True, exist_ok=True)
    ids = []
    arrays = []
    for i in range(0, len(items), 256):
        block = items[i : i + 256]
        key = hashlib.sha256(json.dumps([encoder.name, block]).encode()).hexdigest()
        file = folder / (key + ".npy")
        if refresh or not file.exists():
            mat = encoder.encode([t for _, t in block])
            tmp = file.with_suffix(".tmp.npy")
            np.save(tmp, mat)
            tmp.replace(file)
        ids.extend(k for k, _ in block)
        arrays.append(np.load(file))
    mat = np.concatenate(arrays)
    np.save(folder / "vectors.npy", mat)
    (folder / "ids.json").write_text(json.dumps(ids))
    return ids, mat
