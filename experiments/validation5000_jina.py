"""Listwise Jina v3 on each 20-document pool. Uses local weights and the stock Qwen3 backbone."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

from experiments.validation5000_live import DATA, OUT, save
from src.fusion import refine
from src.rerank import document

MODEL = Path("models/jina-reranker-v3")
REVISION = "050e171c4f75dfec5b648ed8470a2475e5a30f30"
WEIGHTS = "200d852626fd18ce3f3a97c55b689f1f842031f1488055b4cdcfa274924b8f3d"
TOKENIZER = "4e95945ab0cef486709f760b81efcc7a6e75747f9165d13ead29159737455803"
DOC, QUERY = "<|embed_token|>", "<|rerank_token|>"
LIMIT = 128


def prompt(query, passages):
    # Same default no-thinking format as format_docs_prompts_func at REVISION.
    def strip(value):
        return value.replace(QUERY, "").replace(DOC, "")

    query = strip(query)
    docs = "\n".join(
        f'<passage id="{i}">\n{strip(p)}{DOC}\n</passage>'
        for i, p in enumerate(passages)
    )
    return (
        "<|im_start|>system\n"
        "You are a search relevance expert who can determine a ranking of the passages based on how relevant they are to the query. "
        "If the query is a question, how relevant a passage is depends on how well it answers the question. "
        "If not, try to analyze the intent of the query and assess how well each passage satisfies the intent. "
        "If an instruction is provided, you should follow the instruction when determining the ranking."
        "<|im_end|>\n<|im_start|>user\n"
        f"I will provide you with {len(passages)} passages, each indicated by a numerical identifier. "
        f"Rank the passages based on their relevance to query: {query}\n"
        f"{docs}\n<query>\n{query}{QUERY}\n</query>"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


class Jina:
    def __init__(self):
        import torch
        from safetensors.torch import load_file
        from tokenizers import Tokenizer
        from transformers import Qwen3Config, Qwen3Model

        for name, digest in (
            ("model.safetensors", WEIGHTS),
            ("tokenizer.json", TOKENIZER),
        ):
            with (MODEL / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise RuntimeError(f"Unexpected {name} checksum")
        self.tokens = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
        self.markers = [self.tokens.token_to_id(t) for t in (DOC, QUERY)]
        assert self.markers == [151670, 151671]
        cfg = Qwen3Config.from_json_file(str(MODEL / "config.json"))
        cfg._attn_implementation = "sdpa"
        # Allocate on CPU first. Only the final layer's hidden state is required.

        with torch.device("cpu"):
            self.backbone = Qwen3Model(cfg)
            self.projection = torch.nn.Sequential(
                torch.nn.Linear(cfg.hidden_size, cfg.hidden_size // 2, bias=False),
                torch.nn.ReLU(),
                torch.nn.Linear(cfg.hidden_size // 2, 512, bias=False),
            )
        weights = load_file(str(MODEL / "model.safetensors"))
        for module, prefix in (
            (self.backbone, "model."),
            (self.projection, "projector."),
        ):
            state = {
                k.removeprefix(prefix): weights.pop(k)
                for k in list(weights)
                if k.startswith(prefix)
            }
            module.load_state_dict(state, strict=True, assign=True)
            module.eval().to(device="cuda", dtype=torch.bfloat16)
        assert not weights

    def score(self, query, docs):
        import torch

        clipped = []
        for doc, enc in zip(docs, self.tokens.encode_batch(docs), strict=True):
            clipped.append(
                self.tokens.decode(enc.ids[:LIMIT], skip_special_tokens=False)
                if len(enc.ids) >= LIMIT
                else doc
            )
        ids = np.asarray(self.tokens.encode(prompt(query, clipped)).ids)
        positions = np.flatnonzero(np.isin(ids, self.markers))
        if ids[positions].tolist() != [self.markers[0]] * len(docs) + [self.markers[1]]:
            raise ValueError("Invalid Jina passage markers")
        with torch.inference_mode():
            hidden = self.backbone(
                input_ids=torch.as_tensor(ids[None, :], device="cuda"), use_cache=False
            ).last_hidden_state
            x = (
                self.projection(hidden[0, torch.as_tensor(positions, device="cuda")])
                .float()
                .cpu()
                .numpy()
            )
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        return x[:-1] @ x[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--latency", action="store_true")
    args = parser.parse_args()
    p = OUT / ("latency.parquet" if args.latency else "before.parquet")
    folder = OUT.parent / "jina"
    folder.mkdir(exist_ok=True, parents=True)
    spec = json.loads((OUT / "profile.json").read_text())
    assert (spec["depth"], spec["keep_first"], spec["alpha"]) == (20, True, 0.25)
    queries = {
        r["query_id"]: r for r in pq.read_table(DATA / "queries.parquet").to_pylist()
    }
    rows = [
        r
        for r in pq.read_table(p).to_pylist()
        if args.all or args.latency or queries[r["query_id"]]["visually_reviewed"]
    ]
    docs = {
        r["id"]: document(r)
        for r in pq.read_table(
            "data/full/indexed.parquet",
            columns=["id", "ocr_raw", "caption", "meaning", "use_cases", "tags"],
        ).to_pylist()
    }
    import torch

    model = Jina()
    print("Allocated MiB", torch.cuda.memory_allocated() / 2**20, flush=True)
    sample = rows[0]
    model.score(
        queries[sample["query_id"]]["query_text"],
        [docs[i] for i in sample["before"][:20]],
    )
    signature = hashlib.sha256(
        p.read_bytes()
        + (DATA / "queries.parquet").read_bytes()
        + (OUT / "profile.json").read_bytes()
        + Path(__file__).read_bytes()
    ).hexdigest()
    checkpoint = folder / (signature + ".jsonl")
    saved = {}
    if checkpoint.exists() and not args.latency:
        for line in checkpoint.read_text().splitlines():
            item = json.loads(line)
            saved[item["query_id"]] = item
    with checkpoint.open("w" if args.latency else "a", buffering=1) as stream:
        for i, row in enumerate(rows):
            qid = row["query_id"]
            if qid in saved:
                continue
            before = row["before"]
            tic = perf_counter()
            logits = model.score(
                queries[qid]["query_text"], [docs[mid] for mid in before[:20]]
            )
            assert np.isfinite(logits).all() and len(logits) == 20
            order = refine(
                np.asarray(row["scores"], np.float32), logits, 20, 0.25, True
            )
            after = [before[j] for j in order] + before[20:]
            ms = (perf_counter() - tic) * 1000
            saved[qid] = {
                "query_id": qid,
                "before": before,
                "after": after,
                "edge_ms": ms,
                "logits": logits.tolist(),
            }
            stream.write(json.dumps(saved[qid]) + "\n")
            if i % 50 == 0:
                print(
                    i + 1,
                    len(rows),
                    round(ms, 2),
                    "ms",
                    "peak MiB",
                    round(torch.cuda.max_memory_reserved() / 2**20),
                    flush=True,
                )
    name = "latency" if args.latency else "ranks"
    save(folder / f"{name}.parquet", [saved[r["query_id"]] for r in rows])
    config = {
        "revision": REVISION,
        "model": "jinaai/jina-reranker-v3",
        "precision": "bf16",
        "list_size": 20,
        "keep_first": True,
        "alpha": 0.25,
        "limit_per_document": LIMIT,
        "rows": len(rows),
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "signature": signature,
    }
    (folder / f"{name}.json").write_text(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
