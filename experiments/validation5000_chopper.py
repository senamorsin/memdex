"""Official Chopper listwise relevance on the same 20 candidates as Jina."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

from experiments.validation5000_live import DATA, OUT, save
from src.fusion import refine
from src.rerank import document

MODEL = Path("models/chopper-0.31B")
REVISION = "d551e53419da0169ebfea7b1eb99177c788c4f2d"
WEIGHTS = "cc5f356b983171cfaf821048c9c0ab3bae434b1eceffe15c34110a52bba44483"
TOKENIZER = "609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f"
HEADS = "601db91191820b56b15670eff45de5e87740d2b5d2c5cb20efd6e8a0cb36d842"
LIMIT = 128


class Chopper:
    def __init__(self, device="cuda"):
        import torch

        for name, digest in (
            ("mmbert-base/encoder/model.safetensors", WEIGHTS),
            ("mmbert-base/encoder/tokenizer.json", TOKENIZER),
            ("mmbert-base/heads.safetensors", HEADS),
        ):
            with (MODEL / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise RuntimeError(f"Unexpected {name} checksum")
        sys.path.insert(0, str(Path(".chopper-libs").resolve()))
        import chopper_rag

        if chopper_rag.__version__ != "0.1.12":
            raise RuntimeError("Expected chopper-rag 0.1.12")
        self.engine = chopper_rag.Chopper.from_pretrained(
            repo=str(MODEL.resolve()),
            variant="base",
            device=device,
            dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            window_chars=None,
        )

    def score(self, query, docs):
        import torch

        if len(docs) != 20:
            raise ValueError("Exactly 20 passages required")
        clipped = []
        for doc in docs:
            # Preserve text verbatim up to the 128th tokenizer token, no decode drift.
            off = self.engine.tokenizer(
                doc, add_special_tokens=False, return_offsets_mapping=True
            )["offset_mapping"]
            clipped.append(doc[: off[LIMIT - 1][1]] if len(off) > LIMIT else doc)
        with torch.inference_mode():
            scores = self.engine.run(query, clipped).passage_scores
        return np.asarray(scores, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--latency", action="store_true")
    args = parser.parse_args()
    p = OUT / ("latency.parquet" if args.latency else "before.parquet")
    folder = OUT.parent / "chopper"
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

    model = Chopper()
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
        "model": "wiiiktor/chopper-0.31B",
        "precision": "bf16",
        "list_size": 20,
        "scoring": "official Chopper top-16 mean keep probabilities",
        "weights_sha256": WEIGHTS,
        "tokenizer_sha256": TOKENIZER,
        "heads_sha256": HEADS,
        "chopper_rag": "0.1.12",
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
