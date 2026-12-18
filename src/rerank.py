"""Russian INT8 cross-encoder for an existing dense shortlist.

Dev: python -m src.rerank
Test: a matching experiments/rerank_frozen.json and --final are both required.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort

from src.retrieval import dense, doc, join_matrix

CHECKPOINT = "sshalimov04/ru-reranker-edge-150m"
REVISION = "aa7d003322b1372533e754d6e24ee85daafffa4f"
FOLDER = Path("models/ru-reranker-edge-150m")
OUT = Path("results/rerank")
LIMIT = 128
ALPHAS = (0.25, 0.5, 1.0)
clock = time.perf_counter


def document(row):
    """Same image evidence as the dense stage. No references or synthetic queries."""
    return "\n".join(s for s in (doc(row, 'ocr'), doc(row, 'desc')) if s.strip())


def zscores(x):
    return (x - x.mean()) / max(float(x.std()), 1e-6)


def blend(ids, cosine, logits, alpha):
    """Interpolate standardized scores within the same shortlist."""
    logits = np.asarray(logits, dtype=np.float32)
    cosine = np.asarray(cosine, dtype=np.float32)
    if not (len(ids) == len(cosine) == len(logits)) or not 0 <= alpha <= 1:
        raise ValueError("Invalid shortlist or weight")
    if len(ids) < 2:
        return list(ids)
    score = logits if alpha == 1 else alpha * zscores(logits) + (1 - alpha) * zscores(cosine)
    return [ids[i] for i in np.argsort(-score, kind="stable")]


class Reranker:
    """CPU only. Pass a list of IDs, aligned dense scores and a dict of index rows."""

    def __init__(self, path=FOLDER, threads=4):
        from tokenizers import Tokenizer
        path = Path(path)
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=LIMIT)
        pad = self.tokenizer.token_to_id("[PAD]")
        if pad is None:
            raise ValueError("Tokenizer has no [PAD] token")
        self.tokenizer.enable_padding(pad_id=pad, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path / "onnx/model_quantized.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.inputs = {item.name: np.int64 if item.type == 'tensor(int64)' else np.int32
                       for item in self.session.get_inputs()}

    def score(self, query, ids, records):
        if not ids:
            return np.empty(0, dtype=np.float32)
        tokens = self.tokenizer.encode_batch([(query, document(records[k])) for k in ids])
        fields = {"input_ids": "ids", "attention_mask": "attention_mask", "token_type_ids": "type_ids"}
        arrays = {name: np.asarray([getattr(t, fields[name]) for t in tokens], dtype=dtype)
                  for name, dtype in self.inputs.items()}
        logits = self.session.run(None, arrays)[0].reshape(-1)
        if logits.size != len(ids) or not np.isfinite(logits).all():
            raise ValueError("Expected one finite score per document")
        return logits

    def rerank(self, query, ids, cosine, records, alpha):
        return blend(ids, cosine, self.score(query, ids, records), alpha)


def load_vectors(model, name):
    root = Path("artifacts/embeddings") / model / name
    ids = json.loads((root / "ids.json").read_text())
    matrix = np.load(root / "vectors.npy")
    if len(ids) != len(matrix) or len(ids) != len(set(ids)):
        raise ValueError("Invalid ID mapping")
    return ids, matrix


def evaluation_grid(args):
    if not args.final:
        return [(n, ALPHAS) for n in (10, 20)]
    cfg = json.loads(Path("experiments/rerank_frozen.json").read_text())
    if not all(cfg[key] == getattr(args, key) for key in ("model", "vlm", "ocr", "mix")):
        raise ValueError("Frozen first stage mismatch")
    if cfg["top_k"] not in (10, 20) or cfg["alpha"] not in ALPHAS:
        raise ValueError("Not a dev configuration")
    return [(cfg["top_k"], [cfg["alpha"]])]


def run(args):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from src.evaluate import grades_metrics, save_csv
    from src.embeddings import Encoder
    from src.normalize import normalize

    grid = evaluation_grid(args)
    split = "test" if args.final else "dev"
    out = OUT / args.run_name if args.run_name else OUT
    out.mkdir(exist_ok=True, parents=True)
    records = {r["id"]: r for r in pq.read_table(f"results/vlm/{args.vlm}.parquet").to_pylist()}
    for r in pq.read_table(f"results/ocr/{args.ocr}.parquet").to_pylist():
        records[r["id"]]["ocr_raw"] = r.get("ocr_raw")
    ids, matrix = join_matrix(load_vectors(args.model, args.ocr), load_vectors(args.model, args.vlm),
                              args.mix / 100)
    by_id = dict(zip(ids, matrix))
    assert set(ids) <= set(records) and len(records) == 100
    queries = pq.read_table("data/queries.parquet", filters=[("split", "=", split)]).to_pylist()
    qids = [r["query_id"] for r in queries]
    grades = defaultdict(dict)
    for r in pq.read_table("data/qrels.parquet", filters=[("query_id", "in", qids)]).to_pylist():
        grades[r["query_id"]][r["meme_id"]] = r["relevance"]
    encoder = Encoder(args.model)
    encoder.encode(["разогрев"], True)
    first_stage = f"{args.vlm}:mix{args.mix}:dense"
    meta = dict(model=args.model, ocr=args.ocr, vlm=args.vlm, mix=args.mix, first_stage=first_stage,
                reranker=CHECKPOINT, revision=REVISION, threads=args.threads, max_length=LIMIT,
                device="CPUExecutionProvider", encoder_device=getattr(encoder,"device","cpu"),
                onnxruntime=ort.__version__, grid=grid, n_queries=len(qids))
    shortlist = []
    for q in queries:
        text = q["query_text"]
        t = clock()
        vec = encoder.encode([normalize(text)], True)[0]
        top = dense(ids, matrix, vec, 20)
        base_ms = 1000 * (clock() - t)
        shortlist.append((top, vec, base_ms))
    del encoder
    if meta['encoder_device'] == 'cuda':
        import torch
        torch.cuda.empty_cache()
    print("first stage finished", flush=True)

    signature = sha256(json.dumps([meta, queries, grades, ids, {k: document(v) for k,v in records.items()}],
                                  sort_keys=True).encode())
    signature.update(matrix.tobytes())
    checkpoint = out / (split + "_" + signature.hexdigest() + ".partial.json")
    saved = json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
    ranks = saved.get("ranks", [])
    pool = {(r["query_id"], mid) for r in ranks for mid in r["ids"]}
    reranker = Reranker(threads=args.threads)
    reranker.score("разогрев", ids[:20], records)
    for i, q in enumerate(queries):
        if i < saved.get("count", 0):
            continue
        text = q["query_text"]
        top, vec, base_ms = shortlist[i]

        def record(depth, alpha, ranking, rerank_ms):
            output = ranking[:10]
            qid = q["query_id"]
            pool.update((qid, mid) for mid in output)
            metrics = grades_metrics(output, grades[qid], q["target_meme_id"])
            ranks.append(dict(query_id=qid, top_k=depth, alpha=alpha, ids=output,
                              query_ms=base_ms + rerank_ms, rerank_ms=rerank_ms, **metrics))

        record(0, 0.0, top, 0.0)
        # Alternate order to distribute warm-cache effects.
        for depth, alphas in grid[::(-1 if i % 2 else 1)]:
            candidates = top[:depth]
            t = clock()
            cos = np.stack([by_id[mid] for mid in candidates]) @ vec
            logits = reranker.score(text, candidates, records)
            stage_ms = 1000 * (clock() - t)
            for alpha in alphas:
                t = clock()
                ranking = blend(candidates, cos, logits, alpha)
                record(depth, alpha, ranking, stage_ms + 1000 * (clock() - t))
        if (i + 1) % 10 == 0:
            tmp = checkpoint.with_suffix(".tmp")
            tmp.write_text(json.dumps({"count": i + 1, "ranks": ranks}))
            tmp.replace(checkpoint)
            print(split, i + 1, len(queries), flush=True)

    def store(name, rows):
        path = out / (split + name + ".parquet")
        tmp = path.with_suffix(".tmp")
        pq.write_table(pa.Table.from_pylist(rows), tmp)
        tmp.replace(path)

    store("_rankings", ranks)
    store("_pool", [dict(query_id=qid, meme_id=mid, relevance=grades[qid].get(mid))
                    for qid, mid in sorted(pool)])
    (out / (split + ".json")).write_text(json.dumps(meta, indent=2))
    summary = []
    for depth, alpha in sorted({(r["top_k"], r["alpha"]) for r in ranks}):
        rows = [r for r in ranks if r["top_k"] == depth and r["alpha"] == alpha]
        assert len(rows) == len(queries)
        scores = {k: np.mean([r[k] for r in rows]) for k in (
            "hit1", "map10", "hit5", "mrr10", "ndcg10", "recall10", "target5", "target10", "target_mrr")}
        timing = {prefix + f"p{p}_ms": np.percentile([r[key] for r in rows], p)
                  for prefix, key in [("", "query_ms"), ("rerank_", "rerank_ms")] for p in (50, 95)}
        row = dict(model=args.model, method=first_stage, top_k=depth, alpha=alpha, **scores, **timing)
        summary.append(row)
        print(row)
    save_csv(out / (split + ".csv"), summary)
    checkpoint.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="bge")
    parser.add_argument("--ocr", default="v5_mobile_original_512_cpu")
    parser.add_argument("--vlm", default="qwen3vl4_q4_balanced")
    parser.add_argument("--mix", type=int, default=40)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--run-name", default="")
    parser.add_argument("--final", action="store_true")
    run(parser.parse_args())
