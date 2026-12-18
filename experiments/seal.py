"""Seal dev inputs once. Resume a final run only under the same seal and output hashes."""

import argparse
import hashlib
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

from src.embeddings import NAMES

SEAL = Path("experiments/sealed.json")
RUN = Path("results/test/manifest.json")
SOURCES = """embeddings qwen_embed mistral_mm nf4 evaluate vision compare retrieval normalize profiles
             rerank second_stage analysis uncertainty ocr_metrics"""
INPUTS = """experiments/frozen.json experiments/vision_frozen.json experiments/rerank_frozen.json
    experiments/encoders.json experiments/images.sha256 experiments/evidence/qv.json
    experiments/evidence/mistral_mm.json experiments/mistral_frozen.json
    experiments/protocol.md experiments/ocr/boxes.py experiments/final.sh experiments/seal.py
    experiments/run.sh data/queries.parquet data/qrels.parquet data/ocr_ground_truth.parquet
    data/ocr_ground_truth_boxes.parquet results/dev/comparison.csv results/dev/pool.parquet
    results/rerank/winner/dev.json models/ru-reranker-edge-150m/tokenizer.json
    models/ru-reranker-edge-150m/onnx/model_quantized.onnx"""
WEIGHTS = {**NAMES, "nf4": "Giga-Embeddings-instruct-4bit-nf4"}
GRID = ["metrics.csv", "rankings.parquet", "pool.parquet"]
EXTRA = [".csv", "_rankings.parquet", "_pool.parquet"]


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(f"Evaluation seal: {message}")


def modes(folder):
    return ("lemma", "dense") if folder == "vlm" else ("raw", "norm", "lemma", "dense")


def image_hashes():
    lines = Path("experiments/images.sha256").read_text().splitlines()
    return {Path(p): sha for sha, p in (line.split() for line in lines)}


def snapshot(model=None):
    """Hash the inputs, never the mutable enriched memes.parquet or test outputs."""
    from src.profiles import CYR, source

    cfg = read("experiments/frozen.json")
    inventory = read("experiments/encoders.json")
    enc = inventory["models"]
    for package, expected in inventory["software"].items():
        require(version(package) == expected, f"{package} version")
    edge = read("experiments/rerank_frozen.json")
    vis = read("experiments/vision_frozen.json")
    mm = read("experiments/mistral_frozen.json")
    require(mm["method"] == "mistral-{mode}-448-1024".format(**mm), "mistral")
    require(mm["ocr"] == (None if mm["mode"] == "image" else CYR), "Mistral OCR")
    main = cfg["production"].copy()
    main["mix"] = int(main.pop("method").removeprefix("mix"))
    require(main["model"] in cfg["models"] and main["ocr"] == source(main["vlm"]), "main")
    require(all(edge[k] == v for k, v in main.items()), "reranking first stage")
    require(edge["top_k"] in (10, 20) and edge["alpha"] in (0.25, 0.5, 1.0), "reranking")
    require(vis["method"] == "visual-{mode}-{side}-{dimension}".format(**vis), "visual")
    require(vis["ocr"] == (None if vis["mode"] == "image" else CYR), "visual OCR")
    require(model is None or model in cfg["models"], "unregistered encoder")
    files = set(map(Path, INPUTS.split()))
    files.update(Path(f"src/{name}.py") for name in SOURCES.split())
    pinned = image_hashes()
    require(len(pinned) == 100, "image list")
    tables = sorted(Path("results").glob("ocr/*.parquet")) + sorted(
        Path("results/vlm").glob("*.parquet")
    )
    require(sorted(p.stem for p in tables) == sorted(cfg["variants"]), "OCR/VLM profiles")
    files.update(tables)
    for folder in ("vision", "mistral", "rerank/winner"):
        files.update(Path("results", folder, "dev" + suffix) for suffix in EXTRA)
    files.update(Path("artifacts/embeddings/vision/validation").glob("*/*/*.npz"))
    files.update(Path("artifacts/embeddings/mistral/validation").glob("*/*/*.npz"))
    mm_root = Path("models/Mistral-Multimodal-Embed-1B")
    for item in read("experiments/evidence/mistral_mm.json")["siblings"]:
        if item["rfilename"] == ".gitattributes":
            continue
        path = mm_root / item["rfilename"]
        if "lfs" in item:
            pinned[path] = item["lfs"]["sha256"]
        else:
            files.add(path)
    for name in cfg["models"]:
        root = Path("models", WEIGHTS[name])
        pinned.update({root / path: sha for path, sha in enc[name]["sha256"].items()})
        dev = Path("results/dev", name)
        files.update(dev / f for f in GRID)
        for p in tables:
            files.update(dev / f"{p.stem}:{mode}.json" for mode in modes(p.parent.name))
            folder = Path("artifacts/embeddings", name, p.stem)
            files.update([folder / "ids.json", folder / "vectors.npy"])
    for p, sha in pinned.items():
        # The launcher checks every weight. Each worker also checks its own checkpoint.
        if model is None or p.parts[0] != "models" or p.parts[1] == WEIGHTS[model]:
            require(digest(p) == sha, p)
    hashes = {str(p): digest(p) for p in sorted(files)}
    hashes.update({str(p): sha for p, sha in pinned.items()})
    return cfg, hashes


def check_cache(cfg):
    """Reject stale text costs, missing matrices and incomplete visual batches before test."""
    import pyarrow.parquet as pq

    from src import vision
    from src.embeddings import vectors
    from src.evaluate import channel_fingerprint
    from src.normalize import normalize
    from src.retrieval import doc

    images = {p.stem: sha for p, sha in image_hashes().items()}
    enc = read("experiments/encoders.json")["models"]
    for folder, kind in (("ocr", "ocr"), ("vlm", "desc")):
        for path in Path("results", folder).glob("*.parquet"):
            entries = pq.read_table(path).to_pylist()
            items = [(r["id"], doc(r, kind)) for r in entries]
            require(sorted(k for k, _ in items) == sorted(images), path)
            for name in cfg["models"]:
                for mode in modes(folder):
                    key = f"{path.stem}:{mode}"
                    cache = read(Path("results/dev", name, key + ".json"))
                    require(
                        cache["fingerprint"] == channel_fingerprint(key, enc[name], items),
                        f"{name}/{key}",
                    )
                vectors(
                    None,
                    [(k, normalize(v)) for k, v in items],
                    Path("artifacts/embeddings", name, path.stem),
                    readonly=True,
                )
    ocr = pq.read_table(f"results/ocr/{vision.CYR}.parquet", columns=["id", "ocr_raw"])
    texts = {r["id"]: r["ocr_raw"] or "" for r in ocr.to_pylist()}
    rows = [{"id": k, "sha256": images[k], "text": texts[k]} for k in sorted(images)]
    for spec in vision.PROFILES:
        root = spec.storage("validation")
        vision.build(None, rows, "ocr", 0, root, readonly=True, spec=spec)
        for side in spec.sides:
            for kind in ("image", "joint"):
                if kind in spec.modes:
                    vision.build(None, rows, kind, side, root, readonly=True, spec=spec)


def verify(model=None):
    sealed = read(SEAL)
    cfg, current = snapshot(model)
    changed = {p for p in current.keys() | sealed.keys() if current.get(p) != sealed.get(p)}
    require(not changed, f"changed inputs: {sorted(changed)[:4]}")
    return cfg


def run(cfg):
    fingerprint = digest(SEAL)
    state = read(RUN) if RUN.exists() else {"seal_sha256": fingerprint, "stages": {}}
    require(state["seal_sha256"] == fingerprint, "different prior test run")
    RUN.parent.mkdir(parents=True, exist_ok=True)
    require(
        set(Path("results/rerank").rglob("test_pool.parquet"))
        <= {Path("results/rerank/winner/test_pool.parquet")},
        "unknown reranking pool",
    )
    require(
        not ({p.parent.name for p in RUN.parent.glob("*/metrics.csv")} - set(cfg["models"])),
        "unknown test series",
    )

    def step(name, module, args, outputs):
        done = state["stages"].get(name, {})
        if all(p.is_file() and done.get(str(p)) == digest(p) for p in outputs):
            print("Verified", name, flush=True)
            return
        print("Running", name, flush=True)
        cmd = [sys.executable, "-m", module, *args]
        with open(f"results/{name}-final.log", "w") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
        state["stages"][name] = {str(p): digest(p) for p in outputs}
        tmp = RUN.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(RUN)

    for name in cfg["models"]:
        step(
            name,
            "src.evaluate",
            [name, "--final"],
            [RUN.parent / name / f for f in GRID],
        )
    step(
        "rerank",
        "src.second_stage",
        ["--final"],
        [Path("results/rerank/winner/test" + s) for s in EXTRA + [".json"]],
    )
    step(
        "vision",
        "src.vision",
        ["test"],
        [Path("results/vision/test" + s) for s in EXTRA],
    )
    step(
        "mistral",
        "src.vision",
        ["test", "--mistral"],
        [Path("results/mistral/test" + s) for s in EXTRA],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--check", action="store_true")
    actions.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not (args.check or args.run):
        require(not SEAL.exists() and not RUN.exists(), "seal already exists")
        config, hashes = snapshot()
        check_cache(config)
        tmp = SEAL.with_suffix(".tmp")
        tmp.write_text(json.dumps(hashes, sort_keys=True, indent=2))
        tmp.replace(SEAL)
    else:
        config = verify()
    print("Verified seal", digest(SEAL), flush=True)
    if args.run:
        run(config)
