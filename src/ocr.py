"""Resumable OCR for image manifests. Run from repository root with .ocr-env."""
import argparse
import hashlib
from importlib.metadata import version
import json
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import time

# Avoid over-subscribing the host when the corpus uses several workers.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

DETECTORS = {
    "v5_server": "PP-OCRv5_server_det",
    "v5_mobile": "PP-OCRv5_mobile_det",
    "v6_tiny": "PP-OCRv6_tiny_det",
    "v6_small": "PP-OCRv6_small_det",
    "v6_medium": "PP-OCRv6_medium_det",
}
RECOGNIZER = "eslav_PP-OCRv5_mobile_rec"  # ru (Russian + Latin)
CYRILLIC = {f"cyr_{size}": f"PP-OCRv6_{size}_rec_cyrillic_onnx"
            for size in ("tiny", "small", "medium")}
for _suffix in ("dynamic", "int8"):
    CYRILLIC[f"cyr_small_{_suffix}"] = CYRILLIC["cyr_small"] + "_" + _suffix
ENGINE = None
BLOCK = pa.struct([
    ("polygon", pa.list_(pa.list_(pa.float32()))),
    ("text", pa.string()), ("confidence", pa.float32()),
])
SCHEMA = pa.schema([
    ("id", pa.string()), ("ocr_raw", pa.string()), ("ocr_blocks", pa.list_(BLOCK)),
    ("ocr_confidence", pa.float32()), ("ocr_status", pa.string()),
    ("ocr_ms", pa.float64()), ("ocr_error", pa.string()), ("ocr_variant", pa.string()),
])


def preprocess(image, mode):
    if mode == "original":
        return image
    if mode == "upscale":
        return cv2.resize(image, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    if mode == "contrast":
        ycc = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        ycc[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(ycc[:, :, 0])
        return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
    if mode == "sharpen":
        return cv2.addWeighted(image, 1.6, cv2.GaussianBlur(image, (0, 0), 1.2), -0.6, 0)
    raise ValueError(mode)


def reading_order(blocks):
    """Align neighbouring fragments with similar vertical centres, then read left to right."""
    items = []
    for b in blocks:
        x, y = zip(*b["polygon"])
        items.append(((min(y) + max(y)) / 2, min(x), max(y) - min(y), b))
    lines = []
    for cy, left, height, block in sorted(items, key=lambda a: a[:2]):
        if not lines or cy - lines[-1][0] > max(2, 0.45 * min(height, lines[-1][1])):
            lines.append((cy, height, []))
        lines[-1][2].append((left, block))
    return [[b for _, b in sorted(line, key=lambda v: v[0])] for _, _, line in lines]


def init_engine(cfg):
    global ENGINE
    cv2.setNumThreads(1)
    name = cfg["model"]
    if name in CYRILLIC:
        if __package__:
            from .ocr_cyrillic import make_predictor
        else:
            from ocr_cyrillic import make_predictor
        predict = make_predictor(cfg)
    elif name.startswith("easy"):
        import easyocr
        import torch
        torch.set_num_threads(cfg["threads"])
        reader = easyocr.Reader(["ru", "en"], gpu=cfg["device"] == "gpu",
                                quantize=name == "easy_int8", download_enabled=False)
        if name == "easy_int8" and not any("quantized.dynamic" in type(m).__module__
                                            for m in reader.recognizer.modules()):
            raise RuntimeError("EasyOCR did not activate dynamic quantization")

        def predict(image):
            return reader.readtext(image, batch_size=cfg["batch"], canvas_size=cfg["limit"],
                                   paragraph=False, workers=0)
    else:
        from paddleocr import PaddleOCR
        det = DETECTORS[name]
        # Named local models avoid network fallback. Supplying lang in this mode is ignored.
        reader = PaddleOCR(
            text_detection_model_name=det, text_detection_model_dir=f"models/{det}",
            text_recognition_model_name=RECOGNIZER, text_recognition_model_dir=f"models/{RECOGNIZER}",
            use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False,
            text_det_limit_type="max", text_det_limit_side_len=cfg["limit"],
            text_recognition_batch_size=cfg["batch"], text_rec_score_thresh=0.0,
            cpu_threads=cfg["threads"], device=cfg["device"], enable_mkldnn=cfg["device"] == "cpu",
            **cfg["det_params"],
        )

        def predict(image):
            result = next(iter(reader.predict(image)))
            return zip(result["rec_polys"], result["rec_texts"], result["rec_scores"], strict=True)

    # Guard against Paddle GPU builds silently returning no detections on unsupported chips.
    check = np.zeros((384, 512, 3), dtype=np.uint8)
    cv2.putText(check, "testing!", (80, 200), cv2.FONT_HERSHEY_DUPLEX, 2, (255, 255, 255), 3)
    if not any(t.strip() for _, t, _ in predict(check)):
        raise RuntimeError("OCR backend missed the warmup string. Retry with --device cpu.")
    ENGINE = predict


def infer(spec):
    mid, path, mode, variant = spec
    start = time.perf_counter()
    result = dict(id=mid, ocr_raw=None, ocr_status="error", ocr_blocks=None, ocr_confidence=None,
                  ocr_error=None, ocr_variant=variant)
    try:
        # EXIF orientation is applied by imread. Coordinates refer to the displayed original.
        original = cv2.imread(path, cv2.IMREAD_COLOR)
        if original is None:
            raise OSError(f"Cannot decode {path}")
        image = preprocess(original, mode)
        scale = np.array(original.shape[1::-1]) / image.shape[1::-1]
        blocks = []
        for poly, text, score in ENGINE(image):
            if not np.isfinite(score):
                raise ValueError("Non-finite OCR confidence")
            if text.strip():
                points = (np.asarray(poly, dtype=float) * scale).tolist()
                blocks.append(dict(polygon=points, text=text, confidence=float(score)))
        lines = reading_order(blocks)
        ordered = [b for line in lines for b in line]
        result.update(
            ocr_raw="\n".join(" ".join(b["text"] for b in line) for line in lines) or None,
            ocr_blocks=ordered,
            ocr_status="ok" if ordered else "no_text",
            ocr_confidence=statistics.fmean(b["confidence"] for b in ordered) if ordered else None,
        )
    except Exception as exc:
        result["ocr_error"] = f"{type(exc).__name__}: {exc}"[:1000]
    result["ocr_ms"] = (time.perf_counter() - start) * 1000
    return result


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def describe(args):
    config = {k: getattr(args, k) for k in ("model", "device", "batch", "threads", "limit", "mode", "workers")}
    config["version"] = 1
    config["det_params"] = {}
    if args.model in CYRILLIC:
        det = DETECTORS[args.detector]
        rec = CYRILLIC[args.model]
        config.update(detector=det, recognizer=rec, min_width=640, padding=1.5)
        if args.detector.startswith("v6"):
            config["det_params"] = dict(thresh=0.2, box_thresh=0.45, unclip_ratio=1.4)
        paths = [Path("models", det, f"inference.{ext}") for ext in ("pdiparams", "json", "yml")]
        paths.extend(Path("models", rec, f"inference.{ext}") for ext in ("onnx", "yml"))
        packages = ["paddleocr", "paddlex", "paddlepaddle", "onnxruntime"]
    elif args.model in DETECTORS:
        paths = [Path("models", name, "inference." + extension)
                 for name in (DETECTORS[args.model], RECOGNIZER) for extension in ("pdiparams", "json", "yml")]
        packages = ["paddleocr", "paddlex", "paddlepaddle" if args.device == "cpu" else "paddlepaddle-gpu"]
        if args.model.startswith("v6"):
            config["det_params"] = dict(text_det_thresh=0.2, text_det_box_thresh=0.45, text_det_unclip_ratio=1.4)
    else:
        paths = [Path.home()/".EasyOCR"/"model"/f"{name}.pth" for name in ("craft_mlt_25k", "cyrillic_g2")]
        packages = ["easyocr", "torch", "torchvision"]
    config["models"] = {f"{p.parent.name}/{p.name}": file_hash(p) for p in paths}
    config["libraries"] = {key: version(key) for key in packages + ["numpy", "pyarrow"]}
    config["libraries"]["opencv"] = cv2.__version__
    return config


def run(args):
    from concurrent.futures import ProcessPoolExecutor
    from contextlib import nullcontext
    variant = f"{args.model}_{args.mode}_{args.limit}_{args.device}"
    if args.model in CYRILLIC:
        variant = f"{args.detector}_{variant}"
    name = args.name or variant
    output = args.output / f"{name}.parquet"
    args.output.mkdir(parents=True, exist_ok=True)
    table = pq.ParquetFile(args.input)
    columns = ["id", "image_path"]
    if "sha256" in table.schema_arrow.names:
        columns.append("sha256")
    records = table.read(columns=columns).to_pylist()
    if args.dev_only:
        dev = {r["target_meme_id"] for r in pq.read_table(args.queries, columns=["target_meme_id"],
                                                         filters=[("split", "=", "dev")]).to_pylist()}
        records = [r for r in records if r["id"] in dev]
    if not records or len({r["id"] for r in records}) != len(records):
        raise ValueError("Expected a non-empty manifest with unique image ids")
    config = describe(args)
    meta = output.with_suffix(".json")
    if meta.exists() and json.loads(meta.read_text()) != config:
        raise ValueError(f"{name} already exists with different parameters. Use --name.")
    meta.write_text(json.dumps(config, indent=2))
    checkpoints = args.output / "checkpoints" / name
    checkpoints.mkdir(parents=True, exist_ok=True)
    keys = {r["id"]: r.get("sha256") or file_hash(r["image_path"]) for r in records}
    finished = {}
    parts = sorted(checkpoints.glob("*.parquet"))
    for part in parts:
        for row in pq.read_table(part).to_pylist():
            if row.pop("image_key") == keys.get(row["id"]):
                finished[row["id"]] = row
    todo = [(r["id"], r["image_path"], args.mode, variant) for r in records
            if r["id"] not in finished or finished[r["id"]]["ocr_status"] == "error"]
    print(f"{name} {len(todo)} pending / {len(records)}", flush=True)
    if todo:
        if args.workers == 1:
            init_engine(config)
            context = nullcontext()
        else:
            context = ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"),
                                          initializer=init_engine, initargs=(config,))
        with context as pool:
            start = time.perf_counter()
            for n in range(0, len(todo), args.checkpoint):
                batch = todo[n:n + args.checkpoint]
                rows = list(pool.map(infer, batch) if pool else map(infer, batch))
                t = pa.Table.from_pylist(rows, schema=SCHEMA)
                t = t.append_column("image_key", pa.array([keys[r["id"]] for r in rows]))
                part = checkpoints / f"{time.time_ns()}.parquet"
                pq.write_table(t, part.with_suffix(".tmp"), compression="zstd")
                part.with_suffix(".tmp").replace(part)
                finished.update({r["id"]: r for r in rows})
                errors = [r["ocr_error"] for r in rows if r["ocr_error"]]
                elapsed = time.perf_counter() - start
                print(f"{n+len(rows)}/{len(todo)} {elapsed:.1f}s {len(errors)} errors", errors[:1], flush=True)
                if len(errors) == len(rows) and len(rows) > 2:
                    raise RuntimeError("All images in a batch failed. Check input or engine.")
    # Keep the actual model name in exported rows even when --name is a stable file alias.
    t = pa.Table.from_pylist([dict(finished[r["id"]], ocr_variant=variant) for r in records], schema=SCHEMA)
    pq.write_table(t, output.with_suffix(".tmp"), compression="zstd")
    output.with_suffix(".tmp").replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(DETECTORS) + list(CYRILLIC) + ["easy", "easy_int8"], required=True)
    parser.add_argument("--detector", choices=list(DETECTORS), default="v5_mobile",
                        help="Detector to pair with a Metrika Labs Cyrillic recognizer")
    parser.add_argument("--mode", choices=["original", "upscale", "contrast", "sharpen"], default="original")
    parser.add_argument("--input", type=Path, default=Path("data/memes.parquet"))
    parser.add_argument("--output", type=Path, default=Path("results/ocr"))
    parser.add_argument("--queries", type=Path, default=Path("data/queries.parquet"))
    parser.add_argument("--dev-only", action="store_true")
    parser.add_argument("--name")
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8, help="Recognition crop batch")
    parser.add_argument("--checkpoint", type=int, default=32)
    args = parser.parse_args()
    if args.model in CYRILLIC and args.device != "cpu":
        parser.error("The Metrika Labs ONNX comparison uses CPU execution.")
    if args.device == "gpu" and (args.workers != 1 or args.model == "easy_int8"):
        parser.error("Use a single GPU worker. Dynamic EasyOCR INT8 is CPU-only.")
    run(args)


if __name__ == "__main__":
    main()
