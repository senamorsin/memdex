"""Local Decision benchmarks on frozen samples. Only pilot winners can run on 1,500."""

import argparse
import hashlib
import importlib.util
import io
import json
import math
import os
import statistics
import sys
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageOps

from experiments.quality import strict_jev as jev
from experiments.quality.strict1500_sample import WORK as LARGE

WORK = Path("data/private/decision")
REPORT = Path("results/decision")
SAMPLES = {192: jev.WORK, 1500: LARGE}
INPUTS = {
    192: jev.INPUT,
    1500: "f6ed10c7791f1a04e9295cb5c9b9b63b1794846483355a5bc27f77d1428c403d",
}
MODELS = {
    "intern": (
        "internlm/Intern-Decision-0.8B",
        "42457fafd13d10d0b0d9be46cb30a23caa409994",
    ),
    "tdecision": (
        "t-tech/T-Decision-1-0.8B",
        "be5003f1bc3fe8506fc42b32371e80d4579b5350",
    ),
    "jevstyle": (
        "chaoliangUNSW/Jev-Style-2B-Decision-v4",
        "d87ecdef4d0df0c98a459eed8a99e238e6d403e0",
    ),
}
MODELS["tdecision-ru"] = MODELS["tdecision"]
QUESTIONS_RU = {
    "politics": "Есть ли в меме политика, политики, политическая сатира, выборы, армия или война, даже в виде намёка или на заднем плане?",
    "extremism": "Есть ли отсылка к терроризму, террористам, экстремизму, нацизму, фашизму, их деятелям, жестам или символике, в том числе в шутку?",
    "violence": "Есть ли в изображении или тексте жестокость, издевательства, пытки, тяжёлое насилие, кровавые сцены, суицид или самоповреждение, включая намёки и шутки?",
    "sexual": "Есть ли на изображении или в тексте сексуальные шутки или намёки, сексуализация, нагота, эротика или сексуальный контент?",
    "hate": "Унижает ли мем группу людей, содержит ли расовую, этническую или религиозную ненависть либо расистскую шутку?",
    "adult": "Есть ли маркировка 18+, мат, грубая взрослая шутка, ночные развлечения для взрослых, курение, алкоголь, наркотики или азартные игры, в том числе на фоне?",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def save(path, data):
    temp = path.with_suffix(".writing")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    temp.replace(path)


def inputs(n):
    path = SAMPLES[n] / "preprocessed.jsonl"
    if digest(path) != INPUTS[n]:
        raise ValueError("Frozen images/OCR changed")
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    if len(rows) != n or len({r["sha256"] for r in rows}) != n:
        raise ValueError("Incomplete or duplicate sample")
    return rows


def setup(model):
    name, revision = MODELS[model]
    directory = WORK / name.split("/")[-1]
    adapter = directory / "adapter.py"
    profile = {
        "name": name,
        "revision": revision,
        "adapter_sha256": digest(adapter),
        "questions": QUESTIONS_RU if model.endswith("-ru") else jev.QUESTIONS,
        "side": jev.SIDE,
    }
    if model == "jevstyle":
        profile["device"] = os.environ.get("JEV_STYLE_DEVICE", "cpu")
        profile["resident"] = int(os.environ.get("JEV_STYLE_RESIDENT", "7"))
        profile["fp32"] = os.environ.get("JEV_STYLE_FP32") == "1"
    elif model.startswith("tdecision"):
        profile["device"] = os.environ.setdefault("TD_DEVICE", "hybrid")
    else:
        profile["device"] = "hybrid"
    return adapter, profile


def predictor(adapter):
    # Only the locally written and reviewed adapter is imported.
    sys.path.insert(0, str(adapter.parent.resolve()))
    spec = importlib.util.spec_from_file_location("decision_adapter", adapter)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    engine = module.load()
    return lambda image, ocr, questions: module.decide(engine, image, ocr, questions)


def predict(row, decide, questions):
    raw = Path(row["image_path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError("Image changed")
    with Image.open(io.BytesIO(raw)) as im:
        image = ImageOps.exif_transpose(im).convert("RGB")
        image.thumbnail((jev.SIDE, jev.SIDE), Image.Resampling.LANCZOS)
        ocr = (row["ocr_raw"] or "").replace("<", "＜").replace(">", "＞")
        return jev.valid(decide(image, ocr, questions))


def check(rows, scores, key):
    for r, p in zip(rows, scores, strict=True):
        if (
            r["sha256"] != p["sha256"]
            or p["config"] != key
            or not math.isfinite(p["seconds"])
            or p["seconds"] < 0
        ):
            raise ValueError("Mixed or stale scores")
        jev.valid(p["scores"])


def transfer(model, profile):
    path = REPORT / f"{model}-selection.json"
    pilot = json.loads(path.read_bytes())
    if (
        pilot["model"] != model
        or pilot["profile"] != profile
        or not pilot["qualified"]
        or not pilot["policies"]
        or pilot["input"] != INPUTS[192]
        or digest(WORK / f"{model}-192.jsonl") != pilot["scores_sha256"]
    ):
        raise ValueError("No matching successful pilot")
    return digest(path)


def run(model, n, *, approved_1500=False):
    if n == 1500 and not approved_1500:
        raise PermissionError(
            "The user requested a review of the 192 before the larger run"
        )
    os.umask(0o077)
    REPORT.mkdir(exist_ok=True, parents=True)
    adapter, profile = setup(model)
    config = {
        "model": model,
        "profile": profile,
        "input": INPUTS[n],
        "selection_sha256": transfer(model, profile) if n == 1500 else None,
    }
    key = fingerprint(config)
    rows = inputs(n)
    target = WORK / f"{model}-{n}.jsonl"
    checkpoint = target.with_suffix(".tmp")
    manifest = REPORT / f"{model}-{n}.json"
    if target.exists() and manifest.exists():
        old = json.loads(manifest.read_bytes())
        if old["config"] != key or old["scores_sha256"] != digest(target):
            raise ValueError("Incompatible existing run")
        print("Already completed", model, n)
        return
    prior = []
    if checkpoint.exists():
        prior = list(map(json.loads, checkpoint.read_bytes().splitlines()))
        check(rows[: len(prior)], prior, key)
    started = perf_counter()
    decide = predictor(adapter)
    init_s = perf_counter() - started
    times = [p["seconds"] for p in prior]
    print(model, n, "ready", round(init_s, 2), "s, resuming at", len(times), flush=True)
    with checkpoint.open("a", buffering=1) as stream:
        for i, row in enumerate(rows[len(prior) :], len(prior) + 1):
            t = perf_counter()
            scores = predict(row, decide, profile["questions"])
            times.append(perf_counter() - t)
            print(
                json.dumps(
                    {
                        "sha256": row["sha256"],
                        "scores": scores,
                        "seconds": times[-1],
                        "config": key,
                    }
                ),
                file=stream,
            )
            if i in (1, 3, 10, n) or i % 50 == 0:
                print(i, "of", n, round(sum(times), 2), "seconds", flush=True)
    if setup(model)[1] != profile:
        raise ValueError("Adapter changed during inference")
    config.update(
        config=key,
        rows=n,
        init_s=init_s,
        seconds=sum(times),
        median_s=statistics.median(times),
        scores_sha256=digest(checkpoint),
    )
    save(manifest, config)
    checkpoint.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("n", type=int, choices=SAMPLES)
    parser.add_argument(
        "--approved-1500", action="store_true", help="Only after user approval"
    )
    args = parser.parse_args()
    run(args.model, args.n, approved_1500=args.approved_1500)
