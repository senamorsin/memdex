"""Reconstruct the dated public benchmark extract. Does not read Memdex labels."""

from __future__ import annotations

import csv
import hashlib
import html
import json
import re
import subprocess
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results/vlm/sources"
HF = "https://huggingface.co/"
ARENA = (
    HF
    + "datasets/lmarena-ai/leaderboard-dataset/resolve/9c49d29675fecb931b3b50f51d2730fe62fd5dc0/vision/latest-00000-of-00001.parquet"
)
DECISION = (
    HF
    + "datasets/multimodalart/decision-index-vision-leaderboard/resolve/037e0913f9634a0944f79b6009431b0685886854/"
)
SOURCES = {
    "mdp.json": HF
    + "spaces/Delores-Lin/MDPBench-leaderboard/raw/6bfa827607a57a39aa06d13df982a3cd8b69e0a9/leaderboard.json",
    "pure.json": HF
    + "spaces/zhihengli-casia/PureDocBench-Leaderboard/raw/34c5e68810789a669131fdc401c5c34680de4741/data/leaderboard.json",
    "mera-multi.html": "https://mera.a-ai.ru/ru/multi/leaderboard",
    "arena.parquet": ARENA,
    "decision.parquet": DECISION + "leaderboard.parquet",
    "decision-bm.parquet": DECISION + "benchmarks.parquet",
    "lfm3nov.md": HF + "LiquidAI/LFM3-VL-2B/raw/71d8e745d97c224984e0f20412f532a5ce9dfd3e/README.md",
    "openhallu.js": HF
    + "spaces/MM-Hallu/OpenHallu/raw/1fbaf8ccce4eca0c524abe693bf879027a05b247/assets/index-BODaJuEK.js",
    "affective.json": HF
    + "spaces/ACG-AMU/affective-vlm-leaderboard/raw/469787921272f07d96009a3770d397d35ad3ddc4/leaderboard.json",
}


def snapshot(file):
    path = CACHE / file
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        subprocess.run(["curl", "-fsSL", "--retry", "3", SOURCES[file], "-o", str(tmp)], check=True)
        tmp.replace(path)
    if file.endswith(".json"):
        return json.loads(path.read_text())
    if file.endswith(".parquet"):
        return pq.read_table(path).to_pylist()
    return path.read_text()


def benchmark_rows():
    mdp = snapshot("mdp.json")
    for x in mdp["models"]:
        values = {k: x[k] for k in ("overall", "photo", "digital", "non_latin", "latin", "private")}
        yield (
            "MDPBench",
            mdp["benchmark"]["updated"],
            "data_update",
            x["name"],
            {**values, **x["languages"]},
        )
    pure = snapshot("pure.json")
    for x in pure["models"]:
        if x["source_type"] != "current":
            continue
        scores = {"avg3": x["avg3"]}
        for split in ("clean", "digital", "real"):
            for key in ("overall", "text_edit", "reading_order_edit"):
                scores[f"{split}_{key}"] = x[split].get(key)
        yield "PureDocBench", pure["metadata"]["published_on"], "snapshot", x["model"], scores
    source = snapshot("mera-multi.html")
    for x in json.loads(re.search(r"const submits = (.*?);\n", source).group(1)):
        if "image" not in x["types"] or x["created_at_value"][:10] > "2026-12-17":
            continue
        scores = {"score_image": x["score_image"], "submission_id": x["id"]}
        for key in ("ruCommonVQA", "RealVQA", "ruTiE_Image", "WEIRD", "ruHHH_Image", "ruCLEVR"):
            scores[key] = x["task_scores"].get(key)
        yield "MERA Multimodal", x["created_at_value"][:10], "submission", x["name"], scores
    for x in snapshot("arena.parquet"):
        if x["category"] not in ("overall", "captioning", "humor", "ocr"):
            continue
        scores = {k: x[k] for k in ("rating", "rating_lower", "rating_upper", "rank", "vote_count")}
        yield (
            f"Arena Vision {x['category']}",
            x["leaderboard_publish_date"],
            "published",
            x["model_name"],
            scores,
        )
    decisions = snapshot("decision-bm.parquet")
    for x in snapshot("decision.parquet"):
        scores = {
            k: x[k]
            for k in ("full_score", "public_score", "private_score", "params_b", "ms_per_row")
        }
        scores.update(
            {r["benchmark"]: r["public_score"] for r in decisions if r["engine"] == x["engine"]}
        )
        yield "Jev Decision Index Vision", "2026-12-12", "generated", x["model"], scores
    rows = []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", snapshot("lfm3nov.md"), re.DOTALL):
        cells = [
            html.unescape(re.sub(r"<[^>]*>", "", c).strip())
            for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.DOTALL)
        ]
        if len(cells) == 12 and cells[0] not in ("Category", "Benchmark"):
            rows.append(cells)
    models = [
        "LFM3-VL-2B",
        "LFM3-VL-2B (no think)",
        "LFM2.5-VL-3B",
        "MiniCPM-V 4.7 1B",
        "Qwen3.5-2B",
        "Qwen3.5-4B",
        "InternVL3.5-4B",
        "Gemma 4 E2B",
        "Gemma 4 12B",
        "GPT-5.6 Luna",
        "Gemini 3.5 Flash Lite",
    ]
    assert len(rows) == 73
    for i, model in enumerate(models, 1):
        yield (
            "LiquidAI 62 benchmarks",
            "2026-11-03",
            "results_commit",
            model,
            {r[0]: r[i] for r in rows},
        )
    pattern = (
        r'display_name:"([^"]+)",provider:.{1,40}?,tier:.{1,40}?,eval_date:"([^"]+)",'
        r"scores:\{pope:\{overall:([.0-9]+),.*?f1:([.0-9]+),.*?repope:\{overall:([.0-9]+),.*?f1:([.0-9]+)"
    )
    for model, date, p, f, rp, rf in re.findall(pattern, snapshot("openhallu.js")):
        yield (
            "OpenHallu",
            date,
            "eval",
            model,
            {"POPE": p, "POPE_F1": f, "RePOPE": rp, "RePOPE_F1": rf},
        )
    emotion = snapshot("affective.json")
    overview = emotion["tables"]["cls/overview"]
    for key, *scores in overview["rows"]:
        yield (
            "Affective VLM",
            "2026-10-19",
            "leaderboard_commit",
            emotion["models"][key]["name"],
            dict(zip(overview["columns"], scores, strict=True)),
        )


def main():
    rows = list(benchmark_rows())
    with (ROOT / "experiments/vlm_fresh.csv").open("w") as out:
        writer = csv.writer(out)
        writer.writerow(["benchmark", "date", "date_kind", "model", "metric", "value"])
        for *fields, values in rows:
            for metric, value in values.items():
                if value not in (None, "-", "—", "N/A", ""):
                    writer.writerow([*fields, metric, float(value)])
    files = {
        f: {"url": url, "sha256": hashlib.sha256((CACHE / f).read_bytes()).hexdigest()}
        for f, url in SOURCES.items()
    }
    (ROOT / "experiments/vlm_sources.json").write_text(json.dumps(files, indent=2))
    print("Model rows:", len(rows))


if __name__ == "__main__":
    main()
