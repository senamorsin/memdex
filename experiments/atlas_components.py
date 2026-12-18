"""Export saved OCR and captioning experiments. Does not read queries, gold text or weights."""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
OCR, VLM, FULL = (ROOT / "results" / x for x in ("ocr", "vlm", "full"))
OUT = ROOT / "results/atlas/components.json"
FRESH = EXP / "ocr/fresh"
MODES = {
    "original": "оригинал",
    "contrast": "CLAHE по яркости, 8×8, clipLimit 2",
    "sharpen": "нерезкая маска, σ 1,2, вес 0,6",
    "upscale": "бикубическое увеличение ×1,5",
}
# Display names, GGUF quantization, projector (when documented), sampled VRAM in MiB.
GENERATORS = {
    "qwen3-vl:4b-instruct-q4_K_M": ("Qwen3-VL-4B-Instruct", "Q4_K_M", None, 5623),
    "unsloth/Qwen3.5-2B-GGUF": ("Qwen3.5-2B", "Q4_K_M", "F16", 2731),
    "LiquidAI/LFM3-VL-2B-GGUF": ("LiquidAI LFM3-VL-2B", "QAD-Q4_0", "Q8_0", 1851),
}


def rel(path):
    return str(path.relative_to(ROOT))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cast(x):
    if not x:
        return None
    for converter in (int, float):
        try:
            return converter(x)
        except ValueError:
            pass
    return x


def rows(path):
    with path.open(encoding="utf-8", newline="") as src:
        return [{k: cast(v) for k, v in row.items()} for row in csv.DictReader(src)]


def by_variant(path):
    data = rows(path)
    by_id = {r["variant"]: r for r in data}
    if len(by_id) != len(data):
        raise ValueError(f"Duplicate variant in {path}")
    return by_id


def latency(ms):
    return dict(
        mean_ms=statistics.mean(ms),
        median_ms=statistics.median(ms),
        p95_ms=float(np.percentile(ms, 95)),
    )


def ocr_config(path):
    cfg = read(path)
    model = cfg["model"]
    mode, side, device = cfg["mode"], cfg["limit"], cfg["device"]
    quant, size, source = "FP32", None, None
    if model.startswith("easy"):
        detector, recognizer, engine = (
            "CRAFT (craft_mlt_25k)",
            "cyrillic_g2 (ru, en)",
            "EasyOCR / PyTorch",
        )
        if model == "easy_int8":
            quant = "Dynamic INT8"
        pair = f"EasyOCR {cfg['libraries']['easyocr']} {detector} + {recognizer}"
    else:
        prefixes = {f.split("/")[0] for f in cfg["models"]}
        (detector,) = [k for k in prefixes if k.endswith("_det")]
        (recognizer,) = prefixes - {detector}
        engine = "PaddleOCR / PaddlePaddle"
        source = "PaddlePaddle/" + recognizer
        if model.startswith("cyr_"):
            engine += " + ONNX Runtime"
            original = read(FRESH / "weights.json")[model.split("_")[1]]
            source = original["repo"]
            info = original["files"]["inference.onnx"]
            size = info["size"]
            if model.endswith(("_dynamic", "_int8")):
                kind = model.split("_")[-1]
                info = read(FRESH / f"conversion_{kind}.json")
                size = info["bytes"]
                quant = (
                    "Dynamic MatMul INT8" if kind == "dynamic" else "Static QDQ INT8"
                )
            assert info["sha256"] == cfg["models"][f"{recognizer}/inference.onnx"]
        pair = f"{detector} + {source}"
    return {
        "name": f"{pair} · {quant} · {side} px · {MODES[mode]} · {device.upper()}",
        "engine": engine,
        "device": device,
        "detector": detector,
        "recognizer": recognizer,
        "recognizer_source": source,
        "recognizer_bytes": size,
        "quantization": quant,
        "preprocess": mode,
        "side": side,
        "config": rel(path),
        **{
            k: cfg[k]
            for k in ("batch", "workers", "threads", "libraries", "det_params")
        },
    }


def ocr_run(path):
    table = pq.read_table(
        path, columns=["id", "ocr_variant", "ocr_status", "ocr_confidence", "ocr_ms"]
    )
    n = len(table)
    assert pc.count_distinct(table["id"]).as_py() == n
    (variant,) = table["ocr_variant"].unique().to_pylist()
    status = Counter(table["ocr_status"].to_pylist())
    assert status.keys() <= {"ok", "no_text", "error"}
    assert n - table["ocr_confidence"].null_count == status["ok"]
    return {
        "variant": variant,
        "file": rel(path),
        "n": n,
        "ok": status["ok"],
        "no_text": status["no_text"],
        "error": status["error"],
        "mean_confidence_ok": pc.mean(table["ocr_confidence"]).as_py(),
        **latency(table["ocr_ms"].to_pylist()),
    }


def ocr_validation():
    tables = {
        k: by_variant(OCR / f"{k}.csv")
        for k in ("dev", "test", "boxes_dev", "boxes_test")
    }
    paths = sorted(OCR.glob("*.parquet"))
    assert all(set(t) == {p.stem for p in paths} for t in tables.values())
    for p in paths:
        metrics = {k: t[p.stem] for k, t in tables.items()}
        all100 = ocr_run(p)
        assert all100["variant"] == p.stem and all100["n"] == 100
        for split, n in (("dev", 60), ("test", 40)):
            text, boxes = metrics[split], metrics["boxes_" + split]
            assert n == text["images"] == boxes["images"]
            assert text["blocks"] == boxes["blocks"]
            assert split == text["split"] == boxes["split"]
        yield dict(
            variant=p.stem,
            **ocr_config(p.with_suffix(".json")),
            **metrics,
            all100=all100,
        )


def ocr_full():
    for p in (FULL, FULL / "cyr_small", FULL / "cyr_medium"):
        summary = ocr_run(p / "ocr.parquet")
        log = p / "ocr_runs.jsonl"
        runs = [json.loads(line) for line in log.read_text().splitlines()]
        final = runs[-1]
        assert (
            final["manifest"] == "data/full/memes.parquet"
            and final["rows"] == summary["n"]
        )
        assert all(final[k] == summary[k] for k in ("ok", "no_text", "error"))
        seconds = sum(r["seconds"] for r in runs)
        yield dict(
            **summary,
            **ocr_config(p / "ocr.json"),
            log=rel(log),
            sessions=len(runs),
            active_s=seconds,
            amortized_ms=1000 * seconds / summary["n"],
        )


def field_counts(table):
    """Count filled fields in Arrow. No output strings are exported."""
    counts = {}
    for key in (
        "caption",
        "meaning",
        "use_cases",
        "mood",
        "topics",
        "audience",
        "tags",
        "synthetic_queries",
        "safety_labels.flags",
    ):
        if key in ("caption", "meaning"):
            lengths = pc.utf8_length(pc.utf8_trim_whitespace(table[key]))
        elif key == "safety_labels.flags":
            lengths = pc.list_value_length(
                pc.struct_field(table["safety_labels"], "flags")
            )
        else:
            lengths = pc.list_value_length(table[key])
        counts[key] = pc.sum(pc.greater(lengths, 0)).as_py() or 0
    return counts


def vlm_run(p):
    cfg = read(p.with_suffix(".config.json"))
    stats = read(p.with_suffix(".stats.json"))
    model, quant, projector, vram = GENERATORS[cfg["model"]]
    data = pq.read_table(p)
    n = len(data)
    assert n == stats["n"] == pc.count_distinct(data["id"]).as_py()
    assert stats["ok"] == pc.sum(pc.equal(data["vlm_status"], "ok")).as_py()
    assert stats["retries"] == pc.sum(data["attempts"]).as_py() - n
    ms = data["vlm_ms"].to_pylist()
    assert math.isclose(stats["amortized_ms"], statistics.mean(ms))
    assert math.isclose(stats["total_s"], sum(ms) / 1000)
    ocr, ocr_ms = None, None
    if cfg["ocr"]:
        upstream = ocr_run(ROOT / cfg["ocr"])
        assert upstream["n"] == n
        ocr, ocr_ms = upstream["variant"], upstream["mean_ms"]
    # Keep the column definitions used by experiments/vlm_runtime.py for all runs.
    ok = data.filter(pc.equal(data["vlm_status"], "ok"))
    runtime = dict(
        variant=p.stem,
        n=n,
        ok=stats["ok"],
        retries=stats["retries"],
        tokens_input_mean=pc.mean(ok["prompt_tokens"]).as_py(),
        tokens_final_mean=pc.mean(ok["tokens"]).as_py(),
        vlm_total_s=stats["total_s"],
        vlm_all_ms=stats["amortized_ms"],
        single_job_median_ms=stats["median_latency_ms"],
        single_job_p95_ms=stats["p95_latency_ms"],
        ocr_ms=ocr_ms,
        estimated_serial_ms=stats["amortized_ms"] + (ocr_ms or 0),
    )
    if n == 100:
        last = statistics.mean(ms[20:])
        hours_per_ms = 30_000 / 3_600_000
        runtime.update(
            first_20_s=sum(ms[:20]) / 1000,
            vlm_last_80_ms=last,
            projected_vlm_last80_30000_h=last * hours_per_ms,
            projected_vlm_all_30000_h=stats["amortized_ms"] * hours_per_ms,
        )
    else:
        # Production OCR was parallel. Summing per-job OCR with per-batch VLM is misleading.
        del runtime["estimated_serial_ms"]
    prompt = "short" if p.stem.endswith("_ocr_v160") else "full"
    return {
        "variant": p.stem,
        "name": f"{model} {quant}",
        "model": model,
        "file": rel(p),
        "quantization": quant,
        "projector": projector,
        "vram_sample_mib": vram,
        "weights_id": cfg["model"],
        "weights": cfg["weights"],
        "prompt": prompt,
        "ocr_variant": ocr,
        "config": rel(p.with_suffix(".config.json")),
        **{
            key: cfg[key]
            for key in (
                "max_side",
                "max_visual_tokens",
                "parallel",
                "llama_cpp",
                "options",
            )
        },
        "stats": stats,
        "runtime": runtime,
        "nonempty": field_counts(data),
        "attempt_histogram": dict(
            sorted(Counter(data["attempts"].to_pylist()).items())
        ),
    }


def vlm_validation():
    runtime = by_variant(VLM / "runtime.csv")
    reviews = {}
    for r in rows(EXP / "vlm_review_summary.csv"):
        v, field = r.pop("variant"), r.pop("field")
        n = r["n0"] + r["n1"] + r["n2"]
        assert n == 15 and round((r["n1"] + 2 * r["n2"]) / n, 4) == r["mean"]
        reviews.setdefault(v, {})[field] = dict(n=n, **r)
    paths = sorted(VLM.glob("*.parquet"))
    assert set(reviews) <= set(runtime) <= {p.stem for p in paths}
    for p in paths:
        record = vlm_run(p)
        assert record["stats"]["n"] == 100
        if p.stem in runtime:
            for k, old in runtime[p.stem].items():
                new = record["runtime"][k]
                if new != old and not math.isclose(new, old, abs_tol=0.000501):
                    raise ValueError(f"{p.stem} {k} differs from runtime.csv")
        record["review"] = reviews.get(p.stem)
        record["runtime_in_csv"] = p.stem in runtime
        yield record


def extras():
    result = {}
    files = {
        "confidence_dev": "confidence_dev",
        "language_dev": "fresh/dev",
        "pilot_dev": "fresh/pilot/dev",
        "paired_dev": "fresh/paired_dev",
        "paired_small_dev": "fresh/paired_small_dev",
        "latency_dev": "fresh/latency_dev",
        "latency_medium_dev": "fresh/latency_medium_dev",
        "latency_deltas_dev": "fresh/latency_deltas_dev",
    }
    for key, filename in files.items():
        result[key] = rows(OCR / f"{filename}.csv")
    timed = rows(OCR / "timing_dev.csv")
    result["timing_dev"] = []
    for mode in MODES:
        runs = [r for r in timed if r["mode"] == mode]
        assert len(runs) == len({r["id"] for r in runs}) == 60
        result["timing_dev"].append(
            dict(
                variant=f"v5_mobile_{mode}_512_cpu",
                mode=mode,
                images=len(runs),
                unchanged=sum(r["unchanged"] == "True" for r in runs),
                **latency([r["ms"] for r in runs]),
            )
        )
    result["conversions"] = [
        read(FRESH / f"conversion_{k}.json") for k in ("dynamic", "int8")
    ]
    result["vlm_repeat20"] = [
        read(p) for p in sorted((VLM / "repeat20").glob("*.comparison.json"))
    ]
    result["sources"] = {key: rel(OCR / f"{name}.csv") for key, name in files.items()}
    result["sources"].update(
        timing_dev=rel(OCR / "timing_dev.csv"),
        conversions="experiments/ocr/fresh/conversion_{dynamic,int8}.json",
        vlm_repeat20="results/vlm/repeat20/*.comparison.json",
    )
    return result


NOTES = {
    "scope": "Поиск и реранжирование учитываются отдельно. Пустое значение означает отсутствие измерения или неприменимость.",
    "units": "CER, WER и доли даны в единицах, время в мс, с или ч по суффиксу. Скорости OCR и VLM измерены при разной фоновой нагрузке.",
    "ocr": "CER и WER делят сумму правок Левенштейна на длину всех эталонов после NFKC и свёртки пробелов. Вставки на пустых эталонах учитываются. Folded дополнительно приводит к нижнему регистру и заменяет ё на е.",
    "blocks": "В dev и test missed_rate измеряет потери текста. Сходство с фрагментом OCR должно быть от 0,6, для блока до трёх символов требуется точное совпадение. В boxes_dev и boxes_test missed_rate означает покрытие менее 10% площади ручного прямоугольника. Zero и under_quarter дают числа блоков с нулевым покрытием и покрытием ниже 25%.",
    "ocr_counts": "no_text_gt означает пустой эталон, no_text_fp — надпись при пустом эталоне, missed_images — пустой ответ для надписи. В all100 и full no_text означает отсутствие найденного текста. Mean_confidence_ok усредняет средние уверенности по изображениям со статусом ok.",
    "ocr_hardware": "Paddle работает на CPU. В проверке PaddlePaddle GPU 3.0.0 CUDA 12.6 на RTX 5060 Laptop две контрольные надписи дали пустой ответ. EasyOCR сравнивался в FP32 на GPU и с частичной динамической квантизацией INT8 на CPU. Вариант v5 mobile 384 использовал один поток, остальные два.",
    "ocr_extra": "Проверки порогов confidence_dev фильтруют уже полученные блоки, их времена относятся к исходному OCR. Pilot_dev и timing_dev повторяют те же изображения. В language_dev подгруппы ru и en исключают девять пустых эталонов.",
    "paired": "В paired_dev, paired_small_dev и latency_deltas_dev разность равна варианту минус baseline. Интервалы 95% получены 10 000 парных бутстрэп-выборок по 60 изображениям dev. Измерения задержек сравниваются внутри серии на ядрах 2 и 3 Ryzen 7 260. На кадр сделано три повтора в latency_dev и два в latency_medium_dev.",
    "vlm": "Десять прогонов по 100 картинкам. Vlm_all_ms делит время пакетов на число изображений. Single_job включает ожидание в очереди. Повторные попытки включены. Время подготовки OCR учитывается отдельно. Estimated_serial_ms суммирует среднее время OCR и VLM без перекрытия. Прогнозы на 30 тысяч касаются только VLM.",
    "vlm_windows": "Для 20 слотов first_20_s описывает первый пакет, vlm_last_80_ms — четыре последующих. Два запуска с 12 слотами выполнены в два этапа, 92 и 8 изображений. Для них срез по 20 строкам пересекает границу пакета. Для всех десяти сравнимы времена полного прохода. Vram_sample_mib — разовое наблюдение на семейство модели, пик неизвестен.",
    "vlm_review": "Один ИИ-рецензент оценил обезличенные ответы трёх моделей при одинаковом OCR на одних и тех же 15 мемах dev. Для caption_grade и meaning_grade 0 означает непригодный ответ, 1 частично верный, 2 точный. Оценки для test отсутствуют.",
    "vlm_coverage": "Nonempty считает непустые строки и списки. Валидность JSON и непустые поля не показывают достоверность содержания. Пустые safety_labels.flags не гарантируют безопасность. Gemma 4 E2B не запускалась и в число моделей не включена.",
    "full": "Полный корпус без эталонной оценки. В full.ocr active_s складывает длительности обработки обновлений манифеста без ожидания загрузки. Amortized_ms делит active_s на размер корпуса с учётом параллелизма. Mean_ms усредняет время отдельных задач. У VLM две записи восстановлены при повторном прогоне с изменённой подсказкой без OCR.",
}


def main():
    ocr, vlm = list(ocr_validation()), list(vlm_validation())
    full = dict(
        ocr=list(ocr_full()),
        vlm=[vlm_run(p) for p in sorted((FULL / "vlm").glob("*.parquet"))],
    )
    assert len(ocr) == 26 and len(vlm) == 10 and len(full["vlm"]) == 1
    assert {row["n"] for row in full["ocr"]} == {full["vlm"][0]["stats"]["n"]}
    assert {r["ocr_variant"] for r in vlm} <= {r["variant"] for r in ocr} | {None}
    sources = {
        "ocr": [
            f"results/ocr/{k}.csv" for k in ("dev", "test", "boxes_dev", "boxes_test")
        ],
        "ocr_models": "experiments/ocr/fresh/weights.json",
        "vlm": [
            "results/vlm/runtime.csv",
            "results/vlm/*.stats.json",
            "results/vlm/*.parquet",
        ],
        "review": [
            "experiments/vlm_review_summary.csv",
            "experiments/vlm_review_protocol.md",
        ],
        "methods": [
            "experiments/ocr/README.md",
            "experiments/ocr/fresh.md",
            "experiments/vlm.md",
            "experiments/vlm_runtime.py",
            "experiments/vlm_review.md",
        ],
        "external_benchmarks_only": [
            "experiments/ocr/fresh/evidence.json",
            "experiments/vlm_fresh.csv",
            "experiments/openvlm_small.csv",
            "experiments/vlm_sources.json",
        ],
    }
    data = dict(
        ocr=ocr, vlm=vlm, extra=extras(), full=full, notes=NOTES, sources=sources
    )
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    OUT.parent.mkdir(exist_ok=True, parents=True)
    OUT.write_text(payload, encoding="utf-8")
    print(
        f"{rel(OUT)}  validation {len(ocr)} OCR / {len(vlm)} VLM  full {len(full['ocr'])} OCR / {len(full['vlm'])} VLM"
    )


if __name__ == "__main__":
    main()
