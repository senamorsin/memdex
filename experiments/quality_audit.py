"""Reproducible, metadata-only review priority audit for visible indexed images.

Does not read search logs, user data or image pixels. No quality labels inferred.
"""

import collections
import concurrent.futures
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, UnidentifiedImageError

OUT = Path("results/planning")
INDEX = Path("data/full/indexed.parquet")
FACETS = Path("data/full/facets.parquet")
PHASH_THRESHOLD = 6
MIN_DIMENSION = 256
LOW_OCR_CONFIDENCE = 0.5


def image_header(row):
    try:
        with Image.open(row["image_path"]) as image:
            return image.width, image.height, None
    except (OSError, ValueError, UnidentifiedImageError):
        return None, None, "unreadable_header_or_missing"


def main():
    facets = pq.read_table(FACETS).to_pylist()
    visible = {r["id"]: r for r in facets if r.get("visible") is True}
    if len(visible) != sum(r.get("visible") is True for r in facets):
        raise ValueError("Duplicate visible facet IDs")
    fields = [
        "id",
        "image_path",
        "sha256",
        "phash",
        "ocr_raw",
        "ocr_status",
        "ocr_confidence",
        "ocr_blocks",
        "ocr_error",
        "caption",
        "meaning",
        "use_cases",
        "tags",
        "language",
        "vlm_status",
    ]
    rows = [
        r
        for r in pq.read_table(INDEX, columns=fields).to_pylist()
        if r["id"] in visible
    ]
    if len(rows) != len(visible) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Visible IDs do not map one-to-one to the indexed corpus")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        dimensions = list(pool.map(image_header, rows, chunksize=64))
    hashes = np.array([int(r["phash"], 16) for r in rows], dtype=np.uint64)
    near = np.zeros(len(rows), dtype=bool)
    near_pairs = 0
    for i, current in enumerate(hashes):
        hits = np.flatnonzero(
            np.bitwise_count(hashes[i + 1 :] ^ current) <= PHASH_THRESHOLD
        )
        if hits.size:
            near[i] = True
            near[i + 1 + hits] = True
            near_pairs += len(hits)
    sha_counts = collections.Counter(r["sha256"] for r in rows)
    output = []
    for i, (row, (width, height, image_error)) in enumerate(zip(rows, dimensions)):
        conf = row["ocr_confidence"]
        flags = []
        if image_error:
            flags.append("image_header_error")
        elif min(width, height) < MIN_DIMENSION:
            flags.append("small_image")
        if row["ocr_status"] not in ("ok", "no_text"):
            flags.append("ocr_processing_error")
        if row["ocr_status"] == "ok" and conf is not None and conf < LOW_OCR_CONFIDENCE:
            flags.append("low_ocr_confidence")
        if sha_counts[row["sha256"]] > 1:
            flags.append("duplicate_sha256")
        if near[i]:
            flags.append("similar_phash")
        output.append(
            dict(
                id=row["id"],
                width=width,
                height=height,
                image_header_status=image_error or "ok",
                ocr_status=row["ocr_status"],
                ocr_confidence=conf,
                ocr_blocks_count=len(row["ocr_blocks"] or []),
                review_priority=len(flags),
                review_reasons=flags,
            )
        )
    confs = np.array(
        [
            r["ocr_confidence"]
            for r in rows
            if r["ocr_status"] == "ok"
            and r["ocr_confidence"] is not None
            and np.isfinite(r["ocr_confidence"])
        ],
        dtype=float,
    )
    reasons = collections.Counter(f for r in output for f in r["review_reasons"])
    split = collections.Counter(r["ocr_status"] for r in rows)
    shortest = [min(width, height) for width, height, err in dimensions if err is None]
    sizes = {
        "short_side_min": min(shortest),
        "short_side_p10": float(np.percentile(shortest, 10)),
        "short_side_median": float(np.median(shortest)),
        "short_side_below_256": sum(n < 256 for n in shortest),
        "aspect_ratio_above_5": sum(
            max(w, h) / min(w, h) > 5
            for w, h, err in dimensions
            if err is None and min(w, h) > 0
        ),
        "header_failures": sum(bool(err) for _, _, err in dimensions),
    }
    summary = {
        "visible_images": len(rows),
        "facet_rows_total": len(facets),
        "ocr_status": dict(split),
        "ocr_confidence_count": len(confs),
        "ocr_confidence_quantiles": {
            f"p{p}": float(np.percentile(confs, p)) for p in (10, 50, 90)
        }
        if len(confs)
        else {},
        "ocr_no_text_is_not_failure": True,
        "image_sizes": sizes,
        "near_phash_pairs_at_distance_at_most_6": int(near_pairs),
        "review_flags_image_counts": {
            flag: reasons[flag]
            for flag in (
                "image_header_error",
                "small_image",
                "ocr_processing_error",
                "low_ocr_confidence",
                "duplicate_sha256",
                "similar_phash",
            )
        },
        "priority_distribution": dict(
            collections.Counter(r["review_priority"] for r in output)
        ),
        "facets_populated": {
            field: sum(bool(v.get(field)) for v in visible.values())
            for field in ("audience", "mood", "templates", "review")
        },
        "adult_known": sum(v.get("adult") is not None for v in visible.values()),
        "metadata_populated": {
            field: sum(bool(r.get(field)) for r in rows)
            for field in (
                "ocr_raw",
                "caption",
                "meaning",
                "use_cases",
                "tags",
                "language",
            )
        },
        "vlm_status": dict(collections.Counter(r["vlm_status"] for r in rows)),
        "settings": {
            "image_min_dimension": MIN_DIMENSION,
            "ocr_confidence_below": LOW_OCR_CONFIDENCE,
            "phash_distance_at_most": PHASH_THRESHOLD,
            "workers": 2,
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pylist(output),
        OUT / "quality_priorities.parquet",
        compression="zstd",
    )
    (OUT / "quality_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    report = f"""# Аудит сигналов и технических проблем

Проверены {len(rows)} доступных изображений из {len(facets)} строк facets. Аудит запущен командой `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m experiments.quality_audit`.

В API сохраняется поисковый запрос, режим, статус, время и ID предложенных результатов. Это показ результатов, а не наблюдение выбора или оценки. Избранное хранится в браузере; отдельного события сохранения, скачивания или пользовательской оценки в серверном журнале нет. Приватный журнал при аудите не открывался.

Таблица quality_priorities.parquet содержит ID, размеры, статус OCR, среднюю уверенность, число блоков и поводы проверки. Приоритет — число перечисленных технических сигналов; он не оценивает смешное, полезное или понравившееся пользователю. Равные веса и пороги заданы для сортировки очереди и не откалиброваны на человеческой разметке.

Сигналы: неоткрываемый заголовок; сторона изображения меньше {MIN_DIMENSION} пикселей; ошибка OCR; средняя уверенность OCR ниже {LOW_OCR_CONFIDENCE}; совпадение SHA256; pHash на расстоянии не более {PHASH_THRESHOLD}. Для pHash обнаружено {near_pairs} пар, это кандидаты, а не подтверждённые дубликаты. Разные шутки на одном шаблоне могут иметь близкий pHash.

Размеры и случаи для проверки: {sizes}. Частоты всех сигналов: {summary["review_flags_image_counts"]}. Доступность полей OCR и VLM: {summary["metadata_populated"]}. Метки аудитории, шаблона и настроения заполнены соответственно у {summary["facets_populated"]["audience"]}, {summary["facets_populated"]["templates"]} и {summary["facets_populated"]["mood"]} изображений.

Статусы OCR: {dict(split)}. Квантили уверенности среди успешно распознанных изображений: {summary["ocr_confidence_quantiles"]}. Отсутствие текста само по себе не считается ошибкой. Уверенность не заменяет CER/WER и может быть высокой при ошибочной транскрипции. Разметки юмора в этих данных не обнаружено.

Заголовки изображений проверены без полной декодировки пикселей. Поэтому целостность изображения и визуальную читабельность подтвердить нельзя. Из-за автоматического происхождения описаний и фасетов признаки могут содержать ошибки. Предварительные признаки и гипотезы требуют просмотра человеком; данные автоматически не удаляются.
"""
    (OUT / "quality_audit.md").write_text(report)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
