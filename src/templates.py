"""Annotate named meme templates from reviewed examples and strong geometric matches.

Use --scan to update the resumable candidate file for new images, then
--include-geometry to merge and publish the verified and automatic labels.
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from threading import local

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("ARROW_NUM_THREADS", "2")

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SOURCE = Path("data/full/indexed.parquet")
OUTPUT = Path("data/full/templates.parquet")

# IDs were checked against the images during earlier contact-sheet reviews.
# Evidence says what was seen. It does not imply a full-corpus visual audit.
REVIEWED = {
    "d4a4a1b15db3270fb7195eae4": (
        "Change My Mind",
        "Человек за столом с надписью «Change My Mind»",
    ),
    "d66b8aba86a69f366542d899a": ("Gru's Plan", "Четыре кадра с Грю и его планом"),
    "d7f5a3127744365ea2001a28c": ("Inhaling Seagull", "Чайка глубоко вдыхает и кричит"),
    "d22e489d304ab31372d5a03e5": (
        "Change My Mind",
        "Мужчина сидит за столом с надписью «Change My Mind»",
    ),
    "db66886d9bb3ef7b7ea122d25": (
        "Panik Kalm Panik",
        "Три панели с изображением тревоги и спокойствия",
    ),
    "d2e1bb02b1079928c9ac7b002": (
        "Running Away Balloon",
        "Человечек тянется к воздушному шару",
    ),
    "ddb1ce116dcdf474f06ac4e0f": (
        "Расширяющийся мозг",
        "Панели с постепенно светящимся мозгом",
    ),
    "dc1fd510438e12de005b9b868": (
        "Panik Kalm Panik",
        "Три панели с изображением тревоги и спокойствия",
    ),
    "d654bdd2ee8d9987330f76a54": (
        "Шо, опять?",
        "Волк из «Жил-был пёс» и подпись «Шо? Опять?»",
    ),
    "d9f254714806974551296eac6": (
        "Не факт",
        "Суровая птица на чёрном фоне и подпись «Не факт»",
    ),
    "d231ecfbc4e9aa4d43b44810c": (
        "Не факт",
        "Суровая птица на чёрном фоне и подпись «Не факт»",
    ),
    "d64c8ecec277bb5313ecb129c": (
        "Расширяющийся мозг",
        "Четыре варианта ответа и постепенно светящийся мозг",
    ),
    "dfe980104a9ae6507f4cca4b9": (
        "Скуби-Ду: разоблачение",
        "Фред снимает маску и обнаруживает себя",
    ),
    "d375c20047f90beb6d12ae75b": (
        "Сильный Доге и Чимс",
        "Сильный и маленький пёс показывают контраст",
    ),
    "da3875e7a04b098751757fcec": (
        "Клянись",
        "Собака смотрит искоса с подписью «Клянись»",
    ),
}


FEATURES = Path("artifacts/indexes/template_orb")
CANDIDATES = Path("data/full/templates_candidates.jsonl")


def image_features(path):
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    h, w = img.shape
    scale = min(1.0, 700.0 / max(h, w))
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    kp, desc = cv2.ORB_create(
        nfeatures=500, edgeThreshold=15, fastThreshold=12
    ).detectAndCompute(img, None)
    if desc is None:
        return None
    return kp, desc, img.shape


def build_features(cache):
    """Keep local keypoint coordinates, descriptors and provenance only."""
    from hashlib import sha256

    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    FEATURES.mkdir(exist_ok=True, parents=True)
    metadata = []
    arrays = {}
    for entry in json.loads((cache / "catalog.json").read_text()):
        key = entry["id"]
        if not key.isdecimal():
            raise ValueError("Unexpected template ID")
        path = cache / (key + ".img")
        feat = image_features(path)
        if feat:
            points, descriptors, shape = feat
            arrays["points" + key] = np.float32([p.pt for p in points])
            arrays["features" + key] = descriptors
            metadata.append(
                {
                    **entry,
                    "sha256": sha256(path.read_bytes()).hexdigest(),
                    "shape": shape,
                }
            )
    if not metadata:
        raise ValueError("Empty ORB catalogue")
    np.savez_compressed(FEATURES / "orb.npz", **arrays)
    (FEATURES / "references.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n"
    )


def scan():
    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    catalog = json.loads((FEATURES / "references.json").read_text())
    refs = []
    with np.load(FEATURES / "orb.npz", allow_pickle=False) as arrays:
        for entry in catalog:
            key = entry["id"]
            refs.append(
                (
                    entry,
                    arrays["points" + key],
                    arrays["features" + key],
                    entry["shape"],
                )
            )
    if not refs:
        raise RuntimeError("No reference images")
    print("references", len(refs), flush=True)
    descriptors = np.concatenate([r[2] for r in refs])
    offsets = np.cumsum([0] + [len(r[2]) for r in refs])
    thread = local()

    def match(row):
        feat = image_features(row["image_path"])
        if feat is None:
            return {"id": row["id"], "matches": []}
        kp, desc, shape = feat
        if not hasattr(thread, "matcher"):
            thread.matcher = cv2.FlannBasedMatcher(
                {
                    "algorithm": 6,
                    "table_number": 10,
                    "key_size": 18,
                    "multi_probe_level": 1,
                },
                {"checks": 64},
            )
            thread.matcher.add([descriptors])
            thread.matcher.train()
        matches = thread.matcher.knnMatch(desc, k=2)
        groups = {}
        for pair in matches:
            if len(pair) != 2 or pair[0].distance >= 0.78 * pair[1].distance:
                continue
            m = pair[0]
            idx = int(np.searchsorted(offsets, m.trainIdx, side="right") - 1)
            if idx >= len(refs):
                continue
            groups.setdefault(idx, []).append(
                (m.queryIdx, m.trainIdx - int(offsets[idx]))
            )
        found = []
        for idx, mm in groups.items():
            if len(mm) < 14:
                continue
            entry, refkp, _, refshape = refs[idx]
            points_ref = np.float32([refkp[j] for i, j in mm])
            points_img = np.float32([kp[i].pt for i, j in mm])
            try:
                H, mask = cv2.findHomography(points_ref, points_img, cv2.RANSAC, 4)
                if H is None:
                    continue
                keep = mask.ravel().astype(bool)
                count = int(keep.sum())
                if count < 12 or count / len(mm) < 0.65:
                    continue
                a = cv2.contourArea(cv2.convexHull(points_ref[keep])) / (
                    refshape[0] * refshape[1]
                )
                b = cv2.contourArea(cv2.convexHull(points_img[keep])) / (
                    shape[0] * shape[1]
                )
                if a < 0.025 or b < 0.012:
                    continue
                found.append(
                    {
                        "template": entry["name"],
                        "url": entry["url"],
                        "inliers": count,
                        "ratio": round(count / len(mm), 3),
                        "ref_coverage": round(a, 3),
                        "image_coverage": round(b, 3),
                    }
                )
            except cv2.error:
                continue
        return {"id": row["id"], "matches": found}

    rows = pq.read_table(
        SOURCE, columns=["id", "image_path"], use_threads=False
    ).to_pylist()
    done = set()
    if CANDIDATES.exists():
        with CANDIDATES.open() as f:
            for line in f:
                try:
                    done.add(json.loads(line)["id"])
                except json.JSONDecodeError:
                    pass
    todo = [r for r in rows if r["id"] not in done]
    print("remaining", len(todo), flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool, CANDIDATES.open("a") as out:
        for i, record in enumerate(pool.map(match, todo), 1):
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            if i % 100 == 0:
                out.flush()
                print("processed", i, flush=True)
    print("scan complete", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scan",
        action="store_true",
        help="Find candidates; do not promote them to labels",
    )
    parser.add_argument(
        "--include-geometry",
        action="store_true",
        help="Include automatic geometric matches",
    )
    parser.add_argument(
        "--build-features",
        type=Path,
        help="Directory containing catalog.json and local reference images named by numeric ID",
    )
    args = parser.parse_args()
    if args.build_features:
        build_features(args.build_features)
        return
    if args.scan:
        scan()
        return
    pa.set_cpu_count(2)
    ids = (
        pq.read_table(SOURCE, columns=["id"], use_threads=False)
        .column("id")
        .to_pylist()
    )
    if len(ids) != len(set(ids)) or not set(REVIEWED).issubset(ids):
        raise ValueError("ID в индексе не соответствуют проверенной разметке")
    geometry = {}
    if args.include_geometry:
        if not CANDIDATES.is_file():
            raise FileNotFoundError(CANDIDATES)
        with CANDIDATES.open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("matches"):
                    geometry[row["id"]] = row["matches"]
    aliases = {
        "Drake Blank": "Drake Hotline Bling",
        "No - Yes": "Drake Hotline Bling",
        "is this butterfly": "Is This A Pigeon",
        "Scooby doo mask reveal": "Скуби-Ду: разоблачение",
        "Expanding Brain": "Расширяющийся мозг",
        "Buff Doge vs. Cheems": "Сильный Доге и Чимс",
    }
    labels, evidence = [], []
    for key in ids:
        result = REVIEWED.get(key)
        names = [result[0]] if result else []
        detail = ["Визуальная проверка: " + result[1]] if result else []
        for match in geometry.get(key, []):
            name = aliases.get(match["template"], match["template"])
            if name not in names:
                names.append(name)
            detail.append(
                f"Автоматическая геометрия ORB/RANSAC, {match['inliers']} точек, "
                f"доля {match['ratio']}, образец {match['url']}"
            )
        labels.append(names or None)
        evidence.append("; ".join(detail) if detail else None)
    table = pa.table(
        {
            "id": pa.array(ids, type=pa.string()),
            "templates": pa.array(labels, type=pa.list_(pa.string())),
            "template_evidence": pa.array(evidence, type=pa.string()),
        }
    )
    tmp = OUTPUT.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(OUTPUT)
    print(
        f"rows={len(ids)} reviewed={len(REVIEWED)} auto={len(geometry)} null={sum(v is None for v in labels)}"
    )


if __name__ == "__main__":
    main()
