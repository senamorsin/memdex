"""Refit after the archive trial. Keep the sealed v1 and its blind result intact."""

import json
import sqlite3
from contextlib import closing
from itertools import combinations
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.quality.catalogue import POOL, SCORES
from experiments.quality.context import (
    AXES,
    BASE,
    CONTROL,
    DATABASE,
    FROZEN,
    OUT,
    digest,
    indexed,
    labels,
    put,
    read,
)
from experiments.quality.encode import load
from experiments.quality.evaluate import EVALUATION, TEST
from experiments.quality.model import M, R, gather, head, linear, matrix, predict
from experiments.quality.train import TRAIN, load_params, serial_params, verify_freeze
from src.clearance import overlay, screened

V2 = OUT.parent / "quality_v2"
TRANSFER = OUT / "transfer_results.json"
PLAN = V2 / "protocol.json"
IMAGE = V2 / "image"
MIX = "image_text"
PRIMARY = (M, MIX)
VARIANTS = {
    "pooled": PRIMARY,
    "image": (M, M),
    "text": (R, R),
    "multimodal": (MIX, MIX),
}
MODE = "min_axes"


def inputs(extra_fields=()):
    from experiments.quality.results import compare_arms, verify_release

    frozen = verify_freeze()
    ev = read(EVALUATION)
    if (
        ev["model_hash"] != digest(FROZEN)
        or ev["test_hash"] != digest(TEST)
        or frozen["selected"] != [*PRIMARY, M]
        or frozen["mode"] != MODE
    ):
        raise ValueError("Expected the evaluated first cohort")
    for name, checksum in frozen["sources"].items():
        if digest(Path(__file__).with_name(name)) != checksum:
            raise ValueError("Different v1 implementation")
    # Read the signed-off snapshot, never the active questionnaire or subsequent flags.
    trial = read(TRANSFER)
    with closing(
        sqlite3.connect(DATABASE.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        rec = db.execute(
            "SELECT locked_at, answers FROM locked_studies WHERE manifest_hash=?",
            (digest(CONTROL),),
        ).fetchone()
    if (
        not rec
        or rec[0] != trial["locked_at"]
        or trial["protocol_sha256"] != digest(OUT / "transfer_protocol.json")
    ):
        raise ValueError("Confirm and evaluate the transfer trial before training")
    arms = verify_release()["arms"]
    votes = json.loads(rec[1])
    if compare_arms(arms, votes) != trial["stats"]:
        raise ValueError("Mismatched locked votes")
    pilot = read(TRAIN) + read(TEST)
    mem_ids = [r["id"] for r in pilot]
    ids = [r["id"] for r in votes]
    if len(mem_ids) != 100 or len(ids) != 40 or len(set(mem_ids + ids)) != 140:
        raise ValueError("Unexpected cohort size or duplicate images")
    y = np.array([[r["funny"], r["current"]] for r in votes], dtype=object)
    if not np.isin(y, [0, 1]).all() or not np.isin(labels(pilot), [0, 1]).all():
        raise ValueError("This trial requires complete paired ratings")
    target = np.column_stack([y, y.min(1)]).astype(int)
    records = [arms[key]["record"] for key in ids]
    pool = read(POOL)
    if len(set(records)) != len(records) or len(set(pool)) != len(pool):
        raise ValueError("Duplicate catalogue keys")
    old = load(SCORES)
    if digest(SCORES) != read(OUT / "catalogue.json")["scoring_hash"]:
        raise ValueError("Unexpected catalogue scores")
    for key, record in zip(ids, records, strict=True):
        rank = arms[key]["rank"]
        if (
            rank < 1
            or pool[rank - 1] != record
            or old[record]["sha256"] != key
            or (rank <= 80) != (arms[key]["arm"] == "top")
        ):
            raise ValueError("Mismatched image, rank or assignment")
    data = gather(mem_ids, (M, R, *extra_fields))
    archive = {field: indexed(field, records) for field in data}
    joined = {f: np.vstack([data[f], archive[f]]) for f in data}
    for x in joined.values():
        if not np.allclose(np.linalg.norm(x, axis=1), 1, atol=2e-5):
            raise ValueError("Missing or invalid features")
    initial = predict(load_params(), archive, MODE)[:, :3]
    reference = np.array([[old[k][a] for a in AXES] for k in records])
    if not np.allclose(initial, reference, atol=1e-6):
        raise ValueError("Unable to reproduce original scores")
    groups = np.array([arms[k]["arm"] for k in ids])
    allowed = screened(overlay("full"), BASE / "indexed.parquet")
    unseen = [k for k in pool if k in allowed and allowed[k] not in ids]
    if any(old[k]["sha256"] != allowed[k] for k in unseen):
        raise ValueError("Changed catalogue")
    return joined, np.vstack([labels(pilot), target]), groups, initial, unseen, old


def paired(data, y, groups, initial):
    """Leave out both archive rows for every comparison, including in class weights and scaling."""
    start = len(y) - len(groups)
    mem = np.arange(start)
    archive = np.arange(start, len(y))
    features = {name: matrix(name, data) for name in (M, R, MIX)}

    def model(fit, test, profiles):
        cache = {}
        predictions = {}
        for name, pair in profiles.items():
            axes = []
            for axis, field in enumerate(pair):
                if (axis, field) not in cache:
                    x = features[field]
                    w, b = linear(x[fit], y[fit, axis], None, field)
                    cache[axis, field] = x[test] @ w + b
                axes.append(cache[axis, field])
            predictions[name] = np.column_stack([*axes, np.minimum(*axes)])
        return predictions

    fixed = {"v1": initial, **model(mem, archive, {"mem": PRIMARY})}
    names = [*fixed, "archive", *VARIANTS]
    counts = {g: np.zeros(3, dtype=int) for g in ("all", "top", "random")}
    wins = {name: {g: np.zeros(3) for g in counts} for name in names}
    for i, j in combinations(range(len(groups)), 2):
        test = archive[[i, j]]
        sign = y[test[0]] - y[test[1]]
        if not sign.any():
            continue
        train = np.delete(archive, [i, j])
        output = {k: v[[i, j]] for k, v in fixed.items()}
        output.update(model(train, test, {"archive": PRIMARY}))
        output.update(model(np.r_[mem, train], test, VARIANTS))
        subsets = ["all"]
        if groups[i] == groups[j]:
            subsets.append(groups[i])
        for group in subsets:
            counts[group] += abs(sign)
            for name, z in output.items():
                direction = np.sign(z[0] - z[1])
                wins[name][group] += (direction * sign + abs(sign)) / 2
    if any((v == 0).any() for v in counts.values()):
        raise ValueError("Each group must contain both classes for each axis")
    auc = {
        name: {
            g: dict(zip(AXES, (hits / counts[g]).tolist(), strict=True))
            for g, hits in rows.items()
        }
        for name, rows in wins.items()
    }
    return {
        "auc": auc,
        "pairs": {
            g: dict(zip(AXES, n.tolist(), strict=True)) for g, n in counts.items()
        },
    }


def read_weights(folder):
    with np.load(folder / "weights.npz", allow_pickle=False) as data:
        return [
            {k.split("/")[1]: data[k] for k in data if k.startswith(axis + "/")}
            for axis in AXES
        ]


def verified_summary(folder=V2):
    summary = read(folder / "summary.json")
    plan = read(PLAN)
    if (
        summary["transfer_sha256"] != digest(TRANSFER)
        or summary["weights_sha256"] != digest(folder / "weights.npz")
        or summary["protocol_sha256"] != digest(PLAN)
        or summary["scores_sha256"] != digest(folder / "scores.parquet")
        or plan["screening"] != digest(overlay("full"))
        or plan["source"] != digest(FROZEN)
        or plan["transfer"] != summary["transfer_sha256"]
        or plan["test"] != digest(TEST)
    ):
        raise ValueError("The training inputs, scoring model or reference pool changed")
    return summary


def run():
    data, y, groups, initial, unseen, old = inputs()
    V2.mkdir(exist_ok=True, mode=0o700)
    plan = {
        "source": digest(FROZEN),
        "test": digest(TEST),
        "transfer": digest(TRANSFER),
        "screening": digest(overlay("full")),
        "variants": VARIANTS,
        "axes": AXES,
        "final": "pooled",
        "mode": MODE,
        "evaluation": "Exploratory leave-pair-out on the 40 archive items, ties count one half",
        "scope": "100 pilot examples incl. former test, 40 selected archive items. No fresh holdout.",
        "inputs": {name: list(x.shape) for name, x in data.items()},
    }
    put(PLAN, plan, lock=True)
    if not (V2 / "summary.json").exists():
        print("Comparing held-out pairs", flush=True)
        result = paired(data, y, groups, initial)
        save_fit(V2, PRIMARY, data, y, groups, unseen, old, result)
    summary = verified_summary()
    # This additional candidate was retained after looking at the comparison.
    if not (IMAGE / "summary.json").exists():
        save_fit(
            IMAGE,
            VARIANTS["image"],
            data,
            y,
            groups,
            unseen,
            old,
            {
                "candidate": "image",
                "selected_after_comparison": True,
                "parent_sha256": digest(V2 / "summary.json"),
            },
        )
    if verified_summary(IMAGE)["parent_sha256"] != digest(V2 / "summary.json"):
        raise ValueError("Mismatched candidate")
    return summary


def save_fit(folder, profiles, data, y, groups, unseen, old, result):
    folder.mkdir(exist_ok=True, mode=0o700)
    weights = folder / "weights.npz"
    ranking = folder / "scores.parquet"
    # Match the original fit, including its diagnostic third head. Only min(H, A) ranks items.
    params = [head(name, i, data, y, None) for i, name in enumerate((*profiles, M))]
    temp = weights.with_suffix(".tmp.npz")
    np.savez(temp, **serial_params(params))
    temp.replace(weights)
    reference = {field: indexed(field, unseen) for field in (M, R)}
    scores = predict(read_weights(folder), reference, MODE)
    if not np.allclose(scores, predict(params, reference, MODE), atol=1e-8):
        raise ValueError("Reloaded predictor disagrees")
    order = np.argsort(-scores[:, 2], kind="stable")
    rows = [
        {
            "id": unseen[i],
            "sha256": old[unseen[i]]["sha256"],
            **{axis: float(scores[i, j]) for j, axis in enumerate(AXES)},
        }
        for i in order
    ]
    table = pa.Table.from_pylist(rows).replace_schema_metadata(
        {"model": digest(weights)}
    )
    temp = ranking.with_suffix(".tmp")
    pq.write_table(table, temp, compression="zstd")
    temp.replace(ranking)
    result.update(
        transfer_sha256=digest(TRANSFER),
        protocol_sha256=digest(PLAN),
        weights_sha256=digest(weights),
        scores_sha256=digest(ranking),
        n_mem=len(y) - len(groups),
        n_archive=len(groups),
        n_unseen=len(unseen),
        shared_top20=len(set(unseen[:20]) & {r["id"] for r in rows[:20]}),
        positives=dict(zip(AXES, y.sum(axis=0).tolist(), strict=True)),
    )
    put(folder / "summary.json", result, lock=True)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
