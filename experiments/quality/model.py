"""Small-sample ranking. The production artefact contains only numeric linear heads."""

import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from experiments.quality.context import ROOT, embed
from experiments.quality.encode import load
from experiments.quality.judge import FIELDS

SEED = 180126
FOLDS = 5
REPEATS = 10
MARGIN = 0.025
M = "mistral_image"
R = "bge_ocr"
D = "bge_desc"
N = "nf4_ocr"
PROFILES = {
    M: {M: 1},
    "mistral_crop": {"mistral_crop": 1},
    "qv_image": {"qv_image": 1},
    "qv_joint": {"qv_joint": 1},
    R: {R: 1},
    D: {D: 1},
    "bge_meaning": {"bge_meaning": 1},
    N: {N: 1},
    "nf4_desc": {"nf4_desc": 1},
    "nf4_caption": {"nf4_caption": 1},
    "nf4_meaning": {"nf4_meaning": 1},
    "image_text": {M: 0.5, R: 0.5},
    "image_sense": {M: 0.5, D: 0.5},
    "image_giga": {M: 0.5, N: 0.5},
    "three_views": {M: 0.50, R: 0.25, D: 0.25},
    "two_vision": {M: 0.5, "qv_joint": 0.5},
    "weak_nish": {M: 1},
    "weak_cat": {M: 1},
    "weak_mix": {M: 1},
    "weak_light": {M: 1},
}
WEAK = {
    "weak_nish": (("nish_memes",), 0.25),
    "weak_cat": (("dead_cat_part1",), 0.25),
    "weak_mix": (("nish_memes", "dead_cat_part1"), 0.25),
    "weak_light": (("nish_memes", "dead_cat_part1"), 0.10),
}
# All stronger alternatives must clear the same margin. Diagnostics do not enter selection.
CANDIDATES = (
    M,
    "mistral_crop",
    "image_text",
    "image_sense",
    "image_giga",
    "three_views",
    "two_vision",
    "qv_joint",
    "qv_image",
    R,
    D,
    N,
    "weak_mix",
    "weak_light",
    "weak_nish",
    "weak_cat",
)
DIAGNOSTICS = (
    "positive_centroid",
    "neighbors",
    "svm_rbf",
    "character",
    "writing",
    "qwen_judge",
    "qwen_learned",
)
METHODS = list(PROFILES) + list(DIAGNOSTICS)
FEATURES = sorted({k for group in PROFILES.values() for k in group})
CATEGORIES = ("raw", "mean_axes", "min_axes")


def style(text):
    text = text.strip()
    words = re.findall(r"\w+", text)
    lower = text.casefold()
    return [
        np.log1p(len(text)),
        np.log1p(len(words)),
        int(text[:1].islower()),
        sum(x.isupper() for x in text) / max(len(text), 1),
        sum(x.isdigit() for x in text) / max(len(text), 1),
        lower.startswith("когда"),
        int(":" in text),
        int("?" in text),
        int("!" in text),
        int("." in text),
        int("..." in text),
        int(" я " in (" " + lower + " ")),
    ]


def gather(keys, fields=FEATURES):
    groups = {"mem": set(load(ROOT / "mem/images.parquet"))}
    if set(keys) - groups["mem"]:
        groups["round2"] = set(load(ROOT / "round2/images.parquet"))
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate ids")
    data = {}
    for feature in fields:
        vectors = {}
        for name, ids in groups.items():
            batch = [k for k in keys if k in ids]
            if not batch:
                continue
            base = ROOT / name
            if feature == "rubric":
                rubric = load(base / "rubric.parquet")
                if not all(rubric[k]["ok"] for k in batch):
                    raise ValueError("missing rubric")
                matrix = [[rubric[k][f] for f in FIELDS["rubric"]] for k in batch]
            elif feature == "text":
                ocr = load(base / "ocr.parquet")
                matrix = [ocr[k]["ocr_raw"] or "" for k in batch]
            else:
                matrix = embed(base, feature, batch)
            vectors.update(zip(batch, matrix, strict=True))
        data[feature] = np.asarray([vectors[k] for k in keys])
    return data


def prepare_weak(study_keys):
    rows = load(ROOT / "weak/images.parquet")
    ids = list(rows)
    check = gather(study_keys, (M, N))
    keep = np.ones(len(rows), dtype=bool)
    stats = {}
    for field, tolerance in [(M, 0.90), (N, 0.94)]:
        base = check[field]
        prior = embed(ROOT / "weak", field, ids)
        internal = base @ base.T - np.eye(len(base))
        if internal.max() >= tolerance:
            raise ValueError(
                f"Group study duplicates before running cross-validation ({field})"
            )
        similarity = prior @ base.T
        keep &= similarity.max(axis=1) < tolerance
        self_sim = prior @ prior.T
        keep &= ~(np.tril(self_sim, k=-1) >= tolerance).any(axis=1)
        stats[field] = {
            "study_max": float(internal.max()),
            "cross_max": float(similarity.max()),
            "weak_max": float((self_sim - np.eye(len(prior))).max()),
        }
    kept = [k for i, k in enumerate(ids) if keep[i]]
    sources = np.array([rows[k]["source"] for k in kept])
    stats["counts"] = dict(Counter(sources.tolist()))
    stats["removed"] = int((~keep).sum())
    return {"X": embed(ROOT / "weak", M, kept), "source": sources, "ids": kept}, stats


def matrix(name, data):
    if name in PROFILES:
        blocks = [data[k] * weight**0.5 for k, weight in PROFILES[name].items()]
        return np.hstack(blocks) if len(blocks) > 1 else blocks[0]
    if name == "character":
        return data["text"]
    if name == "writing":
        return np.array([style(t) for t in data["text"]])
    if name.startswith("qwen_"):
        return data["rubric"]
    return data[M]


def balanced_rows(x, y, weak, name):
    n = len(y)
    if not np.all(np.isin(y, (0, 1))) or len(np.unique(y)) != 2:
        raise ValueError("both classes are required")
    weights = np.where(y == 1, n / (2 * y.sum()), n / (2 * (n - y.sum())))
    if name not in WEAK:
        return x, y, weights
    sources, fraction = WEAK[name]
    mask = np.isin(weak["source"], sources)
    # A fixed fraction of the positive mass. Every manual negative keeps its full weight.
    weights[y == 1] *= 1 - fraction
    labels = weak["source"][mask]
    pseudo = np.empty(len(labels))
    for src in sources:
        where = labels == src
        if not where.any():
            raise ValueError("no examples for " + src)
        pseudo[where] = fraction * n / (2 * len(sources) * where.sum())
    return (
        np.vstack([x, weak["X"][mask]]),
        np.r_[y, np.ones(len(labels), int)],
        np.r_[weights, pseudo],
    )


def linear(x, y, weak, name):
    features, target, weight = balanced_rows(x, y, weak, name)
    model = LogisticRegression(alpha=0.5, tol=1e-6, max_iter=300)
    model.fit(features, target, sample_weight=weight)
    # Standardize the decision scale within the fit, keeping the balanced boundary at 0.
    scale = max(float(model.decision_function(x).std()), 1e-6)
    return model.coef_[0] / scale, float(model.intercept_[0] / scale)


def head(name, axis, data, y, weak):
    if name in WEAK and axis != 0:
        raise ValueError("Weak labels are for humor only")
    rows = y[:, axis] >= 0
    z = y[rows, axis]
    x = matrix(name, data)[rows]
    coef, bias = linear(x, z, weak, name)
    out = {"bias": np.array(bias)}
    idx = 0
    for field, weight in PROFILES[name].items():
        end = idx + data[field].shape[1]
        out[field] = coef[idx:end] * weight**0.5
        idx = end
    return out


def apply_head(params, data):
    result = float(params["bias"])
    for field, coef in params.items():
        if field != "bias":
            result = result + data[field] @ coef
    if not np.all(np.isfinite(result)):
        raise ValueError("invalid score")
    return result


def diagnostic(name, x, y, test, axis):
    if name == "qwen_judge":
        a = test[:, -2:].astype(float)
        return (a[:, axis] if axis != 2 else a.min(axis=1)) - 2.5
    if name == "positive_centroid":
        v = x[y == 1].mean(axis=0)
        return (test @ v - np.mean(x @ v)) / max(np.std(x @ v), 1e-6)
    if name == "neighbors":
        similarity = test @ x.T
        top = np.argsort(-similarity, axis=1)[:, :7]
        return y[top].mean(axis=1) - y.mean()
    if name == "svm_rbf":
        return (
            SVC(kernel="rbf", gamma=1, C=2, class_weight="balanced")
            .fit(x, y)
            .decision_function(test)
        )
    if name == "character":
        transform = TfidfVectorizer(
            analyzer="char", ngram_range=(2, 4), min_df=2, sublinear_tf=True
        )
    else:
        transform = StandardScaler()
    train_data = transform.fit_transform(x)
    test_data = transform.transform(test)
    model = LogisticRegression(
        alpha=0.5, class_weight="balanced", max_iter=300, tol=1e-6
    )
    return model.fit(train_data, y).decision_function(test_data)


def splits(y):
    # Near-duplicate screening made every group a singleton. Keep identical folds for all tasks.
    groups = np.where(y[:, 0] == 1, 2, np.maximum(y[:, 1], 0))
    if min(Counter(groups).values()) < FOLDS:
        groups = y[:, 0]
    cv = RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=SEED)
    return list(cv.split(groups, groups))


def predict_oof(name, data, y, weak, folds):
    x = matrix(name, data)
    result = np.full((REPEATS, len(y), 3), np.nan)
    for i, (fit, valid) in enumerate(folds):
        for axis in range(1) if name in WEAK else range(3):
            train = fit[y[fit, axis] >= 0]
            z = y[train, axis]
            if name in PROFILES:
                w, b = linear(x[train], z, weak, name)
                pred = x[valid] @ w + b
            else:
                pred = diagnostic(name, x[train], z, x[valid], axis)
            result[i // FOLDS, valid, axis] = pred
    if not np.isfinite(result[:, :, : 1 if name in WEAK else 3]).all():
        raise ValueError(name)
    return result


def combine(a, b, raw, mode):
    if mode == "min_axes":
        return np.minimum(a, b)
    if mode == "mean_axes":
        return (a + b) / 2
    if mode == "raw":
        return raw
    raise ValueError(mode)


def predict(params, data, mode):
    pred = [apply_head(p, data) for p in params]
    joint = combine(*pred, mode)
    return np.column_stack([pred[0], pred[1], joint, pred[2]])
