"""Out-of-fold predictions of a team member's reaction, weighting each meme equally."""

from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.svm import SVC

from experiments.quality.adapt import V2, verified_summary
from experiments.quality.context import BASE, CONTROL, MANIFEST, indexed, read

SEED = 191226
LINEAR = ("mistral", "ocr_raw", "ocr_clean", "combined_raw", "combined")
LEARNED = (*LINEAR, "svm")


def _collapse(votes, groups):
    pairs = defaultdict(list)
    for vote in votes:
        key, person, label = vote["id"], vote["person"], vote["funny"]
        if person not in range(1, 6) or label not in (0, 1):
            raise ValueError("Invalid team vote")
        pairs[groups[key], person].append((key, label))

    valid = defaultdict(list)
    conflicts = 0
    for (group, _), answers in sorted(pairs.items()):
        if len({label for _, label in answers}) > 1:
            conflicts += 1
        else:
            valid[group].append(min(answers))

    # A canonical copy may not have been shown. Choose a rated copy deterministically.
    ids = [min(rows)[0] for rows in valid.values()]
    indices = np.repeat(np.arange(len(ids)), [len(rows) for rows in valid.values()])
    y = np.array([label for rows in valid.values() for _, label in rows], dtype=int)
    weight = 1.0 / np.bincount(indices)[indices]
    return ids, indices, y, weight, conflicts


def _features(ids):
    from src.watermarks import clean_caption, repeated_marks

    rows = pq.read_table(
        BASE / "indexed.parquet", columns=["id", "sha256", "ocr_raw", "ocr_blocks"]
    ).to_pylist()
    marks = repeated_marks(rows)
    by_hash = {row["sha256"]: row for row in rows}
    chosen = [by_hash[key] for key in ids]
    image = indexed("mistral_image", [row["id"] for row in chosen])
    if not np.isfinite(image).all():
        raise ValueError("Invalid Mistral embeddings")
    return (
        sparse.csr_matrix(image),
        np.array([row["ocr_raw"] or "" for row in chosen]),
        np.array([clean_caption(row, marks) for row in chosen]),
    )


def _fixed(ids, groups):
    if not (V2 / "summary.json").is_file():
        return None, "missing"
    try:
        verified_summary()
        training = {
            groups.get(r["id"], r["id"])
            for path in (MANIFEST, CONTROL)
            for r in read(path)["items"]
        }
        if any(groups[key] in training for key in ids):
            return None, "overlap"
        rows = pq.read_table(V2 / "scores.parquet", columns=["sha256", "funny"])
        scores = {r["sha256"]: r["funny"] for r in rows.to_pylist()}
        if len(scores) != rows.num_rows:
            return None, "invalid"
        if not scores.keys() >= set(ids):
            return None, "incomplete"
        values = np.array([scores[key] for key in ids], dtype=float)
        return (values, "ok") if np.isfinite(values).all() else (None, "invalid")
    except (OSError, ValueError, KeyError, TypeError):
        return None, "invalid"


def _tfidf(text, train):
    # Learn vocabulary and document frequencies once per training meme.
    if not any(len(t.strip()) >= 2 for t in text[train]):
        return sparse.csr_matrix((len(text), 1))
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), sublinear_tf=True)
    return vec.fit(text[train]).transform(text)


def _folds(rates):
    labels = (rates >= 0.5).astype(int)
    minority = np.bincount(labels, minlength=2).min()
    if minority >= 2:
        cv = StratifiedKFold(min(5, int(minority)), shuffle=True, random_state=SEED)
    else:
        cv = KFold(min(5, len(labels)), shuffle=True, random_state=SEED)
    return list(cv.split(labels, labels))


def _predict(features, indices, y, weight, folds):
    image, raw, clean = features
    predictions = {name: np.full(len(y), np.nan) for name in LEARNED}
    for train, test in folds:
        # Split unique groups first, then expand to all of their individual votes.
        fit = np.isin(indices, train)
        if len(np.unique(y[fit])) == 1:
            for scores in predictions.values():
                scores[~fit] = 1 if y[fit][0] else -1
            continue
        original = _tfidf(raw, train)
        cleaned = _tfidf(clean, train)
        matrices = (
            image,
            original,
            cleaned,
            sparse.hstack([image, original], format="csr") / np.sqrt(2),
            sparse.hstack([image, cleaned], format="csr") / np.sqrt(2),
        )
        for name, x in zip(LINEAR, matrices, strict=True):
            model = LogisticRegression(alpha=0.5, max_iter=300, tol=1e-6)
            model.fit(x[indices[fit]], y[fit], sample_weight=weight[fit])
            predictions[name][~fit] = model.decision_function(x[indices[~fit]])
        # A nonlinear alternative on exactly the same combined features.
        # Compute class mass on training rows only, preserving per-meme weights.
        mass = np.bincount(y[fit], weights=weight[fit])
        weights = weight[fit] * mass.sum() / (2 * mass[y[fit]])
        svm = SVC(kernel="rbf", gamma=1.0, C=2.0)
        combined = matrices[-1]
        svm.fit(combined[indices[fit]], y[fit], sample_weight=weights)
        predictions["svm"][~fit] = svm.decision_function(combined[indices[~fit]])
    return predictions


def _metrics(y, score, w):
    if not np.isfinite(score).all():
        raise ValueError("Incomplete scores")
    positive, selected = y == 1, score >= 0
    both = positive.any() and not positive.all()
    recall = (
        float(w[positive & selected].sum() / w[positive].sum())
        if positive.any()
        else None
    )
    specificity = (
        float(w[~positive & ~selected].sum() / w[~positive].sum())
        if not positive.all()
        else None
    )
    return {
        "auc": float(roc_auc_score(y, score, sample_weight=w)) if both else None,
        "ap": float(average_precision_score(y, score, sample_weight=w))
        if both
        else None,
        "balanced_accuracy": (recall + specificity) / 2 if both else None,
        "accuracy": float(np.average(positive == selected, weights=w)),
        "precision": float(np.average(y[selected], weights=w[selected]))
        if selected.any()
        else None,
        "recall": recall,
        "specificity": specificity,
    }


def evaluate(votes, groups):
    """Compare fixed and learned scores on exactly the same group-weighted labels."""
    ids, indices, y, weight, conflicts = _collapse(votes, groups)
    result = {
        "votes": len(votes),
        "n": len(y),
        "groups": len(ids),
        "conflicts": conflicts,
        "rate": float(np.average(y, weights=weight)) if len(y) else None,
        "folds": 0,
        "seed": SEED,
        "models": {},
        "v2_status": "insufficient_groups",
    }
    if len(ids) < 2:
        return result

    folds = _folds(np.bincount(indices, weights=y * weight))
    result["folds"] = len(folds)
    predictions = {"constant": np.full(len(y), -1.0)}
    fixed, result["v2_status"] = _fixed(ids, groups)
    if fixed is not None:
        predictions["v2"] = fixed[indices]
    features = _features(ids)
    result["changed_ocr"] = int(np.sum(features[1] != features[2]))
    predictions.update(_predict(features, indices, y, weight, folds))
    result["models"] = {
        name: _metrics(y, score, weight) for name, score in predictions.items()
    }
    return result
