"""Corpus CER/WER with and without case folding, plus textual block recovery."""
import argparse
import csv
from pathlib import Path
import unicodedata

import numpy as np
import pyarrow.parquet as pq
from rapidfuzz.distance import Levenshtein as edit
from rapidfuzz import fuzz


def canonical(txt):
    return " ".join(unicodedata.normalize("NFKC", txt or "").split())


def fold(txt):
    return canonical(txt).lower().replace("ё", "е")


def missing_blocks(ref, hyp):
    """Text recovery proxy. The reference does not contain geometry.

    Match longer lines first and consume each matching span once. Returning
    all skipped lines makes the heuristic auditable, including short strings.
    """
    lines = [fold(x).replace(" ", "") for x in ref.splitlines() if x.strip()]
    candidates = fold(hyp).replace(" ", "")
    missed = []
    for line in sorted(lines, key=len, reverse=True):
        match = fuzz.partial_ratio_alignment(line, candidates)
        span = candidates[match.dest_start:match.dest_end]
        threshold = 1.0 if len(line) <= 3 else 0.6
        if edit.normalized_similarity(line, span) < threshold:
            missed.append(line)
        else:
            candidates = candidates[:match.dest_start] + "█" + candidates[match.dest_end:]
    return len(lines), missed


def score_one(mid, ref, row):
    hyp = canonical(row["ocr_raw"])
    n, missed = missing_blocks(ref, hyp)
    gt = canonical(ref)
    return dict(id=mid, status=row["ocr_status"], ms=row["ocr_ms"], ref_chars=len(gt),
                ref_words=len(gt.split()), char_edits=edit.distance(gt, hyp),
                word_edits=edit.distance(gt.split(), hyp.split()),
                folded_char_edits=edit.distance(fold(gt), fold(hyp)),
                folded_word_edits=edit.distance(fold(gt).split(), fold(hyp).split()),
                blocks=n, missed=len(missed), missed_text=" | ".join(missed),
                false_positive=int(not gt and bool(hyp)), false_negative=int(bool(gt) and not hyp))


def aggregate(rows):
    def total(key):
        return sum(r[key] for r in rows)

    times = [r["ms"] for r in rows]
    return dict(images=len(rows), errors=sum(r["status"] == "error" for r in rows),
                no_text_gt=sum(r["ref_chars"] == 0 for r in rows),
                no_text_fp=total("false_positive"), missed_images=total("false_negative"),
                cer=total("char_edits") / total("ref_chars"),
                wer=total("word_edits") / total("ref_words"),
                folded_cer=total("folded_char_edits") / total("ref_chars"),
                folded_wer=total("folded_word_edits") / total("ref_words"),
                missed=total("missed"), blocks=total("blocks"),
                missed_rate=total("missed") / total("blocks"),
                mean_ms=np.mean(times), median_ms=np.median(times), p95_ms=np.percentile(times, 95))


def write_csv(path, rows):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def evaluate(args):
    chosen = {q["target_meme_id"] for q in pq.read_table(args.queries, columns=["target_meme_id"],
                                                       filters=[("split", "=", args.split)]).to_pylist()}
    truth = {r["id"]: r["text"] or "" for r in pq.read_table(args.truth, columns=["id", "text"],
                                                             filters=[("id", "in", list(chosen))]).to_pylist()}
    assert chosen and set(truth) == chosen
    tables = args.variants or sorted(args.root.glob("*.parquet"))
    reports = []
    detail = args.root / "details" / args.split
    detail.mkdir(exist_ok=True, parents=True)
    for path in tables:
        pred = {r["id"]: r for r in pq.read_table(path, filters=[("id", "in", list(chosen))]).to_pylist()}
        if set(pred) != chosen:
            raise ValueError(f"{path} missing {len(chosen-set(pred))} images in {args.split}")
        rows = [score_one(mid, truth[mid], pred[mid]) for mid in sorted(chosen)]
        res = dict(variant=path.stem, split=args.split, **aggregate(rows))
        write_csv(detail / (path.stem + ".csv"), rows)
        reports.append(res)
    reports.sort(key=lambda r: r["variant"])
    write_csv(args.root / f"{args.split}.csv", reports)
    for r in reports:
        print("{variant:38s} CER {cer:.3f} WER {wer:.3f} missed {missed_rate:.3f} mean {mean_ms:.1f} ms".format(**r))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/ocr"))
    p.add_argument("--truth", type=Path, default=Path("data/ocr_ground_truth.parquet"))
    p.add_argument("--queries", type=Path, default=Path("data/queries.parquet"))
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("variants", nargs="*", type=Path)
    evaluate(p.parse_args())
