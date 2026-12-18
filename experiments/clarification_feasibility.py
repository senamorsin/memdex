"""Offline dev-only feasibility of clarification options in existing rankings."""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
import collections
import json
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path("results/planning")
RANKS = Path("results/validation5000/run/ranks.parquet")
FACETS = Path("data/full/facets.parquet")
QUERIES = Path("data/validation5000/final/queries.parquet")
AXES = ("templates", "audience", "mood")


def main():
    pa.set_cpu_count(2)
    ROOT.mkdir(parents=True, exist_ok=True)
    # Test rows never enter memory in the queries table.
    queries = {r["query_id"]: r for r in pq.read_table(
        QUERIES, columns=["query_id", "query_text", "target_meme_id", "split"],
        filters=[("split", "=", "dev")], use_threads=False).to_pylist()}
    faces = {r["id"]: r for r in pq.read_table(FACETS, columns=["id", "visible", *AXES],
                                                use_threads=False).to_pylist() if r["visible"] is True}
    metrics = {}
    per_query = []
    ranks = pq.read_table(RANKS, columns=["query_id", "after"], use_threads=False).to_pylist()
    for k in (12, 40):
        for short in (False, True):
            n = can = labeled = baseline = oracle = 0
            axes = collections.Counter()
            for rank in ranks:
                q = queries.get(rank["query_id"])
                if q is None or (short and len(q["query_text"].split()) > 2):
                    continue
                ids = [i for i in rank["after"] if i in faces][:k]
                n += 1
                choices = []
                for axis in AXES:
                    counts = collections.Counter(tag for id in ids for tag in set(faces[id][axis] or []) if tag and tag.strip())
                    options = [(tag, count) for tag, count in counts.most_common() if count >= 2]
                    if len(options) >= 2:
                        choices.append((min(options[0][1], options[1][1]), axis, options[:2]))
                if not choices:
                    continue
                # Choose a well-populated axis without looking at the target.
                _, axis, options = max(choices, key=lambda x: (x[0], x[1]))
                can += 1
                axes[axis] += 1
                target = q["target_meme_id"]
                target_tags = set(faces.get(target, {}).get(axis) or [])
                available = [tag for tag, _ in options if tag in target_tags]
                # Oracle chooses the option which contains the target. No option
                # is invented if none matches, and no new candidate is added.
                if target in ids and available:
                    labeled += 1
                    baseline += bool(ids and ids[0] == target)
                    selected = available[0]
                    reordered = [i for i in ids if selected in (faces[i][axis] or [])] + [
                        i for i in ids if selected not in (faces[i][axis] or [])]
                    oracle += bool(reordered and reordered[0] == target)
                if not short:
                    per_query.append({"query_id": q["query_id"], "window": k, "axis": axis,
                                      "options": [x[0] for x in options],
                                      "n_candidates": len(ids), "target_has_option": bool(target in ids and available)})
            key = f"top{k}_{'short_le_2_words' if short else 'all'}"
            metrics[key] = {"queries": n, "question_possible": can,
                            "question_possible_rate": can / n if n else None,
                            "axis_counts": dict(axes), "oracle_eligible": labeled,
                            "baseline_hit1_on_oracle_eligible": baseline / labeled if labeled else None,
                            "oracle_hit1_on_oracle_eligible": oracle / labeled if labeled else None}
    report = {"scope": "dev only", "visible": True, "rank_order": "after Edge",
              "definition": "at least two tag values of the same axis with at least two visible results each",
              "short_query_definition": "at most two space-separated words",
              "axis_selection": "maximise count of second most frequent option; ties resolved by axis name",
              "oracle": "on eligible queries only, choose an offered option using the known target meme; not a user study",
              "limitations": ["facet tags and candidate relevance are imperfect", "unknown tags are not a separate option",
                              "target is one known positive; other relevant memes are not treated as negatives",
                              "results do not prove that the question is useful or understandable",
                              "no user intent labels or user interaction were observed",
                              "short queries are synthetic and not a population sample"],
              "metrics": metrics}
    (ROOT / "clarifications_feasibility.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    pq.write_table(pa.Table.from_pylist(per_query), ROOT / "clarifications_options.parquet")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
