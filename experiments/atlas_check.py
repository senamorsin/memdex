"""Audit the user-facing catalogue against all underlying measurements and PDF links."""

import csv
import io
import math
from collections import defaultdict
from statistics import mean
from pathlib import Path
import sys
from experiments.atlas_pdf import ms, num, OUT, METRICS

sys.path.append(".venv/atlas-tools")
import pymupdf as pdf


def audit(doc):
    assert len(doc) == 83
    assert [r[2] for r in doc.get_toc()] == list(range(1, 84))
    assert len(doc.embfile_names()) == 8
    for name in doc.embfile_names():
        folder = Path("results/validation") if name == "api_samples.json" else OUT
        assert doc.embfile_get(name) == (folder / name).read_bytes()

    def table(name):
        return list(csv.DictReader(io.StringIO(doc.embfile_get(name).decode())))

    def key(r):
        return r["model"], r["method"]

    samples = defaultdict(list)
    for x in table("http-samples.csv"):
        assert x["matching_order"] == "1"
        samples[key(x)].append(float(x["http_ms"]))
    assert len(samples) == 1469 and all(len(v) == 16 for v in samples.values())
    search = table("search.csv")
    edge = table("edge.csv")
    assert len(search) == 2914 and len(edge) == 16
    assert set(map(key, search + edge)) == set(samples)
    for r in search + edge:
        assert math.isclose(mean(samples[key(r)]), float(r["http_mean"]), rel_tol=1e-12)
    candidates = {(key(r), r["split"]): r for r in edge + search}
    intervals = table("intervals.csv")
    assert len(intervals) == 1458 * 9
    for row in intervals:
        assert math.isclose(
            float(candidates[key(row), "test"][row["metric"]]),
            float(row["mean"]),
            abs_tol=1e-12,
        )
    by_rank = {int(float(r["position"])): r for r in search if r["split"] == "dev"}
    seen = set()
    count = 0
    for i, page in enumerate(doc, 1):
        links = page.get_links()
        assert {4, 5}.issubset({l["page"] for l in links})
        assert all(0 <= l["page"] < len(doc) for l in links)
        count += len(links)
        words = page.get_text("words")
        assert all(0 <= w[0] < w[2] < 1200 and 0 <= w[1] < w[3] < 844 for w in words)
        assert not any("\ufffd" in w[4] for w in words)
        if i < 13:
            continue
        ranks = [
            (int(w[4]), w[1])
            for w in words
            if 40 <= w[0] <= 43 and w[4].isdigit() and 160 <= w[1] < 778
        ]
        assert ranks
        for pos, y in ranks:
            assert pos not in seen
            seen.add(pos)
            r = by_rank[pos]
            assert int(r["pdf_page"]) == i
            for split in ("dev", "test"):
                vals = candidates[key(r), split]
                baseline = next(
                    w[1] for w in words if w[4] == split and abs(w[1] - y) < 10
                )
                cells = [
                    w[4] for w in words if 275 < w[0] < 955 and abs(w[1] - baseline) < 2
                ]
                expected = [num(vals[f]) for f in ["quality"] + METRICS] + [
                    ms(vals[f]) for f in ("query_mean_ms", "p50_ms", "p95_ms")
                ]
                assert cells == expected, (i, pos, split, cells, expected)
            http = [w[4] for w in words if w[0] > 955 and abs(y - w[1]) < 2]
            expected = [
                ms(r[f]) for f in ("http_mean", "http_p50", "http_p95", "index_ms")
            ]
            assert "".join(http).replace(" ", "") == "".join(expected).replace(
                " ", ""
            ), (i, pos, http, expected)
    assert seen == set(range(1, 1458))
    print(
        len(doc),
        "pages,",
        count,
        "links,",
        len(seen),
        "paired dev/test rows,",
        len(samples) * 16,
        "samples and",
        len(intervals),
        "confidence intervals verified.",
    )


if __name__ == "__main__":
    with pdf.open("results/Memdex-models.pdf") as doc:
        audit(doc)
