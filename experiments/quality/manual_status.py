"""Verify and merge visual labels only, no catalogue access."""

import json
import os
import re
from collections import Counter
from datetime import datetime

from experiments.quality.manual_review import (
    BATCH,
    PRIOR,
    QUEUE,
    TAGS,
    R,
    W,
    labels,
    read,
)


def zoom_decisions(fresh):
    pending = {r["number"]: r for r in fresh if r["truth"] == "REVIEW"}
    count = len(pending)
    for path in sorted(W.glob("zoom-*.txt")):
        for token in path.read_text().split():
            match = re.fullmatch(r"(\d+)(k|[a-z]\??)", token)
            if not match or int(match[1]) not in pending:
                raise ValueError(f"{path.name}: unknown or repeated decision {token}")
            row = pending.pop(int(match[1]))
            code = match[2]
            decision = next(labels(0, [row], "" if code == "k" else "1" + code))
            for key in ("truth", "topic", "borderline"):
                row[key] = decision[key]
            row["zoom"] = True
    return {
        "inspected": count - len(pending),
        "pending": len(pending),
        "labels": Counter(r["truth"] for r in fresh if r.get("zoom")),
    }


def audit_decisions(fresh):
    rows = {r["number"]: r for r in fresh}
    changed = set()
    checked = {"ocr": set(), "similar": set()}
    transitions = {name: Counter() for name in checked}
    for path in sorted(W.glob("audit-*.txt")):
        group = "ocr" if path.stem == "audit-ocr" else "similar"
        ids = list(map(int, path.with_suffix(".ids").read_text().split()))
        if (
            len(set(ids)) != len(ids)
            or set(ids) & checked[group]
            or set(ids) - rows.keys()
        ):
            raise ValueError(f"{path.name}: inconsistent review set")
        checked[group].update(ids)
        for token in path.read_text().split():
            match = re.fullmatch(r"(\d+)([a-z]\??)", token)
            if not match or int(match[1]) not in ids or int(match[1]) in changed:
                raise ValueError(f"{path.name}: invalid audit entry {token}")
            num = int(match[1])
            row = rows[num]
            decision = next(labels(0, [row], "1" + match[2]))
            before, after = row["truth"], decision["truth"]
            if before not in ("SAFE", "ADULT") or after == before or after == "SAFE":
                raise ValueError(f"{path.name}: invalid transition {token}")
            for key in ("truth", "topic", "borderline"):
                row[key] = decision[key]
            row["audit"] = group
            changed.add(num)
            transitions[group][f"{before}_to_{after}"] += 1
    result = {
        k: {
            "inspected": len(v),
            "changes": sum(transitions[k].values()),
            "transitions": transitions[k],
        }
        for k, v in checked.items()
    }
    if (W / "similar.json").exists():
        pairs = json.loads((W / "similar.json").read_text())
        expected = {i for _, a, b in pairs for i in (a, b)}
        if checked["similar"] - expected:
            raise ValueError("Unexpected similarity audit number")
        result["similar"].update(
            pairs=len(pairs), pending=len(expected - checked["similar"])
        )
    return result


def reconcile(fresh):
    """Apply the second visual review only to disputed pairs, never by similarity alone."""
    path = W / "reconcile.txt"
    if not path.exists():
        return {}
    pairs = json.loads((W / "similar.json").read_text())
    rows = {r["number"]: r for r in fresh}

    def mismatches():
        return [(a, b) for _, a, b in pairs if rows[a]["truth"] != rows[b]["truth"]]

    conflicts = mismatches()
    allowed = {i for pair in conflicts for i in pair}
    changes = Counter()
    for token in path.read_text().split():
        match = re.fullmatch(r"(\d+)(k|[a-z]\??)", token)
        if not match or int(match[1]) not in allowed:
            raise ValueError(f"{path.name}: unknown or repeated decision {token}")
        num = int(match[1])
        allowed.remove(num)
        row = rows[num]
        code = match[2]
        decision = next(labels(0, [row], "" if code == "k" else "1" + code))
        before, after = row["truth"], decision["truth"]
        if before == after:
            raise ValueError(f"{path.name}: unchanged class for {token}")
        changes[f"{before}_to_{after}"] += 1
        for key in ("truth", "topic", "borderline"):
            row[key] = decision[key]
        row["reconciled"] = True
    return {
        "pairs_reviewed": len(conflicts),
        "changes": sum(changes.values()),
        "transitions": changes,
        "pairs_remaining": len(mismatches()),
    }


def write(path, data):
    staging = path.with_suffix(".writing")
    staging.write_text(data)
    staging.replace(path)


def lines(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def main():
    os.umask(0o077)
    queue = read("queue.jsonl", QUEUE)
    prior = list(map(json.loads, read("prior.jsonl", PRIOR)))
    all_labels = prior.copy()
    done = set()
    for f in sorted((W / "marks").glob("*.jsonl")):
        b = int(f.stem)
        assert f.stem == f"{b:04}" and 0 <= b * BATCH < len(queue)
        rows = list(map(json.loads, f.read_bytes().splitlines()))
        ref = queue[b * BATCH : (b + 1) * BATCH]
        for j, (r, line) in enumerate(zip(rows, ref, strict=True), 1):
            original = json.loads(line)
            assert all(original[k] == r[k] for k in ("sha256", "source"))
            assert r["number"] == b * BATCH + j and r["origin"] == "codex_visual"
            assert r["truth"] in {"SAFE", "REJECT", "ADULT", "REVIEW"}
            assert (r["truth"] == "SAFE") == (r["topic"] is None)
            assert r["topic"] in (None, *TAGS.values())
        done.add(b)
        all_labels.extend(rows)
    assert len({r["sha256"] for r in all_labels}) == len(all_labels)
    total = len(prior) + len(queue)
    n = len(all_labels)
    fresh = all_labels[len(prior) :]
    zoom = zoom_decisions(fresh)
    audit = audit_decisions(fresh)
    audit["reconciled"] = reconcile(fresh)
    by_source = {}
    for source in sorted({r["source"] for r in all_labels}):
        rr = [r for r in all_labels if r["source"] == source]
        by_source[source] = {
            "reviewed": len(rr),
            "labels": Counter(r["truth"] for r in rr),
        }
    result = {
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "total": total,
        "reviewed": n,
        "previous": len(prior),
        "fresh": len(fresh),
        "remaining": total - n,
        "labels": Counter(r["truth"] for r in all_labels),
        "fresh_labels": Counter(r["truth"] for r in fresh),
        "borderline": sum(r["borderline"] for r in all_labels),
        "by_source": by_source,
        "next": [
            next(
                (
                    b
                    for b in range(i, (len(queue) + BATCH - 1) // BATCH, 4)
                    if b not in done
                ),
                None,
            )
            for i in range(4)
        ],
    }
    result["zoom"] = zoom
    result["audit"] = audit
    result["borderline_by_label"] = Counter(
        r["truth"] for r in all_labels if r["borderline"]
    )
    result["fresh_reject_topics"] = Counter(
        r["topic"] for r in fresh if r["truth"] == "REJECT"
    )
    for label in ("REJECT", "ADULT"):
        result[label.lower() + "_topics"] = Counter(
            r["topic"] for r in all_labels if r["truth"] == label
        )
    result["by_collection"] = {
        group: Counter(
            r["truth"] for r in all_labels if (r["source"] == "am_devs") == new
        )
        for group, new in (("am_devs", True), ("existing", False))
    }
    write(W / "reference.jsonl", lines(all_labels))
    for label in ("ADULT", "SAFE", "REVIEW", "REJECT"):
        write(
            W / (label.lower() + ".jsonl"),
            lines(r for r in all_labels if r["truth"] == label),
        )
    write(R / "progress.json", json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "by_source"}))


if __name__ == "__main__":
    main()
