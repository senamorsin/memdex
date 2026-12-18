"""Reproduce the dated public MTEB snapshot, restrict to Russian rows before analysis."""

import hashlib
import json
import subprocess
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

base = Path(__file__).parent
rev = json.loads((base / "mteb_lead.json").read_text())[0]["id"]
cache = Path("data/raw/mteb")
cache.mkdir(parents=True, exist_ok=True)
data = []
for x in json.loads((base / "mteb_tree.json").read_text()):
    path = cache / Path(x["path"]).name
    for _ in range(24):
        if path.exists() and path.stat().st_size == x["size"]:
            break
        subprocess.call(
            [
                "curl",
                "-sSfL",
                "--max-time",
                "210",
                "-C",
                "-",
                f"https://huggingface.co/datasets/mteb/results/resolve/{rev}/" + x["path"],
                "-o",
                str(path),
            ]
        )
        time.sleep(2)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == x["lfs"]["oid"]
    for b in pq.ParquetFile(path).iter_batches(32768):
        lang = b.column("language")
        idx = pc.unique(
            pc.filter(
                pc.list_parent_indices(lang),
                pc.match_substring_regex(pc.list_flatten(lang), "^(rus|ru)(-|$)"),
            )
        )
        if len(idx):
            data.append(b.take(idx))
    print(path, len(data), flush=True)
tbl = pa.Table.from_batches(data)
pq.write_table(tbl, cache / "ru.parquet")
print(tbl.num_rows)
