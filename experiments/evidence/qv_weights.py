"""Resumable SHA-verified HF download. Restrict HTTP ranges to the pinned safetensors."""

import concurrent.futures
import json
import hashlib
import time
import sys
import shutil
from pathlib import Path
import requests

data = json.loads(
    Path(
        "experiments/evidence", "mistral_mm.json" if "--mistral" in sys.argv else "qv.json"
    ).read_text()
)
model = data["id"]
folder = Path("models") / model.split("/")[-1]
folder.mkdir(exist_ok=True)
prefix = f"https://huggingface.co/{model}/resolve/{data['sha']}/"
temp = folder / ".chunks"
temp.mkdir(exist_ok=True)
size = 64 * 1024**2


def valid(path, item):
    if not path.is_file() or path.stat().st_size != item["size"]:
        return False
    if "lfs" in item:
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == item["lfs"]["sha256"]
    b = path.read_bytes()
    return hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest() == item["blobId"]


def small(item):
    path = folder / item["rfilename"]
    if valid(path, item):
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    for i in range(60):
        try:
            res = requests.get(prefix + item["rfilename"], timeout=(40, 100))
            res.raise_for_status()
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_bytes(res.content)
            assert valid(tmp, item), "hash mismatch"
            tmp.replace(path)
            print("ready", path, flush=True)
            return
        except Exception as e:
            print(item["rfilename"], type(e).__name__, flush=True)
            time.sleep(3)
    raise RuntimeError(path)


def chunk(start):
    end = min(total, start + size)
    path = temp / str(start)
    for i in range(140):
        pos = start + (path.stat().st_size if path.exists() else 0)
        if pos == end:
            return path
        try:
            with requests.get(
                url,
                headers={"Range": f"bytes={pos}-{end - 1}", "Accept-Encoding": "identity"},
                stream=True,
                timeout=(60, 100),
            ) as response:
                response.raise_for_status()
                if (
                    response.status_code != 206
                    or response.headers.get("Content-Range") != f"bytes {pos}-{end - 1}/{total}"
                ):
                    raise RuntimeError(
                        "invalid range " + str(response.headers.get("Content-Range"))
                    )
                with path.open("ab") as stream:
                    for part in response.iter_content(64 * 1024):
                        stream.write(part)
            if path.stat().st_size == end - start:
                print("part", start, "complete", flush=True)
                return path
        except Exception as e:
            print(
                start,
                pos,
                type(e).__name__,
                str(e)[:50] if isinstance(e, RuntimeError) else "",
                flush=True,
            )
            time.sleep(2)
    raise RuntimeError(path)


if __name__ == "__main__":
    items = data["siblings"]
    large = next(i for i in items if i["rfilename"] == "model.safetensors")
    small_files = [x for x in items if x != large and x["rfilename"] != ".gitattributes"]
    total = large["size"]
    path = folder / large["rfilename"]
    url = prefix + large["rfilename"]
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        futures = [
            pool.submit(small, item) for item in sorted(small_files, key=lambda x: x["size"])
        ]
        if not valid(path, large):
            with concurrent.futures.ThreadPoolExecutor(int(sys.argv[1])) as download:
                parts = list(download.map(chunk, range(0, total, size)))
            tmp = folder / "model.safetensors.tmp"
            with tmp.open("wb") as out:
                for part in parts:
                    with part.open("rb") as source:
                        shutil.copyfileobj(source, out)
            assert valid(tmp, large), tmp
            tmp.replace(path)
            for part in parts:
                part.unlink()
        for f in futures:
            f.result()
    print("verified", path, total, flush=True)
