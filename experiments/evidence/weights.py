"""Fetch the frozen HF encoder revisions and verify large files against LFS metadata."""

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


def model(i):
    file = "topq" if i == 5 else 0 if i == 6 else i
    d = json.loads(Path(f"experiments/evidence/{file}.json").read_text())
    root = Path("models") / d["id"].split("/")[-1]
    for item in sorted(d["siblings"], key=lambda x: x["size"]):
        fn = item["rfilename"]
        weight = "onnx/model_int8_weights.onnx" if i == 0 else "model.fp16.safetensors" if i == 6 else "model.safetensors"
        if fn not in (
            weight,
            "vocab.txt",
            "tokenizer_config.json",
            "tokenizer.json",
            "config.json",
            "special_tokens_map.json",
            "2_Dense/model.safetensors",
            "2_Dense/config.json",
            "configuration_gigarembed.py",
            "modeling_gigarembed.py",
        ):
            continue
        path = root / (Path(fn).name if fn.startswith("onnx/") else fn)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = Path(str(path) + ".part")
        if not path.exists():
            for _ in range(120):
                if partial.exists() and partial.stat().st_size == item["size"]:
                    break
                url = f"https://huggingface.co/{d['id']}/resolve/{d['sha']}/{fn}"
                subprocess.call(
                    [
                        "curl",
                        "-LsSf",
                        "--connect-timeout",
                        "45",
                        "--max-time",
                        "210",
                        "-C",
                        "-",
                        url,
                        "-o",
                        str(partial),
                    ]
                )
                if partial.exists() and partial.stat().st_size == item["size"]:
                    break
                time.sleep(2)
            assert partial.stat().st_size == item["size"], partial
            partial.rename(path)
        if "lfs" in item:
            assert hashlib.sha256(path.read_bytes()).hexdigest() == item["lfs"]["sha256"]
        print(path, flush=True)


if __name__ == "__main__":
    for i in sys.argv[1:]:
        model(int(i))
