"""Resumable ONNX downloads tied to HF revisions."""

import concurrent.futures as cf
import json
import subprocess as sp
import time
from pathlib import Path

models = {
    "intfloat/multilingual-e5-small": (
        "model_qint8_avx512_vnni.onnx",
        "614241f622f53c4eeff9890bdc4f31cfecc418b3",
    ),
    "Snowflake/snowflake-arctic-embed-l-v2.0": (
        "model_int8.onnx",
        "ac6544c8a46e00af67e330e85a9028c66b8cfd9a",
    ),
}


def fetch(item):
    repo, (file, sha) = item
    path = Path("models") / repo.split("/")[-1]
    path.mkdir(exist_ok=True)
    if not sha:
        sha = json.loads((path / "hf.json").read_text())["sha"]
    for name in [
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
        "onnx/" + file,
    ]:
        dest = path / Path(name).name
        if dest.exists():
            continue
        url = f"https://huggingface.co/{repo}/resolve/{sha}/{name}"
        partial = str(dest) + ".partial"
        for _ in range(160):
            if sp.call(["curl", "-fsSL", "--max-time", "210", "-C", "-", url, "-o", partial]) == 0:
                Path(partial).replace(dest)
                break
            time.sleep(2)
        else:
            raise RuntimeError(url)


if __name__ == "__main__":
    with cf.ThreadPoolExecutor(2) as pool:
        list(pool.map(fetch, models.items()))
