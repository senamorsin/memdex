"""Build the 100-image demo using BGE-M3 and the published OCR and caption tables."""

import json
from pathlib import Path

from src.index import write_index


if __name__ == "__main__":
    meta = Path("artifacts/indexes/validation/meta.json")
    if meta.exists() and json.loads(meta.read_text())["model"] != "bge":
        raise SystemExit(
            "Найден другой индекс validation. Для готового индекса используйте "
            'CUDA_VISIBLE_DEVICES="" bash experiments/serve.sh validation'
        )
    profile = json.loads(Path("experiments/frozen.json").read_text())["production"]
    write_index("validation", **(profile | {"model": "bge"}))
