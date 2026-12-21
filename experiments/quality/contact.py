"""Private, numbered contact sheets for pre-screened candidates. No votes or scores."""

import argparse
import base64
import subprocess
import tempfile
from pathlib import Path

from experiments.quality.context import ROOT, digest, read


def inspect(group, page=24):
    records = read(ROOT / f"{group}.json")
    out = ROOT / "inspection"
    out.mkdir(exist_ok=True, mode=0o700)
    snap = Path.home() / "snap/firefox/common"
    with tempfile.TemporaryDirectory(dir=snap if snap.is_dir() else None) as folder:
        profile = Path(folder)
        for start in range(0, len(records), page):
            grid = [
                '<!doctype html><meta charset="utf-8"><style>body{display:grid;grid-template-columns:repeat(4,320px);margin:0;background:#ccc}div{text-align:center;font:700 18px Arial;border:1px solid #444}img{width:318px;height:244px;object-fit:contain;display:block}</style>'
            ]
            for i, r in enumerate(records[start : start + page], start):
                path = (
                    Path(r["image_path"])
                    if "image_path" in r
                    else Path.home() / "Downloads/memachh" / r["filename"]
                )
                if path.is_symlink() or digest(path) != r.get("sha256", r["id"]):
                    raise ValueError("image changed")
                image = base64.b64encode(path.read_bytes()).decode()
                grid.append(f'<div>{i}<img src="data:image/jpeg;base64,{image}"></div>')
            html = profile / "page.html"
            html.write_text("".join(grid))
            scratch = profile / "review.png"
            subprocess.run(
                [
                    "firefox",
                    "--headless",
                    "--no-remote",
                    "--profile",
                    profile,
                    "--window-size",
                    f"1280,{(len(grid) + 2) // 4 * 268}",
                    "--screenshot",
                    scratch,
                    html.as_uri(),
                ],
                check=True,
                timeout=60,
            )
            target = out / f"{group}-{start}.png"
            target.write_bytes(scratch.read_bytes())
            print(target, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("group")
    inspect(ap.parse_args().group)
