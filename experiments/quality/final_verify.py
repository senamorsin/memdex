"""Compare the active local service to the release, without sending a search query."""

from collections import Counter

import httpx
import pyarrow.parquet as pq

from experiments.quality.context import digest, read
from src.final_catalogue import CURRENT, SOURCES
from src.watermark_filter import PATH


def verify():
    state = read(CURRENT / "selection.json")
    summary = state["summary"]
    rows = pq.read_table(
        CURRENT / "extra.parquet", columns=["id", "source", "image_path"]
    ).to_pylist()
    counts = Counter(r["source"] for r in rows)
    with httpx.Client(
        base_url="http://127.0.0.1:8731", trust_env=False, timeout=20
    ) as client:
        info = client.get("/api/info").raise_for_status().json()
        if (
            info["count"] != summary["total"]
            or info["final_counts"] != summary["public"]
            or info["count"] != sum(info["final_counts"].values())
            or info["base_excluded_count"] + info["final_counts"]["base"]
            != summary["previous"]
            or not info["screened"]
            or not info["fusion"]
            or info["device"] != "cuda"
            or info["watermark_count"] != len(read(PATH)["marked"])
            or len(info["examples"]) != 8
            or len({r["id"] for r in info["examples"]}) != 8
        ):
            raise ValueError("Unexpected search profile or release")
        if (
            client.get("/api/progress").raise_for_status().json()["total"]
            != info["count"]
        ):
            raise ValueError("Catalogue size differs")
        for source in SOURCES:
            if info["final_counts"][source] != counts[source] or not counts[source]:
                raise ValueError("Wrong source count")
            row = next(r for r in rows if r["source"] == source)
            key = row["id"]
            item = client.get("/api/meme/" + key).raise_for_status().json()
            image = client.get("/image/" + key).raise_for_status()
            if (
                item["id"] != key
                or "image_path" in item
                or not item["caption"]
                or not image.headers["content-type"].startswith("image/")
                or digest(row["image_path"]) != key[4:]
            ):
                raise ValueError("Invalid external card")
        for key in state["base_excluded"][:3]:
            if any(
                client.get(prefix + key).status_code != 404
                for prefix in ("/api/meme/", "/image/")
            ):
                raise ValueError("Excluded card returned")
        for tag in info["tag_options"][:3]:
            result = (
                client.get(
                    "/api/tag", params={"kind": tag["key"], "value": tag["value"]}
                )
                .raise_for_status()
                .json()
            )
            if result["total"] != tag["count"] or any(
                row["id"] in state["base_excluded"] for row in result["items"]
            ):
                raise ValueError("Inconsistent tag index")
        print(
            "Verified", info["count"], info["device"], info["final_counts"], flush=True
        )


if __name__ == "__main__":
    verify()
