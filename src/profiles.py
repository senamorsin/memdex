"""One mapping from VLM profiles to the OCR consumed in each run."""

from pathlib import Path

OCR512 = "v5_mobile_original_512_cpu"
MEDIUM = "v5_mobile_cyr_medium_original_512_cpu"
CYR = "v5_mobile_cyr_small_original_512_cpu"
OCR960 = "v5_mobile_original_960_cpu"


def source(name):
    if name.endswith("_cyr_medium"):
        return MEDIUM
    if name.endswith("_cyr_small"):
        return CYR
    if "_ocr" in name:
        return OCR960
    return OCR512


def full_ocr(profile):
    if profile == MEDIUM:
        return Path("results/full/cyr_medium/ocr.parquet")
    if profile == CYR:
        return Path("results/full/cyr_small/ocr.parquet")
    if profile == OCR512:
        return Path("results/full/ocr.parquet")
    raise ValueError(f"No corpus OCR for {profile}")
