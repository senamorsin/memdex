#!/usr/bin/env bash
# One sequential transfer at a time. Resume incomplete HTTP ranges.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-qwen35_2b}" in
    qwen35_2b)
        repo=unsloth/Qwen3.5-2B-GGUF
        revision=f6d5376be1edb4d416d56da11e5397a961aca8ae ;;
    lfm3_2b)
        repo=LiquidAI/LFM3-VL-2B-GGUF
        revision=1add221a5ea6c047fcf1eaaf2d247939d7cf8849 ;;
    gemma4_e2b)
        repo=unsloth/gemma-4-E2B-it-GGUF
        revision=0314792d7f1f7e229411f620751375812bb9faf2 ;;
    *) echo "Use qwen35_2b, lfm3_2b or gemma4_e2b" >&2; exit 2 ;;
esac
dest="models/${repo#*/}"
mkdir -p "$dest"
download_gguf() {
    local file="$1" digest="$2" maxbytes="$3"
    local target="$dest/$file"
    if [[ -f "$target" ]]; then
        echo "$digest  $target" | sha256sum -c -
        return
    fi
    for try in {1..45}; do
        if [[ -f "$target.part" && $(stat -c %s "$target.part") == "$maxbytes" ]]; then break; fi
        curl --fail --location --silent --show-error --speed-limit 32768 --speed-time 90 --connect-timeout 20 \
            --continue-at - "https://huggingface.co/$repo/resolve/$revision/$file" \
            --output "$target.part" --write-out "$file code=%{http_code} s=%{time_total} Bps=%{speed_download}\n" && break
        sleep 10
    done
    echo "$digest  $target.part" | sha256sum -c -
    mv "$target.part" "$target"
}
if [[ "${1:-qwen35_2b}" == lfm3_2b ]]; then
    download_gguf LFM3-VL-2B-QAD-Q4_0.gguf 621c455376cb96a20891697deb9975c6fb47dd5ea98ed3ad1f3b7e8f24f0b1e6 1049615648
    download_gguf mmproj-LFM3-VL-2B-Q8_0.gguf c5c5b58d544a18da919172d2d0368090ea1a4a351b6feb7f8a326a264a5918ab 203031872
elif [[ "${1:-qwen35_2b}" == gemma4_e2b ]]; then
    download_gguf gemma-4-E2B-it-Q4_K_M.gguf 740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8 3106738272
    download_gguf mmproj-F16.gguf 140be8d7849741f88c50757d529b84373ee8e27052cc2236855b537f4a8215fa 985654080
else
    download_gguf Qwen3.5-2B-Q4_K_M.gguf aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223 1280835840
    download_gguf mmproj-F16.gguf 7035e9cb8d7c6a9681d07eef9a364783e86ea4cd73faab2eabb4f43a101830c7 668227264
fi
