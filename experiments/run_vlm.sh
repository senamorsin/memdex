#!/usr/bin/env bash
# Usage: bash experiments/run_vlm.sh {validation|full} {image|ocr|fast|balanced} [--max-new 500|--follow 120]
set -euo pipefail
cd "$(dirname "$0")/.."
py="${VLM_PYTHON:-.vlm-env/bin/python}"
port="${VLM_PORT:-11440}"
variant="${VLM_VARIANT:-qwen3vl4_q4}"
case "$variant" in
    qwen3vl4_q4) model=qwen3-vl:4b-instruct-q4_K_M ;;
    qwen35_2b) model=qwen3.5:2b ;;
    lfm3_2b) model=lfm3-vl:2b ;;
    gemma4_e2b) model=gemma4:e2b ;;
    *) echo "Unsupported VLM_VARIANT: $variant" >&2; exit 2 ;;
esac
case "${1:-}" in
    full)
        input=data/full/memes.parquet
        extra=(--partial data/full/partial.parquet)
        ocr=results/full/ocr.parquet
        output=results/full/vlm ;;
    validation)
        input=data/memes.parquet
        extra=()
        ocr=results/ocr/v5_mobile_original_960_cpu.parquet
        output=results/vlm ;;
    *) echo 'First argument: validation or full' >&2; exit 2 ;;
esac
visual=352
side=576
parallel=12
profile=${VLM_OCR_PROFILE:-default}
if [[ "$profile" != default && ( ( "$profile" != cyr_small && "$profile" != cyr_medium ) || "${2:-}" != balanced ) ]]; then
    echo "VLM_OCR_PROFILE=cyr_small or cyr_medium requires balanced" >&2
    exit 2
fi
case "${2:-}" in
    image) ;;
    ocr) extra+=(--ocr "$ocr") ;;
    fast) visual=160; side=416; parallel=20; extra+=(--ocr "$ocr") ;;
    balanced)
        visual=160; side=416; parallel=20
        if [[ "$1" == validation ]]; then ocr=results/ocr/v5_mobile_original_512_cpu.parquet; fi
        if [[ "$profile" != default ]]; then
            ocr=results/full/$profile/ocr.parquet
            if [[ "$1" == validation ]]; then ocr=results/ocr/v5_mobile_${profile}_original_512_cpu.parquet; fi
        fi
        extra+=(--ocr "$ocr" --balanced --ocr-profile "$profile") ;;
    *) echo 'Second argument: image, ocr, fast or balanced' >&2; exit 2 ;;
esac
# Gemma 4 accepts discrete budgets: 70, 140, 280, 560 or 1120.
if [[ "$variant" == gemma4_e2b ]]; then
    if [[ "$visual" == 160 ]]; then visual=140; else visual=280; fi
fi
shift 2
mkdir -p "$output"
if curl -sS --max-time 1 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
    echo "VLM port $port already occupied" >&2
    exit 1
fi
log="$output/llama-$port.log"
bash experiments/vlm_server.sh "$model" "$visual" "$parallel" "$port" > "$log" 2>&1 &
pid=$!
cleanup_vlm_server() {
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
}
trap cleanup_vlm_server EXIT
trap 'exit 130' INT TERM
for i in {1..120}; do
    if ! kill -0 "$pid" 2>/dev/null; then tail -20 "$log" >&2; exit 1; fi
    if curl --max-time 2 -fs "http://127.0.0.1:$port/health" >/dev/null; then
        if grep -q 'no usable GPU found' "$log"; then echo 'CUDA unavailable' >&2; exit 1; fi
        "$py" src/vlm.py --variant "$variant" --parallel "$parallel" --max-visual-tokens "$visual" \
            --max-side "$side" --port "$port" --input "$input" --out "$output" "${extra[@]}" "$@"
        exit 0
    fi
    sleep 1
done
echo "VLM startup timeout. See $log" >&2
exit 1
