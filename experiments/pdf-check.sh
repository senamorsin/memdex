#!/bin/bash
set -eu
mkdir -p results/qa
pdftoppm -scale-to 440 -png "results/${1:-Memdex-dev}.pdf" results/qa/check
pdfinfo "results/${1:-Memdex-dev}.pdf" |grep -E "Pages|Page size|File size"
