#!/bin/bash
set -eu
rev=5617a9f61b028005a4858fdac845db406aefb181
mkdir -p models/bge-m3
for fn in config.json pytorch_model.bin tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model;do
  if ! test -s models/bge-m3/"$fn";then
    curl -Lf --retry 5 -C - "https://huggingface.co/BAAI/bge-m3/resolve/$rev/$fn" -o models/bge-m3/"$fn".part
    mv models/bge-m3/"$fn".part models/bge-m3/"$fn"
  fi
done
sha256sum -c experiments/bge.sha256
