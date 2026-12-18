---

title: RusBEIR Lite

emoji: 🏆

colorFrom: indigo

colorTo: green

sdk: static

pinned: false

license: mit

short_description: RusBEIR-lite Leaderboard

models:
  - AGmind/strizh-ru-retriever
  - ai-forever/FRIDA
  - ai-forever/ru-en-RoSBERTa
  - ai-sage/Giga-Embeddings-instruct
  - ai-sage/Giga-Embeddings-instruct-3B-0826
  - ai-sage/Giga-Embeddings-instruct-480M-0826
  - ai-sage/Giga-Retrieval-instruct
  - BAAI/bge-m3
  - BAAI/bge-reranker-V2-M3
  - cointegrated/rubert-tiny2
  - deepvk/USER2-base
  - deepvk/USER2-small
  - deepvk/USER-bge-m3
  - google/embeddinggemma-300m
  - intfloat/multilingual-e5-base
  - intfloat/multilingual-e5-large
  - intfloat/multilingual-e5-small
  - IIIaHTu/komaru_embeddings
  - IIIaHTu/komugi_embeddings
  - Qwen/Qwen3-Embedding-0.6B
  - Qwen/Qwen3-Reranker-0.6B
  - Qwen/Qwen3-Reranker-4B
  - sentence-transformers/LaBSE
  - sergeyzh/BERTA
  - sergeyzh/BERTA-uncased
  - sergeyzh/rubert-base-retriever
  - sergeyzh/rubert-mini-frida
  - sergeyzh/rubert-mini-retriever
  - sergeyzh/rubert-mini-uncased
  - sergeyzh/rubert-tiny-lite
  - sergeyzh/rubert-tiny-retriever
  - sergeyzh/rubert-tiny-turbo
  - Quakeer444/Kasya-embed-150M
  - Snowflake/snowflake-arctic-embed-l-v2.0
  
---

# About rusBEIR-lite

rusBEIR-lite — облегчённая версия полного бенчмарка [rusBEIR](https://huggingface.co/spaces/kaengreg/rusBEIR). Для сокращения времени тестирования исключены задачи, выполнение которых занимало более 60 минут для [BGE-Reranker-v2-m3](https://huggingface.co/BGE-Reranker-v2-m3).

Пропуск 6 наиболее затратных по времени задач из 29 (rus-mmarco, rus-miracl, rus-cqadupstack, ria-news, wikifacts-articles, wikifacts-para) сократил время тестирования примерно в 3 раза — до 10–12 часов на модель.

# About rusBEIR

rusBEIR is a Russian BEIR-style benchmark for zero-shot information retrieval. The leaderboard is backed by a plain JSONL file, so every row can be reviewed or mirrored to a Hugging Face Dataset.

Verified rows should point to reproducible logs or a commit with generated retrieval results.

Project repository: [kaengreg/rusBEIR](https://github.com/kaengreg/rusBEIR)
