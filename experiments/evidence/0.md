---
license: apache-2.0
language:
- ru
- en
library_name: sentence-transformers
pipeline_tag: sentence-similarity
base_model: deepvk/RuModernBERT-base
tags:
- sentence-transformers
- sentence-similarity
- feature-extraction
- embeddings
- mteb
- russian
datasets:
- epfml/FineWeb2-HQ
- deepvk/cultura_ru_edu
- wikimedia/wikipedia
- HuggingFaceFW/fineweb-edu
- codefuse-ai/F2LLM-v2
- hotchpotch/wikipedia-multilingual-synthetic-ir-query
- miracl/miracl
- castorini/mr-tydi
- deepvk/ru-WANLI
- d0rj/geo-reviews-dataset-2023
- zloelias/lenta-ru
- mlsa-iai-msu-lab/ru_sci_bench
- NiGuLa/Russian_Inappropriate_Messages
- its5Q/yandex-q
- blinoff/kinopoisk
- merionum/ru_paraphraser
- mteb/GeoreviewClassification
- ai-forever/georeview-clustering-p2p
- ai-forever/inappropriateness-classification
- ai-forever/kinopoisk-sentiment-classification
- ai-forever/ru-reviews-classification
- ai-forever/ru-scibench-grnti-classification
- ai-forever/ru-scibench-oecd-classification
- ai-forever/sensitive-topics-classification
- mteb/amazon_massive_intent
- mteb/amazon_massive_scenario
---

# Kasya-embed-150M

**Kasya-embed-150M** is a Russian text embedding model with 150M parameters. It is built on
[`deepvk/RuModernBERT-base`](https://huggingface.co/deepvk/RuModernBERT-base), distilled from
[`ai-sage/Giga-Embeddings-instruct-10B-A1.8B-0826`](https://huggingface.co/ai-sage/Giga-Embeddings-instruct-10B-A1.8B-0826)
and then fine-tuned contrastively.

## Highlights

- **First on ruMTEB among models under 1B parameters.** 73.37 on `MTEB(rus, v1.1)` (23 tasks) against 71.03 for the
  next model, all scored on one stack (November 2026).
- **Best retrieval under 1B.** 77.44 on the three retrieval tasks, above FRIDA (77.12, 823M parameters). First in
  five of the seven task types among the models compared below: classification, clustering, multi-label
  classification, reranking and retrieval.
- **34% zero-shot.** Eight of the 23 tasks were not used in training or model selection of this model: no split of
  their datasets was used.
- **Small and fast.** 150M parameters, 768-dimensional vectors, inputs up to 2048 tokens; on a CPU a search query
  takes 13-24 ms (see [Speed](#speed)).

| | |
|---|---|
| Parameters | 150M |
| Embedding dimension | 768 |
| Maximum input | 2048 tokens |
| Pooling | mean, L2-normalized output |
| Languages | Russian; English and code as secondary |
| Instructions | required for queries, none for documents |
| License | Apache-2.0 |

## Usage

The model is instruction-based. A query, or a text of a symmetric task (similarity, classification, clustering), is
encoded with an instruction in the form `Instruct: {instruction}\nQuery: {text}`. Retrieval documents are encoded
without any prompt. The prompts below are stored in the model's config, so `prompt_name` is enough.

### Sentence Transformers

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("Quakeer444/Kasya-embed-150M")

queries = ["Как приучить котёнка к лотку?"]
documents = [
    "Поставьте лоток в тихое место и сажайте туда котёнка после сна и еды: через несколько дней он привыкнет.",
    "Прогноз погоды на выходные: в Москве ожидается дождь.",
]

query_embeddings = model.encode(queries, prompt_name="query")
document_embeddings = model.encode(documents)  # documents take no prompt

print(model.similarity(query_embeddings, document_embeddings))
```

Symmetric tasks use the same prompt on both sides:

```python
embeddings = model.encode(
    ["Кошка весь день спала на подоконнике",
     "Весь день кошка проспала на окне"],
    prompt_name="STS",
)
```

A task of your own gets a one-sentence instruction in the same format:

```python
embeddings = model.encode(texts, prompt="Instruct: Classify the topic of a support ticket\nQuery: ")
```

### Prompts

| `prompt_name` | Instruction | Use for |
|---|---|---|
| `query` | Given a query, retrieve relevant passages | search queries |
| `document` | (empty) | documents and passages |
| `STS` | Retrieve semantically similar text | similarity, paraphrase, deduplication |
| `PairClassification` | Retrieve semantically similar text | pair classification |
| `Classification` | Classify user passages. | classification features |
| `MultilabelClassification` | Classify user passages. | multi-label classification features |
| `Clustering` | Identify categories in user passages. | clustering |

The config also holds a prompt for each of the 23 ruMTEB tasks under the task's name (for example
`RuBQRetrieval-query`, `KinopoiskClassification`); `mteb` picks them up by itself.

### 16-bit weights and ONNX

The scores of this card are those of the fp32 weights (`model.safetensors`). The repository also holds the same weights
in 16 bits and three ONNX files of the transformer. All of them keep the scores; which one is fastest depends on the
hardware (see [Speed](#speed)).

| Format | File | Size | ruMTEB, 23 tasks | Use it for |
|---|---|---:|---:|---|
| fp32 | `model.safetensors`, the default | 596 MB | 73.37 | CPUs |
| fp16 | `model.fp16.safetensors` | 298 MB | 73.38 | GPUs: about twice as fast, half the memory and the download |
| bf16 | either file, `model.bfloat16()` | - | 73.37 | GPUs; Intel CPUs with AMX: 3.5 times as fast |
| ONNX fp32 | `onnx/model.onnx` | 597 MB | 73.37 | runtimes without PyTorch |
| ONNX fp16 | `onnx/model_fp16.onnx` | 299 MB | 73.38 | half the download; slower than ONNX fp32 on a CPU |
| ONNX 8-bit weights | `onnx/model_int8_weights.onnx` | 279 MB | 73.37 | the smallest download; slower than ONNX fp32 on a CPU |

`model.fp16.safetensors` holds the fp32 weights cast to 16 bits:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("Quakeer444/Kasya-embed-150M", model_kwargs={"variant": "fp16"})
model.half()  # on a GPU; model.bfloat16() on a GPU or on a CPU with AMX
```

`model.half()` after the default loading gives the same vectors.

`onnx/` holds ONNX files of the transformer; Sentence Transformers applies the pooling, the Dense layer and the
normalization from the repository's modules, any other runtime has to apply them itself:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "Quakeer444/Kasya-embed-150M",
    backend="onnx",
    model_kwargs={"file_name": "onnx/model_int8_weights.onnx"},
)
```

The ONNX backend needs `optimum-onnx` and `onnxruntime` (`optimum-onnx` 0.1.0 requires `transformers` below 4.58). The
8-bit file keeps its activations in fp32 and needs ONNX Runtime with 8-bit `MatMulNBits` (checked on 1.32.0).

fp16, bf16, ONNX fp16 and ONNX 8-bit weights were scored on all 23 tasks of `MTEB(rus, v1.1)` on the stack of this
card: no task moves by more than 0.21 against fp32, and the minimum cosine between a format's vector and the fp32
vector of the same text is 0.994-0.997 over 4,000 texts. ONNX fp32 reproduces the fp32 vectors (cosine 1.000000) and
was scored on 15 of the tasks. The formats were chosen on the 15 tasks outside the zero-shot set and on these cosines;
the eight zero-shot tasks were scored afterwards, as a check.

Do not use the stock dynamic int8 presets of Sentence Transformers or 4-bit weights with this model: they break its
vectors (minimum cosine to fp32 0.60 and 0.75; an int8 preset loses 2.52 on the four tasks it was scored on).

## Evaluation

`MTEB(rus, v1.1)`, all models scored by us on one stack (`mteb` 2.26.33), each with its own prompts.

| | Kasya-embed-150M | FRIDA | Giga-Embeddings-instruct-480M | komaru_embeddings | BERTA |
|---|---:|---:|---:|---:|---:|
| Parameters | 150M | 823M | 484M | 128M | 128M |
| **Mean (Task)** | **73.37** | 71.03 | 70.97 | 70.92 | 69.02 |
| Mean (TaskType) | **70.38** | 68.95 | 68.44 | 69.08 | 67.31 |
| Classification (9) | **77.96** | 73.71 | 75.15 | 74.29 | 71.22 |
| Clustering (3) | **69.96** | 67.37 | 63.36 | 66.89 | 64.67 |
| MultilabelClassification (2) | **56.61** | 52.26 | 54.79 | 54.65 | 52.14 |
| PairClassification (1) | 64.92 | 66.37 | 65.08 | **70.16** | 65.74 |
| Reranking (2) | **71.64** | 71.50 | 70.78 | 70.27 | 69.71 |
| Retrieval (3) | **77.44** | 77.12 | 76.08 | 73.26 | 73.96 |
| STS (3) | 74.10 | **74.33** | 73.81 | 74.07 | 73.72 |

BERTA is scored with `search_document: ` on retrieval documents; with its shipped config it scores 68.45. The
leaderboard's numbers for these models, obtained with other `mteb` versions: FRIDA 70.95,
Giga-Embeddings-instruct-480M 70.96, komaru_embeddings 70.92, BERTA 69.39.

Per task (✓ marks a zero-shot task):

| Task | Type | Score | Zero-shot |
|---|---|---:|:---:|
| GeoreviewClassification | Classification | 62.00 | |
| HeadlineClassification | Classification | 83.33 | ✓ |
| InappropriatenessClassification | Classification | 85.48 | |
| KinopoiskClassification | Classification | 73.40 | |
| MassiveIntentClassification | Classification | 87.75 | |
| MassiveScenarioClassification | Classification | 91.61 | |
| RuReviewsClassification | Classification | 78.75 | |
| RuSciBenchGRNTIClassification | Classification | 76.00 | |
| RuSciBenchOECDClassification | Classification | 63.32 | |
| GeoreviewClusteringP2P | Clustering | 79.08 | |
| RuSciBenchGRNTIClusteringP2P | Clustering | 71.53 | |
| RuSciBenchOECDClusteringP2P | Clustering | 59.26 | |
| CEDRClassification | MultilabelClassification | 64.94 | ✓ |
| SensitiveTopicsClassification | MultilabelClassification | 48.28 | |
| TERRa | PairClassification | 64.92 | ✓ |
| MIRACLReranking | Reranking | 66.53 | |
| RuBQReranking | Reranking | 76.74 | ✓ |
| MIRACLRetrievalHardNegatives.v2 | Retrieval | 72.53 | |
| RiaNewsRetrievalHardNegatives.v2 | Retrieval | 85.09 | ✓ |
| RuBQRetrieval | Retrieval | 74.71 | ✓ |
| RUParaPhraserSTS | STS | 77.00 | |
| STS22 | STS | 65.82 | ✓ |
| RuSTSBenchmarkSTS | STS | 79.47 | ✓ |

### Speed

128-token passages and a 16-token query, no prompt. For each machine the fastest format and, where it differs, fp32:

| Hardware | Format | Passages per second | 10,000 passages | One query |
|---|---|---:|---:|---:|
| NVIDIA RTX PRO 6000 | fp16 | 2,035 | 4.2 s | 11 ms |
| | fp32 | 817 | 10.1 s | 10 ms |
| Apple M6, GPU (MPS) | fp16 | 173 | 48 s | 6 ms |
| | fp32 | 93 | 94 s | 8 ms |
| Intel Xeon Platinum 8481C, 11 cores, AMX | bf16 | 97 | 91 s | 20 ms |
| | fp32 | 26 | 318 s | 24 ms |
| Apple M6, CPU | fp32 | 45 | 219 s | 13 ms |
| AMD Ryzen 9 9950X3D, 16 cores | fp32 | 28 | - | 18 ms |

On a GPU call `model.half()` or `model.bfloat16()`; on an Intel CPU with AMX (Sapphire Rapids and later) call
`model.bfloat16()`; on other CPUs keep fp32: on the Apple M6 CPU fp16 and bf16 run 6-9 times slower than fp32. Set the
number of threads to the number of physical cores. Peak memory in these runs: 1.6-1.9 GB of RAM on a CPU in fp32, 2.0 GB
of GPU memory in fp32 and 1.0 GB in 16 bits. The Ryzen was measured in fp32 only, on the previous checkpoint of the
same architecture.

ONNX Runtime on a CPU is not faster than PyTorch in throughput (ONNX fp32: 24 against 26 passages per second on the
Xeon, 27 against 45 on the M6), but it answers one query sooner (15 against 24 ms, 10 against 14 ms). On the M6 the
ONNX files ran with the CPU provider; the CoreML provider failed on this graph (ONNX Runtime 1.32.0).

## Zero-shot tasks

Eight tasks are zero-shot by `mteb`'s definition (no split of the dataset a task is derived from is used):
RiaNewsRetrievalHardNegatives.v2, STS22, RuBQRetrieval, RuBQReranking, TERRa, RuSTSBenchmarkSTS, CEDRClassification
and HeadlineClassification. For these tasks:

- no split was used as distillation text, fine-tuning row, candidate or negative;
- no split was used for model selection, prompt choice or any quality gate;
- exact copies of their texts and texts that share long fragments with them were removed from every other source
  (the RuBQ and RIA corpora and English STS-B with its Russian translation included; ParaPhraser Plus headlines were
  removed from every source but the official RUParaPhraserSTS train split);
- their test splits were evaluated once, on the final model.

The filter matches long word sequences, so another revision of the same Wikipedia paragraph can pass it: for 489 of
the 56,826 RuBQ corpus passages (0.86%) some training text holds at least half of the passage, and none holds a whole
one.

For the other 15 tasks the official train splits are used as published, as in the models above, and no scored split
is read for training. These datasets repeat texts between splits and between sibling tasks, so about 3,200 train rows
equal a test text: RuReviews train and test 763, Inappropriateness test in SensitiveTopics train 639 and the reverse
237, RuSciBench OECD test in GRNTI train 548 and the reverse 510, GeoreviewClusteringP2P test in
GeoreviewClassification train 231, MASSIVE 227, RUParaPhraserSTS 27.

The teacher was trained by its authors; its papers name MS MARCO, NQ, SQuAD, MIRACL and Mr.TyDi and describe the rest
of its data as non-public. The 34% counts our own training data and those named sets.

## Training

1. **Distillation.** The student learns to reproduce the teacher's vectors for texts encoded with the same
   instructions the benchmark uses: two epochs over 4.68M texts and a third over 7.41M texts.
2. **Contrastive fine-tuning.** Three runs of 8,000, 3,000 and 4,500 steps at batch 256: InfoNCE (temperature 0.02)
   with hard negatives mined on the teacher's vectors, plus a KL term to the teacher's scores. Checkpoints are
   averaged between runs.
3. **Release build.** The 768 → 1536 projection used in training is folded into an equivalent 768 → 768 layer, so the
   published vectors have 768 dimensions; cosine similarities change by at most 0.0012.

Every choice (checkpoint, averaging weight, prompt) was made on a held-out validation set that holds no scored
benchmark text and no split of the zero-shot tasks.

### Training data

All data is used for training only and is not redistributed. Every source but the official train splits was filtered
against the scored splits of all 23 tasks, and every source against every split of the eight zero-shot tasks.
Licenses to note: `ai-forever/inappropriateness-classification` and `ai-forever/sensitive-topics-classification` are
CC BY-NC-SA 4.0, and `zloelias/lenta-ru` states no license.

Distillation texts (no labels, the teacher's vectors as targets):

| Source | Content |
|---|---|
| [epfml/FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ) (`rus_Cyrl`), [deepvk/cultura_ru_edu](https://huggingface.co/datasets/deepvk/cultura_ru_edu) | Russian web texts |
| [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) (`20231101.ru`) | Russian Wikipedia paragraphs |
| [hotchpotch/wikipedia-multilingual-synthetic-ir-query](https://huggingface.co/datasets/hotchpotch/wikipedia-multilingual-synthetic-ir-query) (`ru-short_doc`) | questions with their Wikipedia paragraphs |
| [miracl/miracl](https://huggingface.co/datasets/miracl/miracl), [castorini/mr-tydi](https://huggingface.co/datasets/castorini/mr-tydi) | Russian train questions and passages |
| [zloelias/lenta-ru](https://huggingface.co/datasets/zloelias/lenta-ru) | news titles and articles |
| [d0rj/geo-reviews-dataset-2023](https://huggingface.co/datasets/d0rj/geo-reviews-dataset-2023), [blinoff/kinopoisk](https://huggingface.co/datasets/blinoff/kinopoisk) | reviews |
| [mlsa-iai-msu-lab/ru_sci_bench](https://huggingface.co/datasets/mlsa-iai-msu-lab/ru_sci_bench) | paper titles and abstracts, Russian and English |
| [NiGuLa/Russian_Inappropriate_Messages](https://huggingface.co/datasets/NiGuLa/Russian_Inappropriate_Messages) | short messages |
| [its5Q/yandex-q](https://huggingface.co/datasets/its5Q/yandex-q), `webfaq_rus` of [codefuse-ai/F2LLM-v2](https://huggingface.co/datasets/codefuse-ai/F2LLM-v2) | questions and answers |
| [deepvk/ru-WANLI](https://huggingface.co/datasets/deepvk/ru-WANLI) (train) | premises and hypotheses |
| [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), ParaCrawl en-ru, CodeSearchNet and CoSQA of [codefuse-ai/F2LLM-v2](https://huggingface.co/datasets/codefuse-ai/F2LLM-v2) | English texts, English-Russian pairs, code |
| Train splits of the 15 non-zero-shot ruMTEB tasks | texts of the label and pair tasks |
| About 460K LLM-written Russian texts (generators: deepseek-flash, glm-5.3-flash, gpt-6-luna) | distillation inputs only; not published |

Fine-tuning rows (first run; the later runs use the same sources):

| Source | Rows | Used as |
|---|---:|---|
| Wikipedia questions (`hotchpotch`, consistency-filtered, hard negatives) | 1,163,785 | retrieval |
| Lenta title → topic | 115,121 | classification |
| ru-WANLI train | 99,775 | pairs |
| geo-reviews review → rubric | 85,508 | classification |
| WebFAQ ru | 67,626 | retrieval |
| yandex-q | 45,607 | retrieval |
| GeoreviewClassification train / validation | 44,642 / 4,437 | classification |
| RuReviewsClassification train / validation | 38,826 / 12,971 | classification |
| InappropriatenessClassification train / validation | 35,633 / 3,565 | classification |
| SensitiveTopicsClassification train | 25,168 | classification |
| RuSciBench GRNTI train (classification and clustering) | 25,035 | classification |
| RuSciBench OECD train (classification and clustering) | 24,485 | classification |
| Lenta title → article | 23,720 | retrieval |
| MassiveIntent / MassiveScenario train | 9,776 / 9,776 | classification |
| KinopoiskClassification train / validation | 9,448 / 1,328 | classification |
| RUParaPhraserSTS train | 4,925 | pairs |
| MIRACL ru train (judged negatives) | 2,854 | retrieval |

The validation splits listed above are not scored by the benchmark (those tasks are scored on test).

## Limitations

- Russian is the target language; English and code are secondary. Other languages were not trained.
- Queries need an instruction; a text encoded without one gives weaker vectors. Documents take none.
- Eight tasks are evaluated zero-shot. On three of them (HeadlineClassification, CEDRClassification,
  RuSTSBenchmarkSTS) models that train on the task's own train split score higher.
- Inputs are truncated at 2048 tokens, the length used in training and evaluation.
- Scores were obtained with `transformers` 4.53.3 and `sentence-transformers` 4.1.0. With `transformers` 5.24.0 and
  `sentence-transformers` 6.3.0 the model gives the same vectors (mean cosine 0.999997, minimum 0.9977 on our check).

## License and credits

The model is released under Apache-2.0. It is a fine-tune of
[`deepvk/RuModernBERT-base`](https://huggingface.co/deepvk/RuModernBERT-base) (Apache-2.0, revision `797f7ff`). The
distillation teacher is
[`ai-sage/Giga-Embeddings-instruct-10B-A1.8B-0826`](https://huggingface.co/ai-sage/Giga-Embeddings-instruct-10B-A1.8B-0826)
(MIT, revision `025be2d`).

Author: Aleksandr Smirnov ([Quakeer444](https://huggingface.co/Quakeer444)). Kasya is the author's cat.

## Citation

```bibtex
@misc{kasya_embed_150m,
  title  = {Kasya-embed-150M: a Russian text embedding model},
  author = {Aleksandr Smirnov (Quakeer444)},
  year   = {2026},
  url    = {https://huggingface.co/Quakeer444/Kasya-embed-150M}
}
```
