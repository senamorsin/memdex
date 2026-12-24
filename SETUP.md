# Memdex после клонирования

Для первого поиска достаточно **100 изображений и одной модели BGE-M3**. Для основного каталога на **26 795 изображений** нужны ещё четыре архива, модели обработки изображений и GPU. Обе сборки используют одну и ту же проверочную сотню. Все команды выполняйте из корня проекта в Bash.

В Git есть исходники, интерфейс, тесты, разметка, результаты OCR и описания проверочной сотни, а также сводные метрики. Изображения, веса, векторы, индексы, полные выдачи, журналы и ответы участников хранятся локально. Для архивов Drive не установлена единая лицензия. Проверьте права на материалы перед распространением.

Редактор поддерживает [«Вписано»](#vpysano) и [LaMa](#lama).

## 1. Общие шаги

Проверено на Ubuntu 24.04 x86-64 с Python 3.12. Установите Git, curl и [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/senamorsin/memdex.git
cd memdex
uv sync --frozen
.venv/bin/python -m src.build_validation
.venv/bin/python -m src.judgments
sha256sum --check experiments/images.sha256
bash experiments/bge.sh
```

- `src.build_validation` скачивает два файла Parquet с Hugging Face из [yaneivan/memes_caption](https://huggingface.co/datasets/yaneivan/memes_caption) и [foldl/rumeme-desc](https://huggingface.co/datasets/foldl/rumeme-desc). [Ревизии](experiments/datasets.json) зафиксированы. Загрузка составляет около 581 МБ. Из первого набора берутся 60 JPEG, из второго 40. Можно заранее положить эти 100 файлов в `data/images/` по списку [images.sha256](experiments/images.sha256).
- Скрипты создают `data/memes.parquet`, запросы и эталоны. Даже для полного каталога `src.audit full` читает эту таблицу при проверке пересечений.
- `bge.sh` скачивает [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) в `models/bge-m3/` (около 2,2 ГиБ). В полной сборке модель заполняет совместимые векторы размерности 1024.

## 2. Демонстрация на CPU

Этот шаг можно пропустить при сборке полного каталога. Скрипт берёт [надписи](results/ocr/v5_mobile_cyr_small_original_512_cpu.parquet) и [описания](results/vlm/qwen3vl4_q4_balanced_cyr_small.parquet) из репозитория и строит индекс BGE-M3. В этом режиме работают поиск по тексту и описаниям, BM25 и сравнение результатов. Для гибридного поиска с Chopper переходите к шагу 3.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 .venv/bin/python -m experiments.demo_cpu
.venv/bin/python -m src.audit validation
CUDA_VISIBLE_DEVICES="" bash experiments/serve.sh validation
```

Откройте [сайт](http://127.0.0.1:8731) или [сведения об индексе](http://127.0.0.1:8731/api/info). Ожидаются `scope=validation`, `model=bge` и 100 записей. Остановка через Ctrl+C. При повторном запуске достаточно последней команды.

## 3. Полный каталог

На исходной машине использовались RTX 5060 Laptop с 8 ГиБ видеопамяти, 32 ГиБ ОЗУ, драйвер NVIDIA с CUDA 13 и [Ollama](https://ollama.com/download/linux) 0.40.21 с `llama-server`. Для сборки потребуется несколько десятков гигабайт на диске с учётом Python, PyTorch, исходников изображений, весов и индексов. Генерация описаний может занять много часов. Освободите GPU и остановите ранее запущенный сервер.

### Изображения

```bash
.venv/bin/python src/download_drive.py --jobs 3
sha256sum --check experiments/drive.sha256
.venv/bin/python src/corpus.py --workers 4 --skip-invalid
```

Загрузчик получает [четыре ZIP из Google Drive](https://drive.google.com/drive/folders/1N8Gt77mpD-b1Ovk5TDfSw1zLQaZtAIRX) общим объёмом 5,65 ГБ. При разрыве связи повторите первую команду. Для ручной загрузки используйте [прямые ссылки](experiments/drive.json) и поместите `memdex_ru.zip`, `memdex_en.zip`, `memes_ru_2.zip` и `memes_en_2.zip` в `data/full/archives/` без распаковки. Если доступ закрыт, запросите архивы у владельца папки.

В [исходном снимке](experiments/corpus.md) 28 281 запись. После обработки останется 26 795 изображений в `data/full/images/`. Сверьте `status.kept` в `data/full/memes.json`. Отдельный каталог ссылок `data/full/drive_files.parquet` необязателен. Без него карточка ссылается на архив с оригиналом.

### Модели и окружения

| Назначение | Источник | Локальный путь |
|---|---|---|
| Обнаружение текста | [PaddlePaddle/PP-OCRv5_mobile_det](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det) | `models/PP-OCRv5_mobile_det/` |
| Чтение надписей | [metrika-labs/PP-OCRv6_small_rec_cyrillic_onnx](https://huggingface.co/metrika-labs/PP-OCRv6_small_rec_cyrillic_onnx) | `models/PP-OCRv6_small_rec_cyrillic_onnx/` |
| Описание сцены | [Qwen3-VL 4B Q4_K_M](https://ollama.com/library/qwen3-vl:4b-instruct-q4_K_M) | Хранилище Ollama с моделью и проектором |
| Смысловой поиск | [iMiW/Giga-Embeddings-instruct-4bit-nf4](https://huggingface.co/iMiW/Giga-Embeddings-instruct-4bit-nf4) | `models/Giga-Embeddings-instruct-4bit-nf4/` |
| Поиск по картинке | [mistralai/Mistral-Multimodal-Embed-1B](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) | `models/Mistral-Multimodal-Embed-1B/` |
| Уточнение выдачи на GPU | [wiiiktor/chopper-0.31B](https://huggingface.co/wiiiktor/chopper-0.31B) | `models/chopper-0.31B/` и библиотека в `.chopper-libs/` |
| Резервный второй этап, режим `rerank` и прежние эксперименты | [sshalimov04/ru-reranker-edge-150m](https://huggingface.co/sshalimov04/ru-reranker-edge-150m) | `models/ru-reranker-edge-150m/onnx/model_quantized.onnx` и токенизатор |
| Модерация | [Sunxyw/nsfwjs-onnx](https://huggingface.co/Sunxyw/nsfwjs-onnx/tree/38708a81164d44faab3e6fd4c9f2543db5ddf473/onnx) | `results/validation5000/nsfwjs/model_quantized.onnx` |

Команды загружают перечисленные файлы в нужные каталоги. BGE-M3 уже установлен на шаге 1.

```bash
uv pip install --python .venv/bin/python --target .venv/mistral-libs --no-deps opencv-python-headless==5.1.0.95
bash experiments/ocr/fresh/setup.sh
uv venv .vlm-env --python 3.12
uv pip install --python .vlm-env/bin/python -r experiments/vlm-requirements.txt
ollama pull qwen3-vl:4b-instruct-q4_K_M
.venv/bin/python experiments/evidence/weights.py 5
bash experiments/nf4.sh
bash experiments/nf4_headers.sh
.venv/bin/python experiments/evidence/qv_weights.py 2 --mistral
.venv/bin/python -m experiments.download_facets moderation
```

Убедитесь, что пользователь, запускающий сборку, может читать файлы Ollama. [Скрипт VLM](experiments/vlm_server.sh) по умолчанию ищет `manifests/` и `blobs/` в `~/.ollama/models`. Для другого пути задайте `export OLLAMA_MODELS=/путь/к/models`. Для нестандартной установки задайте также `LLAMA_DIR` с бинарником `llama-server` и `LLAMA_CUDA_DIR` с библиотекой `libggml-cuda.so`. [Подробности и параметры VLM](experiments/vlm.md).

### Выбор модели второго этапа

Для полного каталога на GPU установите Chopper 0.31B. Если сайт уже работал с Edge, достаточно этих двух команд и перезапуска сайта. Эмбеддинги документов и индексы сохраняются. Загружайте файлы до включения `HF_HUB_OFFLINE`.

```bash
.venv/bin/hf download wiiiktor/chopper-0.31B --revision d551e53419da0169ebfea7b1eb99177c788c4f2d --local-dir models/chopper-0.31B config.json LICENSE mmbert-base/chopper_config.json mmbert-base/heads.safetensors mmbert-base/encoder/{config.json,tokenizer.json,tokenizer_config.json,model.safetensors}
uv pip install --python .venv/bin/python --target .chopper-libs --no-deps chopper-rag==0.1.12
```

Для резервного режима Edge INT8, отдельного поиска `mode=rerank` и воспроизведения старых замеров дополнительно выполните `bash experiments/rerank_download.sh`. Основной поиск с Chopper работает и без весов Edge. Если обе модели установлены и для гибрида выбран Chopper, сервер загружает Edge при первом обращении к `mode=rerank`.

Переменная `MEMDEX_FUSION_RERANKER` выбирает второй этап гибридного поиска при запуске через `experiments/serve.sh` или `experiments/local.sh`.

| Значение | Как выбирается модель |
|---|---|
| `auto` (по умолчанию) | На GPU в `full` загружается Chopper. При отсутствии файлов или библиотеки либо при нехватке видеопамяти на старте сервер может использовать установленный Edge. Для гибрида в `validation` и `cpu-all` выбран Edge. |
| `chopper` | Требует Chopper при загрузке гибрида. На Ampere и более новых GPU используется BF16, на Turing — FP16, при явном выборе в `cpu-all` — FP32. |
| `edge` | Использует Edge INT8 на CPU. Этот вариант нужен для воспроизведения исходного профиля с Edge. |

Например, для обязательной загрузки Chopper запускайте готовый индекс командой `MEMDEX_FUSION_RERANKER=chopper bash experiments/serve.sh full`. Вариант с BGE-M3 при `CUDA_VISIBLE_DEVICES=""` без `MEMDEX_CPU_ALL=1` работает без гибрида. [Параметры сортировки](README.md#выбор-модели-поиска) и [сравнение времени и качества](README.md#бенчмарк-на-5-000-изображениях) приведены в README.

### Индексы и теги

```bash
.ocr-fresh/bin/python experiments/ocr/full.py --model cyr_small --output results/full/cyr_small
bash experiments/production.sh
.venv/bin/python -m src.audience_mood
.venv/bin/python -m src.moderation
```

Первая команда должна создать `results/full/cyr_small/ocr.parquet`. Затем `production.sh` читает [метрики dev](results/dev/all_procedures.csv) и [выбранный профиль](experiments/frozen.json), создаёт описания, текстовый индекс, векторы BGE, проверяет их и строит индекс Mistral. Заново проводить все эксперименты не требуется.

Для распознавания шаблонов загрузите [67 эталонов Imgflip](experiments/template_catalog.json). Загрузчик сверяет SHA-256. После построения признаков выполните сканирование и объедините совпадения с ручными метками.

```bash
.venv/bin/python -m experiments.download_facets templates
PYTHONPATH=.venv/mistral-libs .venv/bin/python -m src.templates --build-features data/raw/templates
PYTHONPATH=.venv/mistral-libs .venv/bin/python -m src.templates --scan
.venv/bin/python -m src.templates --include-geometry
```

Если эталоны недоступны или изменились, вместо этих четырёх команд выполните `.venv/bin/python -m src.templates`. Останутся только проверенные вручную метки шаблонов. Завершите сборку в обоих случаях.

```bash
.venv/bin/python -m src.facets
.venv/bin/python -m experiments.validation5000_verify
bash experiments/serve.sh full
```

В другом терминале проверьте сайт и API.

```bash
curl -fsS http://127.0.0.1:8731/api/info
curl -fsSG http://127.0.0.1:8731/api/search --data-urlencode 'q=кот выбрал диван' -d 'k=4'
```

Для основного профиля на RTX 5060 Laptop ожидаются `scope=full`, `model=nf4`, `fusion=true`, `mistral=true`, `fusion_reranker=chopper` и `fusion_precision=bf16`. Если загрузился Edge, последние два поля содержат `edge` и `int8`. При отключённом гибриде оба равны `null`. Поле `rerank` показывает доступность отдельного режима Edge и может быть `false` при работающем Chopper. Число видимых карточек меньше размера индекса из-за модерации. Следующий запуск требует только `bash experiments/serve.sh full`.

Для полного набора тестов нужен scikit-learn из зависимостей экспериментов. Установите их один раз в отдельный каталог и запустите тесты из корня проекта.

```bash
uv pip install --python .venv/bin/python --target .venv/quality-libs --no-deps -r experiments/quality/requirements.txt
bash experiments/quality/python.sh -m unittest discover -s tests
```

### Поиск по картинке

После подготовки проверенного каталога и перед запуском сайта выполните

```bash
.venv/bin/python -m src.image_search full
```

Команда проверяет исходники и записывает локальный индекс `artifacts/indexes/full/image_search.npz` с размерами и признаками разрешённых изображений. Для 34 136 карточек требуется около 35 МБ. После изменения состава или контрольных сумм каталога пересоберите индекс и перезапустите сайт. Для каталогов до 512 записей, включая тестовый стенд, индекс создаётся в памяти при запуске. Если большого индекса нет или он устарел, текстовый поиск продолжит работать, кнопка загрузки будет скрыта. Проверить готовность можно по полю `image_upload` в `/api/info`.

## 4. Перенос готовой установки

Чтобы обойтись без повторной генерации, получите у владельца установки согласованный снимок одного запуска. Воспроизведите окружение через `uv sync --frozen` и установите зависимости NF4. Для полного поиска с GPU перенесите в те же относительные пути следующие файлы.

- `data/full/images/`, `data/full/indexed.parquet`, `data/full/facets.parquet` и `data/full/memes.json`. Для анкет нужен ещё `data/full/memes.parquet`.
- `artifacts/indexes/full/`, `artifacts/embeddings/full/` и `artifacts/embeddings/mistral/full/`.
- Каталоги Giga NF4, Mistral и Chopper из таблицы. Для Chopper заново установите `chopper-rag==0.1.12` в `.chopper-libs` [командой из шага 3](#выбор-модели-второго-этапа). При необходимости перенесите и каталог Edge. Для запуска с `CUDA_VISIBLE_DEVICES=""` нужны модель BGE-M3 и её совместимые векторы.

Не переносите журналы и коды из `data/private/`, ответы из `data/humor50/` или виртуальные окружения. При изменении состава коллекции пересоберите индексы и теги вместе.

## 5. Дополнительные эксперименты и отчёты

- Для [разметки юмора, актуальности и проверки содержания](experiments/quality/README.md) дополнительно нужны три локальные выгрузки, Qwen3-VL-Embedding-2B и отдельные зависимости для обучения. Исходные ответы, приватные фотографии и персональные веса в Git не входят.

- Для профиля GPU на 100 изображениях после установки моделей выполните последовательно `.venv/bin/python -m src.index validation`, `.venv/bin/python -m src.canonical validation`, `.venv/bin/python -m src.audit validation` и `.venv/bin/python -m src.vision validation --mistral`. Это заменит индекс демонстрации. Для отдельного режима `vision` выполните ещё `.venv/bin/python experiments/evidence/qv_weights.py 3` и `.venv/bin/python -m src.vision validation` для [Qwen3-VL-Embedding-2B](experiments/qwen_embed.md).
- Для точного повторения [исследования на 100 изображениях](README.md#эксперименты) нужны дополнительные прогоны OCR, VLM и кодировщиков. [Загрузчик GGUF](experiments/download_vlm2b.sh) принимает аргументы `qwen35_2b`, `lfm3_2b` или `gemma4_e2b`. Режим `quality` требует описаний Qwen3.5 и соответствующих векторов dev. Для проверки исходной фиксации `sealed.json` нужны именно авторские промежуточные файлы и результаты замеров.
- [Разметка 5 000 пар](data/validation5000/final/README.md) включена в Git. Изображения берутся из полного каталога. Для анкет используется подмножество проверенных пар dev. Для пересчёта метрик на старых предсказаниях запросите у автора каталоги `results/validation5000/{run,bge,chopper,jina}/` с исходными Parquet. Для нового прогона сначала сформируйте кандидатов и предсказания по [инструкции бенчмарка](README.md#бенчмарк-на-5-000-изображениях). Дополнительные модели и их ревизии перечислены в [манифесте](results/validation5000/run/manifest.json).
- В Git есть [сравнение моделей](results/Memdex-models.pdf), [отчёт для команды](results/team/Memdex-team.pdf) и [бенчмарк на 5 000 запросов](results/validation5000/run/Memdex-5000.pdf). PDF с оригиналами мемов остаются локальными. Для маршрута `/report.pdf` восстановите у автора `results/Memdex.pdf` или [соберите отчёт по результатам экспериментов](README.md#контроль-качества-и-отчёт).

Для сравнения на 5 000 парах понадобятся обе модели из [шага 3](#выбор-модели-второго-этапа), включая Edge. До включения `HF_HUB_OFFLINE` загрузите также BGE и Jina.

```bash
.venv/bin/hf download BAAI/bge-reranker-v2-m3 --revision 953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e --local-dir models/bge-reranker-v2-m3 config.json model.safetensors sentencepiece.bpe.model special_tokens_map.json tokenizer.json tokenizer_config.json
.venv/bin/hf download jinaai/jina-reranker-v3 --revision 050e171c4f75dfec5b648ed8470a2475e5a30f30 --local-dir models/jina-reranker-v3 config.json tokenizer.json model.safetensors
```

После сборки полного индекса можно получить новые предсказания без открытия порта в локальной сети. Остановите поисковый сервер, чтобы освободить GPU. Для нового прогона используйте отдельный клон или перенесите прежние результаты в другой каталог. При изменении `src/api.py` меняется контрольная сумма входов в `results/validation5000/run/signature.txt`, поэтому продолжить старый прогон после обновления кода не получится. При сборе кандидатов выбираем исходный профиль Edge. Скрипт измерения задержек загружает собственный экземпляр Chopper.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
mkdir -p results/validation5000/run
MEMDEX_FUSION_RERANKER=edge .venv/bin/python -c 'from src.api import Search; from experiments.validation5000_live import generate; generate(Search("full"), print)'
.venv/bin/python -m experiments.validation5000_edge
.venv/bin/python -m experiments.validation5000_bge --all
.venv/bin/python -m experiments.validation5000_chopper --all
.venv/bin/python -m experiments.validation5000_jina --all
MEMDEX_FUSION_RERANKER=edge .venv/bin/python -m experiments.validation5000_timing
```

Затем выполните [пересчёт метрик из README](README.md#бенчмарк-на-5-000-изображениях), начиная с `experiments.validation5000_metrics`. Файлы в `results/validation5000/run/` обновятся локально.

<a id="vpysano"></a>
## Замена текста через «Вписано»

Сначала настройте один из каталогов Memdex. Для [Vpysano](https://github.com/Nayalaith/vpysano) нужно отдельное окружение Python 3.10, поскольку версии PyTorch и Transformers у проектов различаются. Интеграция рассчитана на CLI версии `8e0144d`. Если репозиторий уже лежит рядом с Memdex, пропустите клонирование.

```bash
git clone https://github.com/Nayalaith/vpysano.git ../vpysano
uv venv --seed --python 3.10 ../vpysano/.venv
../vpysano/.venv/bin/python -m pip install -r ../vpysano/requirements.txt
mkdir -p models/vpysano/russian
curl -fL https://huggingface.co/Shawerma/vpysano/resolve/main/russian/pytorch_lora_weights.safetensors \
  -o models/vpysano/russian/pytorch_lora_weights.safetensors
```

Получите доступ к [FLUX.2 Klein base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) и скачайте модель целиком. Укажите путь к директории с `model_index.json`. Скрипт запуска Memdex включает автономный режим Hugging Face. Проверьте, что хватает видеопамяти для поиска и генерации одновременно. Переменная `CUDA_VISIBLE_DEVICES` наследуется обоими процессами.

```bash
export VPYSANO_HOME="$(cd ../vpysano && pwd)"
export VPYSANO_PYTHON="$VPYSANO_HOME/.venv/bin/python"
export VPYSANO_LORA="$PWD/models/vpysano/russian/pytorch_lora_weights.safetensors"
export KLEIN_9B_BASE_MODEL_PATH="/absolute/path/to/FLUX.2-klein-base-9B"
(cd "$VPYSANO_HOME" && "$VPYSANO_PYTHON" -m scripts.infer --help)
experiments/serve.sh full  # или validation
```

Откройте [редактор](http://127.0.0.1:8731/editor). Он принимает одну строку до 64 символов и прямоугольник в долях ширины и высоты изображения. Для каждого задания сервер запускает отдельный процесс модели с тайм-аутом 15 минут. Загрузка весов входит в это время. Модель работает в разрешении 512 × 512. В итоговый PNG исходного размера переносится только выделенная область.

Запускайте один процесс Uvicorn. Очередь в памяти принимает до 32 заданий, включая одно выполняемое. При переполнении API отвечает HTTP 429. Обновление страницы с параметром `job` восстанавливает статус. Ссылка даёт доступ к результату любому, кто её получил. Сервер хранит итоги до часа с общим лимитом 256 МиБ, при нехватке места удаляет старые первыми. Перезапуск сбрасывает очередь и серверные результаты. Сохранённые в IndexedDB копии остаются в браузере для того же адреса и порта.

<a id="lama"></a>
## Замена текста через LaMa

LaMa восстанавливает фон в выделенном прямоугольнике. Pillow размещает на нём новую надпись. Нужен шрифт с кириллицей, например DejaVu Sans Bold, и модель ONNX для входов `image` и `mask` размером 512 × 512 с выходом RGB в диапазоне 0–255. Файл модели в Git не входит. На тестовом стенде SHA-256 файла `lama_fp32.onnx` равен `1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6`.

Для основного приложения задайте переменные перед запуском. По умолчанию выбран «Вписано». Отдельный стенд `lama_live` создаёт LaMa напрямую.

```bash
export MEMDEX_EDITOR=lama
export MEMDEX_LAMA="$PWD/models/lama/lama_fp32.onnx"
export MEMDEX_FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf
export MEMDEX_LAMA_DEVICE=cpu
export MEMDEX_LAMA_WORKERS=4
export MEMDEX_LAMA_THREADS=6
```

Это настройки для двухпроцессорного сервера с 72 логическими ядрами. По умолчанию используется одна сессия и до четырёх потоков CPU. Число обработчиков и потоков на сессию настраивается от 1 до 8. Каждая сессия хранит свою копию весов. Запускайте один процесс Uvicorn, чтобы все обработчики видели общую очередь из 32 заданий. Проверить устройство и число обработчиков можно через `GET /api/editor`.

Для CUDA на Linux установите GPU-сборку ONNX Runtime в отдельный каталог. Ниже приведён вариант для окружения Python 3.12 с установленными библиотеками NVIDIA CUDA 13 и cuDNN. Выберите доступную карту по UUID из `nvidia-smi -L`.

```bash
uv pip install --python .venv/bin/python --target .venv/lama-gpu --no-deps onnxruntime-gpu==1.32.0
export PYTHONPATH="$PWD/.venv/lama-gpu${PYTHONPATH:+:$PYTHONPATH}"
libs=$(find -L "$PWD/.venv/lib/python3.12/site-packages/nvidia" -type d -name lib | paste -sd:)
export LD_LIBRARY_PATH="$libs:$PWD/.venv/lama-gpu/onnxruntime/capi${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Для одной карты укажите её UUID в переменной `GPU_UUID`.

```bash
export CUDA_VISIBLE_DEVICES="${GPU_UUID:?Укажите UUID доступной карты в GPU_UUID}"
export MEMDEX_LAMA_DEVICE=cuda MEMDEX_LAMA_GPUS=1 MEMDEX_LAMA_WORKERS=2 MEMDEX_LAMA_THREADS=1
```

Для трёх карт задайте список UUID через запятую. На стенде выбраны карты 4, 5 и 6. Перед запуском проверьте их доступность и назначение командой `nvidia-smi`.

```bash
export CUDA_VISIBLE_DEVICES="$(nvidia-smi --id=4,5,6 --query-gpu=uuid --format=csv,noheader | paste -sd,)"
export MEMDEX_LAMA_DEVICE=cuda MEMDEX_LAMA_GPUS=3 MEMDEX_LAMA_WORKERS=6 MEMDEX_LAMA_THREADS=1
```

`MEMDEX_LAMA_WORKERS` задаёт общее число сессий на всех картах. Оно должно делиться на `MEMDEX_LAMA_GPUS` без остатка. По умолчанию LaMa использует первую видимую карту. Для трёх карт шесть сессий создаются в порядке 0, 1, 2, 0, 1, 2 внутри списка CUDA. Каждый вызов модели получает одну свободную сессию. Все шесть обработчиков используют общую очередь. В режиме CUDA ответ `GET /api/editor` дополнительно содержит `gpus` и `sessions_per_gpu`.

При запуске LaMa проверяет CUDAExecutionProvider и номер устройства, затем прогревает каждую сессию. Если CUDA недоступна или назначена другая карта, инициализация завершается ошибкой. ONNX Runtime может выполнять отдельные операции графа на CPU. Для возврата к CPU запустите приложение с настройками CPU в новой оболочке.

### Редактор LaMa в локальной сети

Для полностью локальной работы задайте `MEMDEX_EDITOR=lama`, укажите путь к весам и выполните `bash experiments/local.sh full gpu lan`. Переменная `MEMDEX_LAMA_DEVICE` управляет редактором, параметр `gpu` команды запуска управляет поиском. Ссылка на редактор заканчивается на `/editor`.

Для обработки на отдельном GPU-сервере подключите `src.lama_bridge.private_router` к приватному приложению с `app.state.edits.generate` типа `Lama` до маршрута-перехватчика. Слушайте только Unix-сокет в закрытом каталоге. В приложение локальной сети этот роутер не подключается. На ноутбуке запустите туннель к известному SSH-хосту с доступом по ключу, затем запустите сайт. `LAMA_HOST` содержит адрес SSH, `LAMA_UDS` — абсолютный путь к серверному сокету.

```bash
bash experiments/lama_tunnel.sh "$LAMA_HOST" "$LAMA_UDS"
export MEMDEX_LAMA_SOCKET="$XDG_RUNTIME_DIR/memdex-lama-tunnel/lama.sock"
export MEMDEX_EDITOR=lama MEMDEX_LAMA_DEVICE=cpu MEMDEX_LAMA_WORKERS=1 MEMDEX_LAMA_THREADS=4
bash experiments/local.sh full gpu lan
```

Число удалённых сессий сайт узнаёт через приватный `GET /api/editor`. Настройки CPU в примере относятся к локальному резерву. Если туннель оборвётся, при наличии локальных весов текущая правка повторится на CPU. Если при запуске сайта туннель недоступен, сайт останется на CPU до следующего запуска. Для отключения туннеля используйте `systemctl --user stop memdex-lama-tunnel`.

Ноутбук проверяет оригинал по актуальному каталогу. По SSH передаются фрагмент 512 × 512 и маска. Новую надпись ноутбук наносит сам. В повторной правке уже нанесённый текст может быть виден в отправляемом фрагменте. Готовые PNG и очередь хранятся на ноутбуке в памяти. HTTP в самой сети Wi-Fi не зашифрован.

### Проверка очереди LaMa

На стенде с тестовым каталогом из 256 мемов выполните из директории с каталогом и сокетом следующую команду при доступном модуле `experiments`.

```bash
python -m experiments.lama_bench --uds run/lama.sock --catalogue catalogue --jobs 8 --warmup 1
```

Скрипт одновременно отправляет задания, опрашивает статусы каждые 50 мс и измеряет время до готовности всей серии с учётом очереди. Затем скачивает каждый PNG, проверяет размер, наличие правки и сохранность пикселей вне выделения. Время скачивания и задержка браузера в замер не входят.

### Время правок LaMa на тестовом стенде

Замеры 21 декабря 2026 года на Xeon E5-2697 v4 и Quadro RTX 4000 для четырёх разных изображений с повторениями приведены в секундах. Для восьми заданий в новых конфигурациях приведена медиана трёх серий. В остальных ячейках приведён один замер.

| Конфигурация | 1 правка | 4 одновременно | 8 одновременно |
|---|---:|---:|---:|
| Прежний CPU, 1 × 4 потока | — | — | 26,72 |
| CPU, 4 × 6 потоков | 3,36 | 3,82 | 7,49 |
| CUDA, 2 сессии | 0,34 | 0,89 | 1,64 |
| CUDA, 3 карты по 2 сессии | 0,39 | 0,57 | 0,86 |

Две CUDA-сессии заняли около 1,14 ГиБ видеопамяти. В трёх сериях по 32 правки время составило 5,51–5,80 с. На CPU серия из 32 правок заняла 28,51 с. Нагрузка соседних процессов может влиять на время.

На трёх картах процесс занял по 1164 МиБ видеопамяти на каждой. Для этой конфигурации уровень сжатия PNG снижен с 6 до 3 без изменения пикселей. Измерения на 32 одновременных правках дали 2,03–2,70 с за серию, медиана пяти серий 2,37 с. Все 212 результатов финальной проверки прошли контроль PNG.

После развёртывания на трёх GPU отдельный тест отправил 120 правок, поддерживая до 12 запросов одновременно. Сервер завершил их за 6,90 с (17,39 правки/с). Медиана времени до статуса `done` составила 0,627 с, 95-й процентиль 0,822 с, максимум 1,129 с. Все 120 PNG прошли проверку. В Firefox через SSH две последовательные правки с загрузкой и отображением результата заняли 1,22 и 1,07 с.

## Помощник для режима «По паре слов»

Для идей используется [Gemma 4 12B IT QAT Q4_0](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf). Для разбора поз работает отдельная Qwen3.5-2B. Оба процесса работают на CPU и по умолчанию слушают только `127.0.0.1`. Нужна сборка llama.cpp с поддержкой этих моделей, структурированных ответов JSON и отключения режима рассуждения. Скрипт ищет `llama-server` рядом с библиотеками Ollama. Для другой установки задайте `LLAMA_DIR` с путём к папке с `llama-server`.

На сервере с несколькими пользователями лучше использовать закрытые Unix-сокеты. Для этого перед запуском моделей и сайта выполните команды ниже. Всем трём службам задайте один и тот же абсолютный путь в `MEMDEX_LLM_SOCKET_DIR`. При использовании systemd передайте его в окружение веб-службы и добавьте аргумент `--setenv=MEMDEX_LLM_SOCKET_DIR="$MEMDEX_LLM_SOCKET_DIR"` в обе команды `systemd-run`.

```bash
export MEMDEX_LLM_SOCKET_DIR="$HOME/.local/share/memdex-llm/run"
install -d -m 700 "$MEMDEX_LLM_SOCKET_DIR"
```

В этом режиме проверьте модели через `curl --unix-socket "$MEMDEX_LLM_SOCKET_DIR/qwen.sock" http://localhost/health` и аналогично через `gemma.sock`. Проверки TCP-портов ниже можно пропустить. Если сокет Gemma недоступен, идеи по-прежнему может подготовить Qwen через свой сокет. Сайт не переключается на TCP.

Сначала запустите Qwen на порту 11471. Для установок с небольшим объёмом памяти можно оставить только её. Если подключение к Gemma отклонено, Qwen получает тот же запрос на создание шутки. Качество и связность идей у небольшой модели ниже.

Перед рисованием обычных текстовых сцен Gemma переводит русский запрос на английский. Лимит ожидания ответа переводчика — 12 секунд. В случае ошибки или отсутствия Gemma в FLUX идёт исходный текст. Проверяем формат, цифры, стороны, слова на латинице и повторно фильтруем перевод. Эти проверки не гарантируют сохранения смысла. Чтобы отключить перевод, установите `MEMDEX_FLUX_TRANSLATE=0` перед запуском веб-сервиса. Текстовые позы Соколова остаются на отдельном маршруте Qwen.

Для проверенного черновика сервер может заранее начать один фоновый перевод, если нет конкурирующих запросов идей. В памяти хранятся до 16 последних черновиков, по одному на аккаунт. Результат можно использовать один раз в течение 120 секунд при точном совпадении сцены. Истёкшие записи удаляются при периодической очистке. При редактировании сцены, добавлении референса или выборе Соколова заготовка отбрасывается. Если перед заданием есть очередь, сервер может использовать время ожидания для перевода отправленного текста. Ожидание уже начатого перевода учитывает прошедшее время. Оригиналы и переводы не записываются в базу генераций.

```bash
bash experiments/download_vlm2b.sh qwen35_2b
systemd-run --user --collect --unit=memdex-ideas --working-directory="$PWD" \
  --property=Restart=on-failure --property=RestartSec=10 \
  --setenv=LLAMA_DIR="${LLAMA_DIR:-}" /bin/bash "$PWD/experiments/meme_ideas.sh"
curl -fsS --retry 20 --retry-connrefused --retry-delay 1 http://127.0.0.1:11471/health
```

Для запуска Gemma на порту 11472 нужен один текстовый файл весов объёмом 6,98 ГБ. Из корня проекта выполните команды ниже. Если проверенный файл уже есть, пропустите загрузку.

```bash
file=gemma-4-12b-it-qat-q4_0.gguf
target="models/gemma-4-12B-it-qat-q4_0-gguf/$file"
revision=29d097773436b69ff9feafd636ab4cf873786537
if ! test -f "$target"; then
  curl -fL --create-dirs -C - -o "$target.part" \
    "https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf/resolve/$revision/$file" &&
  echo "93567e57a8fe10b23569b9d9ec38cd005deedf71e29477c421a4b83f418a538b  $target.part" | sha256sum -c - &&
  mv "$target.part" "$target"
fi
systemd-run --user --collect --unit=memdex-writer --working-directory="$PWD" \
  --property=Restart=on-failure --property=RestartSec=10 \
  --setenv=LLAMA_DIR="${LLAMA_DIR:-}" /bin/bash "$PWD/experiments/meme_ideas.sh" gemma
curl -fsS --retry 30 --retry-connrefused --retry-delay 1 http://127.0.0.1:11472/health
```

Метод `POST /api/generation/idea` принимает тему `topic` длиной до 80 символов. Сессия, заголовки записи и право на генерацию проверяются до обращения к модели. Одновременно обрабатывается до двух запросов, по одному от аккаунта. Модель придумывает замысел, затем сцену и подпись. В браузер возвращаются только `prompt` и `caption`. «Ещё вариант» передаёт в `previous` эти два поля из последнего ответа по той же теме. Ручные правки и фотографии в запрос черновика не попадают. Если сцена или подпись почти дословно повторяется, приложение один раз запрашивает новую идею. Если помощник недоступен, сцену можно описать самостоятельно.

Для автономной работы заранее загрузите [портрет Евгения Соколова из репортажа ВШЭ](https://www.hse.ru/news/life/1211467864.html) командой `.venv/bin/python -m src.generation_references`. Иначе первая генерация с фамилией «Соколов» загрузит снимок 768 × 768 с сайта ВШЭ. После проверки SHA-256 файл сохраняется в `data/private/references/`. Имя файла включает первые 12 символов контрольной суммы, поэтому при смене фото старый кэш можно оставить. В памяти `face_portrait()` выравнивает голову и убирает фон и плечи. При замене снимка в `src/generation_references.py` обновите адрес, SHA-256 и геометрию выравнивания, обрезки и маски. Повторите команду и перезапустите веб-сервис.

Если в `prompt`, `caption` или `topic` встречается фамилия «Соколов», `POST /api/generation` принимает одно из двух необязательных указаний. Поле `pose` задаёт позу одной строкой до 160 символов. Локальная Qwen из [src/generation_poses.py](src/generation_poses.py) выделяет ракурс и положение тела из `pose` или, если поле пустое, из `prompt`. Фото и надпись этому помощнику не передаются. Модерация проверяет исходный текст и указания для FLUX. Если помощник недоступен или ответ не разобран, FLUX получает исходное описание. Для общего плана портрет уменьшается до 112 × 128, чтобы крупный план лица меньше влиял на кадрирование. Под надпись выделяется отдельное место. При заданной позе стили `photo` и `lowres` используют одинаковые указания для FLUX, сжатие применяется при сборке мема и фона.

Для позы по фото передайте `pose_from_reference: true` вместе с `reference` и оставьте `pose` пустым. В этом режиме FLUX получает сначала образец позы для кадрирования, затем лицо Соколова. На однотонном фоне `standing_guide()` ищет высокую фигуру с видимым промежутком между ногами. Если находит, то приглушает черты лица на образце позы и резервирует место для подписи при сборке мема. Оригинальный фон доступен без изменения масштаба. Без флага первым идёт лицо Соколова, а второе изображение задаёт детали сцены. Настройки позы остаются только в памяти задания.

При наличии Playwright и Chromium командой `python -m experiments.pose_check` можно проверить форму позы на узком и широком экране. Проверка открывает локальные файлы интерфейса и подменяет ответы API. Запускать веб-сервис и FLUX для неё не нужно.

<a id="flux"></a>
## Генерация через FLUX 3 Klein

Сервис генерации работает на отдельной RTX A4000 через приватный Unix-сокет. Для запуска используется подготовленная среда замеров FLUX. В каталоге `MEMDEX_FLUX_HOME` нужны `.venv` с PyTorch CUDA, Accelerate, Transformers, FastAPI, Uvicorn и Pillow, каталог `diffusers/src` с поддержкой `Flux3DistilledModularPipeline` и каталог `mirror` с `modular_model_index.json`, `text_encoder`, `transformer` и `vae`. Проверьте пути в индексе, контрольные суммы и условия FLUX Kommunity License из комплекта весов. На сервере должен быть доступен один свободный GPU. Для запуска в закрытом каталоге, содержащем файлы `experiments/flux_worker.py` и `experiments/flux_worker.sh`, выполните следующие команды.

```bash
nvidia-smi --query-gpu=index,name,uuid,memory.free --format=csv
export MEMDEX_FLUX_HOME=/absolute/path/to/flux-environment
export CUDA_VISIBLE_DEVICES=GPU-REPLACE_WITH_FREE_DEVICE_UUID
umask 077
mkdir -p "$HOME/.config/systemd/user"
cat > "$HOME/.config/systemd/user/memdex-flux.service" <<EOF
[Unit]
Description=Memdex FLUX 3 Klein on RTX A4000
StartLimitIntervalSec=0

[Service]
Type=exec
WorkingDirectory=$PWD
Environment=MEMDEX_FLUX_HOME=${MEMDEX_FLUX_HOME:?}
Environment=CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:?}
Environment=MEMDEX_FLUX_LOW_VRAM=0
Environment=MEMDEX_FLUX_SOCKET=$PWD/run/flux.sock
ExecStart=/bin/bash "$PWD/flux_worker.sh"
Restart=always
RestartSec=30s
TimeoutStopSec=160s
UMask=0077

[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
systemctl --user enable --now memdex-flux.service
loginctl enable-linger "$(id -un)"
loginctl show-user "$(id -un)" -p Linger
```

Команда `enable-linger` действует на пользовательский экземпляр systemd на GPU-сервере. При `Linger=yes` включённые пользовательские службы запускаются при загрузке сервера и продолжают работать после завершения последнего SSH-сеанса. При переходе с разовой службы дождитесь окончания текущей генерации и остановите разовую службу перед установкой постоянной с тем же именем.

Если процесс завершится, systemd через 30 секунд снова запустит его. Загрузка весов занимает дополнительное время. Явная команда `systemctl --user stop memdex-flux` оставит службу остановленной до следующего запуска. Для постоянного отключения выполните `systemctl --user disable --now memdex-flux`.

```bash
systemctl --user show memdex-flux -p ActiveState -p UnitFileState -p NRestarts
curl --unix-socket "$PWD/run/flux.sock" http://localhost/health
```

Проверяйте поле `available` в ответе. Если на основной карте доступно меньше 14 ГиБ с учётом собственного резерва PyTorch, свободный обработчик временно возвращает `available=false`. После освобождения памяти он снова принимает задания. При наличии доступного резерва сайт переключается на него.

Держите окружение и веса сервиса в постоянной папке вне рабочих каталогов экспериментов. Если путь отличается от `$MEMDEX_FLUX_HOME/mirror`, укажите `Environment=MEMDEX_FLUX_MODEL=/absolute/path/to/klein` в конфигурациях обоих обработчиков. Для [FLUX 3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein) проверена ревизия `3b767ff9b5261d71645e2ec49d87d298d955238d` и Diffusers 0.43.0. Модельный индекс, файлы конфигурации и веса должны оставаться доступными после каждого перезапуска. Успешный ответ работающего процесса на `/health` этого не гарантирует.

Для задач других пользователей процесс освобождает память весов после минуты простоя. На GPU остаётся контекст CUDA. Сервис удерживает блокировку `device.lock` в родительской папке модели до остановки через `systemctl --user stop memdex-flux`. Если нужны отдельные замеры в той же среде, сначала остановите службу.

Для резерва можно запустить второй процесс на другой карте. На Quadro RTX 4000 с 8 ГиБ используйте `MEMDEX_FLUX_LOW_VRAM=1`. Этот режим хранит веса в оперативной памяти и подгружает слои по мере выполнения. Для вычислений с широким диапазоном значений нужен PyTorch с поддержкой `torch.mm(..., out_dtype=torch.float32)` на CUDA. Проверено на PyTorch 2.15 и Accelerate 1.16. Лимит аллокатора PyTorch составляет 4352 МиБ, дополнительно нужна память для контекста CUDA. В отличие от режима A4000, резервный процесс оставляет декодер и кэш в памяти после запроса. Для него используется отдельная блокировка `device-low-vram.lock`.

Скопируйте `flux_worker.sh` и `flux_worker.py` в отдельную закрытую папку на сервере. Из этой папки можно создать пользовательскую службу, которая будет запускаться вместе с пользовательским экземпляром systemd. Укажите UUID второй карты в `FALLBACK_GPU`, сохраните переменную `MEMDEX_FLUX_HOME` из предыдущего шага.

```bash
mkdir -p "$HOME/.config/systemd/user"
cat > "$HOME/.config/systemd/user/memdex-flux-fallback.service" <<EOF
[Unit]
Description=Memdex FLUX fallback
[Service]
WorkingDirectory=$PWD
Environment=MEMDEX_FLUX_HOME=${MEMDEX_FLUX_HOME:?}
Environment=CUDA_VISIBLE_DEVICES=${FALLBACK_GPU:?}
Environment=MEMDEX_FLUX_LOW_VRAM=1
Environment=MEMDEX_FLUX_SOCKET=$PWD/run/flux.sock
ExecStart=/bin/bash "$PWD/flux_worker.sh"
Restart=on-failure
RestartSec=60
TimeoutStopSec=160
UMask=0077
[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
systemctl --user enable --now memdex-flux-fallback
curl --unix-socket "$PWD/run/flux.sock" http://localhost/health
```

На ноутбуке укажите SSH-хост и абсолютный путь к удалённому сокету. Предварительно установите модель проверки изображений командой `.venv/bin/python -m experiments.download_facets moderation`. Для совместной работы с LaMa сохраните переменные из раздела про редактор.

```bash
bash experiments/flux_tunnel.sh --autostart "$FLUX_HOST" "$FLUX_UDS"
export MEMDEX_FLUX_SOCKET="$XDG_RUNTIME_DIR/memdex-flux-tunnel/flux.sock"
if [[ -n "${FLUX_FALLBACK_UDS:-}" ]]; then
    bash experiments/flux_tunnel.sh --autostart --fallback "$FLUX_HOST" "$FLUX_FALLBACK_UDS"
    export MEMDEX_FLUX_FALLBACK_SOCKET="$XDG_RUNTIME_DIR/memdex-flux-fallback-tunnel/flux.sock"
fi
bash experiments/local.sh full gpu lan
curl -fsS http://127.0.0.1:8731/api/generation
```

Флаг `--autostart` устанавливает на ноутбуке пользовательскую службу для каждого туннеля. Соединения открываются при входе в систему. После обрыва SSH systemd повторяет запуск через 5 секунд. Параметры подключения хранятся в закрытых файлах служб вне репозитория. При следующем запуске `experiments/serve.sh full` или `experiments/local.sh full` сайт подхватит включённые туннели этой рабочей папки. Явно заданный `MEMDEX_FLUX_SOCKET` имеет приоритет. Автозапуск самого сайта остаётся отдельной настройкой.

Для проверки на ноутбуке выполните `systemctl --user status memdex-flux-tunnel memdex-flux-fallback-tunnel`. Чтобы отключить автоподключение, выполните `systemctl --user disable --now memdex-flux-tunnel memdex-flux-fallback-tunnel`.

Укажите в `FLUX_FALLBACK_UDS` полный путь к сокету резервной службы перед запуском туннелей. Без этой переменной используется только основная карта. Проверка доступности кешируется на 4 секунды. При возвращении основной карты новые задания снова идут на неё. Обе карты обслуживают одну очередь. В случае тайм-аута после отправки запроса повторная генерация автоматически не запускается.

Проверьте `available` в ответе. В запросе по SSH передаются описание сцены, стиль и до двух образцов изображения. Подпись добавляется на ноутбуке после проверки ответа моделью NSFWJS. Поле `max_images` в ответе `/health` должно быть равно 2 для работы с двумя образцами. Обновите файл `flux_worker.py` на обеих картах и перезапустите службы, когда очередь пуста. Загруженные файлы очищаются от метаданных, проверяются и передаются в памяти. На входе веб-сервера поле `reference` содержит base64 изображения до 1 МиБ с длинной стороной до 1024 пикселей. Перед вычислениями один образец уменьшается до 512 пикселей, два до 384 каждый. Фильтры текста и изображения могут ошибаться. Не вводите личные данные. Для остановки туннелей используйте `systemctl --user stop memdex-flux-tunnel memdex-flux-fallback-tunnel`. Чтобы отключить автозапуск резервного процесса и освободить память на сервере, выполните там `systemctl --user disable --now memdex-flux-fallback`.

Очередь на 32 задания обслуживает один процесс сайта. На один аккаунт допускается одно незавершённое задание. При повторе после потери ответа используйте тот же `Idempotency-Key`. Сервер вернёт текущее состояние без повторного запуска. Если задание завершилось ошибкой и вы хотите создать мем заново, отправьте новый ключ. Для защиты от запоздалых повторов ключ неудачного запроса сохраняется и после следующего задания. После перезапуска незавершённые задания возвращают попытку. Для истории сохраняется идентификатор выбранного стиля. Тема, описание, произвольный стиль, входные фотографии и исходный текст надписи в таблицу заданий не записываются. Готовые PNG с подписью и без неё хранятся в базе аккаунтов, доступны владельцу 24 часа и затем очищаются. Остаётся запись о списании. Резервные копии базы также могут содержать результаты.

## Модерация публичного каталога

Выдайте роль существующему аккаунту в локальной базе. Для другой базы передайте
`--db /путь/к/accounts.sqlite3`. Имя разрешается в ID при выдаче роли.

```bash
.venv/bin/python -m src.catalogue_admin grant --username ИМЯ
.venv/bin/python -m src.catalogue_admin revoke --username ИМЯ
```

После обновления вкладки модератор может открыть мем, нажать «Удалить из каталога»
и подтвердить действие. Кнопка «Вернуть» доступна в течение 20 секунд.
Исключение всей группы дубликатов хранится в SQLite для текущего каталога.
Оно переживает перезапуск, закрывает поиск, рекомендации, списки избранного,
миниатюры и прямые ссылки для всех. Исходные файлы и связи избранного сохраняются.
При необходимости модератор может восстановить группу позднее запросом
`PUT /api/catalogue/{id}` в своей сессии с заголовками `X-Memdex: 1` и
`X-Memdex-User` с собственным ID. Право проверяется сервером при каждом изменении.
Обновление в памяти рассчитано на штатный запуск сайта с одним процессом API.

Подробности об [автозапуске и проверках готовности генератора](experiments/autostart.md) и [проверке персонализации](experiments/personalization.md).
