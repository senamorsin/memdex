# Memdex после клонирования

Для первого поиска достаточно **100 изображений и одной модели BGE-M3**. Для основного каталога на **26 795 изображений** нужны ещё четыре архива, модели обработки изображений и GPU. Обе сборки используют одну и ту же проверочную сотню. Все команды выполняйте из корня проекта в Bash.

В Git есть исходники, интерфейс, тесты, разметка, результаты OCR и описания проверочной сотни, а также сводные метрики. Изображения, веса, векторы, индексы, полные выдачи, журналы и ответы участников хранятся локально. Для архивов Drive не установлена единая лицензия. Проверьте права на материалы перед распространением.

Инструкции по [подключению редактора «Вписано»](#vpysano) приведены отдельно.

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

Этот шаг можно пропустить при сборке полного каталога. Скрипт берёт [надписи](results/ocr/v5_mobile_cyr_small_original_512_cpu.parquet) и [описания](results/vlm/qwen3vl4_q4_balanced_cyr_small.parquet) из репозитория и строит индекс BGE-M3. В этом режиме работают поиск по тексту и описаниям, BM25 и сравнение результатов. Для прямого поиска по изображениям и второго этапа Edge нужен полный профиль.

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
| Уточнение выдачи | [sshalimov04/ru-reranker-edge-150m](https://huggingface.co/sshalimov04/ru-reranker-edge-150m) | `models/ru-reranker-edge-150m/onnx/model_quantized.onnx` и токенизатор |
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
bash experiments/rerank_download.sh
.venv/bin/python -m experiments.download_facets moderation
```

Убедитесь, что пользователь, запускающий сборку, может читать файлы Ollama. [Скрипт VLM](experiments/vlm_server.sh) по умолчанию ищет `manifests/` и `blobs/` в `~/.ollama/models`. Для другого пути задайте `export OLLAMA_MODELS=/путь/к/models`. Для нестандартной установки задайте также `LLAMA_DIR` с бинарником `llama-server` и `LLAMA_CUDA_DIR` с библиотекой `libggml-cuda.so`. [Подробности и параметры VLM](experiments/vlm.md).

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

Для основного профиля ожидаются `scope=full`, `model=nf4`, `fusion=true`, `mistral=true`, `rerank=true`. Число видимых карточек меньше размера индекса из-за модерации. Следующий запуск требует только `bash experiments/serve.sh full`. Проверить код можно через `.venv/bin/python -m unittest discover -s tests`.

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
- Каталоги Giga NF4, Mistral и Edge из таблицы. Для запуска с `CUDA_VISIBLE_DEVICES=""` нужны модель BGE-M3 и её совместимые векторы.

Не переносите журналы и коды из `data/private/`, ответы из `data/humor50/` или виртуальные окружения. При изменении состава коллекции пересоберите индексы и теги вместе.

## 5. Дополнительные эксперименты и отчёты

- Для [разметки юмора, актуальности и проверки содержания](experiments/quality/README.md) дополнительно нужны три локальные выгрузки, Qwen3-VL-Embedding-2B и отдельные зависимости для обучения. Исходные ответы, приватные фотографии и персональные веса в Git не входят.

- Для профиля GPU на 100 изображениях после установки моделей выполните последовательно `.venv/bin/python -m src.index validation`, `.venv/bin/python -m src.canonical validation`, `.venv/bin/python -m src.audit validation` и `.venv/bin/python -m src.vision validation --mistral`. Это заменит индекс демонстрации. Для отдельного режима `vision` выполните ещё `.venv/bin/python experiments/evidence/qv_weights.py 3` и `.venv/bin/python -m src.vision validation` для [Qwen3-VL-Embedding-2B](experiments/qwen_embed.md).
- Для точного повторения [исследования на 100 изображениях](README.md#эксперименты) нужны дополнительные прогоны OCR, VLM и кодировщиков. [Загрузчик GGUF](experiments/download_vlm2b.sh) принимает аргументы `qwen35_2b`, `lfm3_2b` или `gemma4_e2b`. Режим `quality` требует описаний Qwen3.5 и соответствующих векторов dev. Для проверки исходной фиксации `sealed.json` нужны именно авторские промежуточные файлы и результаты замеров.
- [Разметка 5 000 пар](data/validation5000/final/README.md) включена в Git. Изображения берутся из полного каталога. Для анкет используется подмножество проверенных пар dev. Для пересчёта метрик на старых предсказаниях запросите у автора каталоги `results/validation5000/{run,bge,chopper,jina}/` с исходными Parquet. Для нового прогона сначала сформируйте кандидатов и предсказания по [инструкции бенчмарка](README.md#бенчмарк-на-5-000-изображениях). Дополнительные модели и их ревизии перечислены в [манифесте](results/validation5000/run/manifest.json).
- В Git есть [сравнение моделей](results/Memdex-models.pdf), [отчёт для команды](results/team/Memdex-team.pdf) и [бенчмарк на 5 000 запросов](results/validation5000/run/Memdex-5000.pdf). PDF с оригиналами мемов остаются локальными. Для маршрута `/report.pdf` восстановите у автора `results/Memdex.pdf` или [соберите отчёт по результатам экспериментов](README.md#контроль-качества-и-отчёт).

Для трёх дополнительных реранкеров на 5 000 парах используйте команды ниже до включения `HF_HUB_OFFLINE`.

```bash
.venv/bin/hf download BAAI/bge-reranker-v2-m3 --revision 953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e --local-dir models/bge-reranker-v2-m3 config.json model.safetensors sentencepiece.bpe.model special_tokens_map.json tokenizer.json tokenizer_config.json
.venv/bin/hf download wiiiktor/chopper-0.31B --revision d551e53419da0169ebfea7b1eb99177c788c4f2d --local-dir models/chopper-0.31B config.json LICENSE mmbert-base/chopper_config.json mmbert-base/heads.safetensors mmbert-base/encoder/{config.json,tokenizer.json,tokenizer_config.json,model.safetensors}
.venv/bin/hf download jinaai/jina-reranker-v3 --revision 050e171c4f75dfec5b648ed8470a2475e5a30f30 --local-dir models/jina-reranker-v3 config.json tokenizer.json model.safetensors
uv pip install --python .venv/bin/python --target .chopper-libs --no-deps chopper-rag==0.1.12
```

После сборки полного индекса можно получить новые предсказания без открытия порта в локальной сети. Остановите поисковый сервер, чтобы освободить GPU. Выполняйте в отдельном клоне или сохраните исходные результаты перед повторным прогоном.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
.venv/bin/python -c 'from src.api import Search; from experiments.validation5000_live import generate; generate(Search("full"), print)'
.venv/bin/python -m experiments.validation5000_edge
.venv/bin/python -m experiments.validation5000_bge --all
.venv/bin/python -m experiments.validation5000_chopper --all
.venv/bin/python -m experiments.validation5000_jina --all
.venv/bin/python -m experiments.validation5000_timing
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
