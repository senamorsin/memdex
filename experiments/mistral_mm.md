# Mistral Multimodal Embed 1B в Memdex

[Адаптер MistralEncoder](../src/mistral_mm.py) использует [mistralai/Mistral-Multimodal-Embed-1B](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/tree/bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff), также известную как Clipstral. Ревизия `bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff`, лицензия Apache-2.0. Модель кодирует изображение и текст независимо в общее пространство из 1 024 измерений. Для поиска по надписям можно отдельно закодировать OCR и объединить оценки сходства. Совместного прохода по изображению и OCR у этой архитектуры нет.

## Основание для проверки

В [русскоязычном срезе MTEB](evidence/mteb_visual.csv) от 17 декабря 2026 года модель заняла первое место среди 44 полных результатов по среднему NDCG@10. Файлы двух результатов для этой ревизии обновлены 12 декабря 2026 года. В них указана версия MTEB 2.28.2. [История с контрольными суммами](evidence/mteb_history.csv) и [методика](evidence/README.md) позволяют перепроверить сравнение.

| Показатель | Значение |
|---|---:|
| [XM3600, ru, текст → изображение](https://github.com/embeddings-benchmark/results/blob/dc5568aed4d0351d48384b63f8ef3444069ffd98/results/mistralai__Mistral-Multimodal-Embed-1B/bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff/XM3600T2IRetrieval.json) | 0,87352 |
| [XFlickr30kCo, ru, текст → изображение](https://github.com/embeddings-benchmark/results/blob/dc5568aed4d0351d48384b63f8ef3444069ffd98/results/mistralai__Mistral-Multimodal-Embed-1B/bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff/XFlickr30kCoT2IRetrieval.json) | 0,90057 |
| Среднее двух задач | 0,887045 |

Это внешние оценки. [Карточка модели](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/blob/bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff/README.md#scope) указывает, что её целевая область — естественные изображения и видео. Содержимое с большим количеством текста выходит за рамки заявленной области применения. Поэтому перенос на русские мемы и вклад OCR требуют отдельного измерения в Memdex.

## Установка

Из корня проекта в дополнение к основной `.venv` установите OpenCV в отдельный каталог. Остальные пакеты используются из того же окружения, что у Qwen. Проверены Python 3.12.3, PyTorch 2.15.0, Transformers 5.27.1, tokenizers 0.23.3, safetensors 0.8.0, NumPy 2.4.1 и Pillow 13.0.0.

```bash
uv pip install --python .venv/bin/python --target .venv/mistral-libs --no-deps opencv-python-headless==5.1.0.95
mkdir -p models
.venv/bin/python experiments/evidence/qv_weights.py 2 --mistral
```

Загрузчик использует [сохранённую спецификацию Hugging Face](evidence/mistral_mm.json) и поддерживает продолжение загрузки. Веса находятся в `models/Mistral-Multimodal-Embed-1B/model.safetensors`. Размер 2 483 290 508 байт, SHA-256 `e1ce98fbbe92b6110f5ce54a6e3dcc80d045f0b85409c63fae2358eb36e00641`.

При создании кодировщика сначала проверяются веса. Файлы токенизатора, конфигурация и два просмотренных модуля Python из репозитория модели проверяются по SHA-256 и копируются в частный временный каталог. Из него загружаются классы [конфигурации](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/blob/bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff/configuration_mistral_contrastive.py) и [модели](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/blob/bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff/modeling_mistral_contrastive.py). Веса сопоставляются строго по ключам. Автозагрузка удалённого кода отключена. Адаптер не загружает вторую версию Transformers. Для его работы не требуется torchvision.

## Применение

Пример использует изображение y15 из dev. Верхний уровень Memdex подготавливает строку запроса и фильтрует пустой OCR. При работе с полным каталогом для каждого массива необходимо сохранять ID строк отдельно.

```python
import numpy as np
from src.mistral_mm import MistralEncoder
from src.normalize import normalize

enc = MistralEncoder()
query = enc.encode([normalize("утренний кофе")], query=True)
images = enc.encode_images(["data/images/y15.jpg"], batch=4)
assert query.shape == images.shape == (1, 1024)
assert query.dtype == images.dtype == np.float32
print((images @ query.T).item())
```

* Для запросов и OCR метод `encode(texts, query=False, batch=8)` использует токенизатор модели без дополнительных инструкций. BOS и EOS добавляются автоматически, заполнение справа. Лимит проекта в 256 токенов включает оба служебных токена. В текстовой части применяется причинное внимание. После последнего слоя выбирается состояние первого EOS, выполняется проекция и L2-нормировка в float32. Пустая строка исключается до передачи в адаптер.
* Метод `encode_images(paths, batch=4)` принимает локальные пути или объекты PIL. Режим `keep_ratio` повторяет [реализацию авторов](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/blob/bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff/image_transforms.py). RGB переводится в float32 и делится на 255 до масштабирования. Длинная сторона получает размер 448 пикселей. Обе стороны округляются до целого и затем вверх до кратного 28. Для изменения размера применяется OpenCV INTER_AREA, затем нормировка каналов по средним и стандартным отклонениям модели. После объединения патчей 2 × 2 берётся максимум по пространственным позициям, затем проекция и L2-нормировка в float32.
* На CUDA используется BF16, на CPU — FP32. Обработка выполняется в `eval()` и `torch.inference_mode()`. При исчерпании видеопамяти текущий пакет уменьшается вдвое. Перед измерением задержек прогревайте оба пути. Холодная загрузка включает чтение и хеширование весов.

## Проверка до получения полных весов

17 декабря 2026 года на CPU сверены имена и формы всех 418 тензоров в заголовке safetensors с официальной архитектурой на устройстве meta. Совпало 1 241 620 225 параметров. На девяти технических изображениях JPEG, PNG, BMP, WebP и TIFF, включая RGBA, оттенки серого и полосу 1 × 5 000, пиксельные тензоры совпали побитно с `build_keep_ratio_transform(448, use_cv2_resize=True)` авторов. Для получения эталонов использованы torch 2.10.0, torchvision 0.25.0 и тот же OpenCV в отдельном процессе.

Уменьшенная модель со случайными весами отработала на CPU в FP32 и BF16. Максимальная абсолютная разница между пакетными и одиночными эмбеддингами FP32 составила 2,24 × 10⁻⁸. В одном процессе проверена работа процессора Qwen до и после загрузки Mistral. Эти проверки охватывают интерфейсы и обработку данных. Для выводов о качестве и скорости нужны полные обученные веса.

Минимальная повторяемая проверка на CPU использует локальные файлы токенизатора и исходный код модели. Полные веса для неё не требуются.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 .venv/bin/python - <<'PY'
import json
import tempfile
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from src import mistral_mm as mm

torch.manual_seed(42)
_, folder, module = mm._reviewed()
cfg = json.loads((folder / "config.json").read_text())
cfg.update(text_dim=32, text_num_hidden_layers=1, text_num_attention_heads=2,
           text_head_dim=16, text_intermediate_size=64, vision_dim=32, vision_head_dim=16,
           vision_num_attention_heads=2, vision_num_hidden_layers=1, vision_intermediate_size=64,
           temporal_num_hidden_layers=1, temporal_num_attention_heads=2)
model = module.MistralContrastiveModel(module.MistralContrastiveConfig(**cfg))
enc = mm.MistralEncoder.__new__(mm.MistralEncoder)
enc.device, enc.dtype = "cpu", torch.float32
enc.tokenizer = mm._tokenizer(folder)
with tempfile.TemporaryDirectory() as tmp:
    weights = Path(tmp) / "mini.safetensors"
    save_file(model.state_dict(), weights, metadata={"format": "pt"})
    enc.model = mm._load(module, cfg, weights, enc.device, enc.dtype)
    texts = ["кот", "Coffee", "очень длинная строка " * 500]
    images = [Image.new("RGB", (240, 100), "red"), Image.new("L", (50, 180))]
    for fn, items in [(enc.encode, texts), (enc.encode_images, images)]:
        result = fn(items)
        assert result.shape == (len(items), 1024) and result.dtype == np.float32
        assert np.allclose(np.linalg.norm(result, axis=1), 1)
        assert np.allclose(result, fn(items, batch=1), atol=2e-6)
print("OK")
PY
```
