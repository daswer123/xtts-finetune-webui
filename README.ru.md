# XTTS Fine-tune WebUI v2.0

[![Python 3.10-3.12](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/backend-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![xtts-core](https://img.shields.io/badge/engine-xtts--core%5Btrain%5D-6366f1.svg)](https://github.com/daswer123/xtts-core)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> [English version (README.md)](README.md)

**XTTS Fine-tune WebUI v2.0** — современная студия для дообучения голосов **Coqui XTTS v2**.
Gradio полностью заменён на **FastAPI** + встроенный **XTTS Studio SPA** (`web/dist/` — **Node.js пользователю не нужен**), а вся логика нарезки, обучения и оптимизации перенесена на единое ядро **[`xtts-core[train]`](https://github.com/daswer123/xtts-core)**.

![XTTS Fine-tune WebUI v2.0](docs/assets/finetune.png)

---

## Что нового в v2.0.0

- **Gradio → FastAPI + встроенный SPA**: лёгкий тёмный интерфейс открывается мгновенно на `http://127.0.0.1:5003`, показывает живой прогресс через SSE, SVG-график `train_loss` / `eval_loss` и консоль обучения в реальном времени.
- **На базе `xtts-core[train]>=0.1.0`**: единый `DatasetBuilder` (Whisper с автоматическим fallback по `compute_type` и идемпотентным пропуском уже нарезанных файлов), `GPTFineTuner` (автопродолжение обучения `resume` + совместимость с PyTorch 2.6+) и `export_model` (атомарное удаление optimizer/DVAE + опциональный FP16 + `manifest.json`).
- **VRAM-профили в один клик**: готовые пресеты для **8 GB**, **12 GB** и **24 GB+** видеокарт сами выставляют `batch_size`, `grad_accum` и `max_audio_sec`.
- **Пошаговый 3-шаговый визард**:
  1. **Подготовка датасета** — загрузка `.wav` / `.mp3` / `.flac`, нарезка Whisper с SSE-прогрессом, прослушивание каждого сегмента, скачивание `dataset.zip`.
  2. **Обучение и оптимизация** — выбор VRAM-профиля, график loss и логи в реальном времени, безопасная остановка и сжатие чекпоинта (`~5.1 ГБ → ~1.7 ГБ`).
  3. **Тест и экспорт** — проверка голоса прямо в плеере, экспорт в `.zip` или прямая установка в `models/` для XTTS Studio / API Server.
- **Обновлённый Headless CLI**: `headlessXttsTrain.py` переведён на `xtts-core[train]` с сохранением всех старых флагов (`--input`, `--input_audio`, `--lang`, `--num_epochs`, `--batch_size`, `--grad_acumm`, `--max_audio_length`, `--no_optimize`, `-y/--yes`), а также добавлены `--vram_profile` и `--fp16`.

---

## Требования

- **Python 3.10 – 3.12** (64-bit)
- **Видеокарта NVIDIA с 8 ГБ+ VRAM** (CPU-режим поддерживается для подготовки датасета и тестов)
- **FFmpeg** в `PATH` (для конвертации MP3/FLAC/YouTube)
- **Node.js не требуется** — фронтенд уже собран в `web/dist/`

---

## Быстрый старт

### Windows

```bat
git clone https://github.com/daswer123/xtts-finetune-webui.git
cd xtts-finetune-webui
install.bat
```

- `install.bat` — ставит PyTorch CUDA 12.4 + зависимости и открывает `http://127.0.0.1:5003`
- `install.bat cu121` / `install.bat cu118` — другая версия CUDA
- `install.bat cpu` — установка без GPU
- Повторный запуск: `start.bat`

### Linux / macOS

```bash
git clone https://github.com/daswer123/xtts-finetune-webui.git
cd xtts-finetune-webui
bash install.sh
```

- `bash install.sh --cuda cu121` — нужная версия CUDA
- `bash install.sh --cpu` — установка без GPU
- Повторный запуск: `bash start.sh`

### Ручной запуск

```bash
python xtts_demo.py --host 127.0.0.1 --port 5003 --out_path ./finetune_models --models_dir ./models --open
```

Интерактивная документация OpenAPI доступна по адресу `http://127.0.0.1:5003/api/docs`.

---

## Headless CLI (`headlessXttsTrain.py`)

Полный конвейер без браузера: подготовка датасета → обучение → оптимизация → тестовый WAV → `dataset.zip`:

```bash
# Папка или файл с аудио + профиль 12 ГБ VRAM
python headlessXttsTrain.py \
  --input ./my_voice_samples \
  --lang ru \
  --vram_profile 12gb \
  --num_epochs 10 \
  --yes

# Дообучение напрямую из YouTube + экспорт в FP16
python headlessXttsTrain.py \
  --input "https://youtu.be/VIDEO_ID" \
  --model_name narrator_v1 \
  --lang ru \
  --batch_size 4 \
  --grad_acumm 64 \
  --max_audio_length 12 \
  --fp16 \
  -y
```

Основные флаги:

| Флаг | Описание |
| --- | --- |
| `--input`, `--input_audio` | Аудиофайл, папка с аудио или URL YouTube (через запятую) |
| `--lang` | Язык датасета ISO 639-1 (`ru`, `en`, `de`, `es`, `fr`, `ja`, ...) |
| `--whisper_model` | Модель Whisper (`large-v3`, `large-v3-turbo`, `medium`, `small`) |
| `--vram_profile` | Профиль видеопамяти: `8gb`, `12gb` или `24gb` |
| `--epochs`, `--num_epochs` | Количество эпох обучения (по умолчанию `10`) |
| `--batch_size`, `--grad_acumm`, `--max_audio_length` | Ручная настройка гиперпараметров |
| `--no_resume` | Начать с нуля, не продолжать с последнего чекпоинта |
| `--no_optimize` | Не удалять optimizer/DVAE из `model.pth` |
| `--fp16` | Сконвертировать веса модели в FP16 при экспорте |
| `-y`, `--yes` | Пропустить интерактивные подтверждения (предупреждение >50 мин) |

---

## Docker

```bash
docker build -t xtts-finetune-webui:2.0.0 .
docker run --gpus all -p 5003:5003 \
  -v $(pwd)/finetune_models:/app/server/finetune_models \
  -v $(pwd)/models:/app/server/models \
  xtts-finetune-webui:2.0.0
```

---

## Эндпоинты REST & SSE (`/api/v2/*`)

| Эндпоинт | Назначение |
| --- | --- |
| `GET /` | Встроенный XTTS Finetune SPA |
| `GET /api/v2/health` | Статус, `mode: "finetune"`, телеметрия GPU/VRAM, `capabilities` |
| `POST /api/v2/finetune/upload` | Загрузка исходных аудиофайлов |
| `POST /api/v2/finetune/dataset` | Запуск нарезки датасета через Whisper (`job_id`) |
| `GET /api/v2/finetune/dataset/{job_id}/events` | SSE-поток прогресса, сегментов и ссылки на `dataset.zip` |
| `POST /api/v2/finetune/train` | Запуск `GPTFineTuner` с VRAM-профилем и `resume` |
| `GET /api/v2/finetune/train/{job_id}/events` | SSE-поток `train_loss`, `eval_loss`, ETA и живых логов |
| `POST /api/v2/finetune/train/{job_id}/stop` | Безопасная остановка обучения с сохранением чекпоинта |
| `POST /api/v2/finetune/optimize` | Оптимизация чекпоинта через `xtts_core.train.export_model` |
| `POST /api/v2/finetune/test` | Тестовый синтез аудио на дообученной модели |
| `POST /api/v2/finetune/export` | Экспорт в `.zip` или установка в `models/` |
| `GET /api/v2/models` | Список базовых и дообученных моделей |

---

## Благодарности

Построено на [Coqui XTTS v2](https://github.com/idiap/coqui-ai-TTS), [`xtts-core`](https://github.com/daswer123/xtts-core) и [`xtts-studio-ui`](https://github.com/daswer123/xtts-studio-ui).
