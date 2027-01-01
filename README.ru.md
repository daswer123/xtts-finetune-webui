<div align="center">

# XTTS Fine-tune WebUI

**Преврати сырые записи голоса в дообученную модель XTTS-v2 за три клика — или одной командой без браузера.**

[![English](https://img.shields.io/badge/lang-English-blue?style=flat-square)](README.md)
[![Русский](https://img.shields.io/badge/lang-Русский-red?style=flat-square)](README.ru.md)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB?style=flat-square&logo=python&logoColor=white)](#установка)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%20--%202.6%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](#совместимость-и-частые-вопросы)
[![Status](https://img.shields.io/badge/Status-Maintenance%20%2F%20Community-informational?style=flat-square)](#статус-проекта)
[![License](https://img.shields.io/badge/License-MPL--2.0-brightgreen?style=flat-square)](#лицензия)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Spaces-yellow?style=flat&logo=huggingface)](https://huggingface.co/spaces/drewThomasson/xtts-finetune-webui-gpu)
[![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-035a7d?style=flat&logo=kaggle&logoColor=white)](notebook/kaggle-xtts-finetune-webui-gradio-gui.ipynb)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DrewThomasson/ebook2audiobook/blob/v25/Notebooks/finetune/xtts/colab_xtts_finetune_webui.ipynb)

</div>

> **Нужен обычный XTTS-v2 для озвучки без обучения?** Смотри [`daswer123/xtts-webui`](https://github.com/daswer123/xtts-webui).

---

| | | |
|---|---|---|
| **[3 шага в WebUI](#пайплайн-из-3-шагов)**<br>Нарезка аудио через Faster-Whisper, обучение XTTS, проверка и выгрузка ZIP в одном окне. | **[Консольный режим (Headless)](#консольный-режим-headless-cli)**<br>Передай файл, папку или ссылку на YouTube — получишь чистую папку с готовой моделью. | **[Оптимизация в 1 клик](#пайплайн-из-3-шагов)**<br>Вырезает optimizer state и DVAE-веса: чекпоинт худеет с ~5 ГБ до ~1.8 ГБ. |
| **[Дозагрузка датасета](#чем-лучше-оригинального-демо)**<br>Докидывай новые записи в ту же папку — уже нарезанные файлы не пересчитываются заново. | **[16 языков + японский](#чем-лучше-оригинального-демо)**<br>Весь набор языков XTTS-v2, VAD-фильтр и автоматическая сверка языка через `lang.txt`. | **[PyTorch 2.6+ и Python 3.10–3.12](#совместимость-и-частые-вопросы)**<br>Актуальный форк `coqui-tts`, совместимость с `weights_only=False`, выбор CUDA/CPU при установке. |

---

## Статус проекта

Репозиторий находится в режиме **поддержки (maintenance / community)**: поддерживаются совместимость с актуальными Python 3.10–3.12 и PyTorch 2.6+, исправления критичных багов и улучшения сообщества (включая развитие headless CLI от `@DrewThomasson`). Крупная переделка интерфейса и добавление новых архитектур не планируются.

---

## Чем лучше оригинального демо

Проект вырос из [официального демо Coqui TTS](https://github.com/coqui-ai/TTS/pull/3296), но доведён до удобного рабочего цикла:

| Боль в оригинальном демо | Как сделано здесь |
|---|---|
| Повторный запуск нарезки перетранскрибирует всё с нуля | **Инкрементальная сборка** — пропускает уже обработанные файлы и корректно учитывает общую длительность |
| Базовые веса (2 ГБ) качаются каждый раз | **Кэш в `base_models/<version>`** + возможность дообучать свой `.pth` чекпоинт |
| Итоговый чекпоинт весит ~5 ГБ из-за мусора оптимизатора | **Шаг 2.5 «Optimize»** вырезает optimizer/DVAE и собирает готовую папку `ready/` + выгрузку ZIP |
| После перезапуска WebUI слетают пути и язык | **Кнопки Load Params** в один клик подхватывают CSV, `lang.txt` и готовую модель |
| Whisper падает на старых GPU с ошибкой `float16` | **Автоматический откат** (`float16` → `int8` → `float32`) + поддержка `large-v3-turbo` |
| PyTorch 2.6+ падает на `torch.load` | **Встроенный слой `torch_compat`** автоматически включает `weights_only=False` для XTTS-чекпоинтов |

---

## Пайплайн из 3 шагов

### Шаг 1 — Подготовка датасета
Загрузи `.wav`, `.mp3`, `.flac`, `.ogg` или `.m4a` (или укажи путь к папке). Faster-Whisper с VAD-фильтром нарежет чистые фразы, соберёт `metadata_train.csv` и `metadata_eval.csv` и запишет язык в `lang.txt`, чтобы на шаге обучения не случилось рассинхрона.

![Шаг 1 — Подготовка датасета](https://github.com/daswer123/xtts-finetune-webui/assets/22278673/8f09b829-098b-48f5-9668-832e7319403b)

### Шаг 2 — Обучение и оптимизация
Выбери базовую версию XTTS (`v2.0.2` / `v2.0.3` / `main`) или укажи свой `.pth` для дообучения. После обучения нажми **Step 2.5 - Optimize the model**, чтобы убрать лишние веса оптимизатора и при желании очистить временные папки `run/` или `dataset/`.

![Шаг 2 — Обучение XTTS](https://github.com/daswer123/xtts-finetune-webui/assets/22278673/897540d9-3a6b-463c-abb8-261c289cc929)

### Шаг 3 — Проверка голоса и экспорт
Загрузи обученную модель прямо в интерфейсе, подкрути `temperature`, `repetition_penalty`, `top_k` и `top_p`, сравни результат с референсом и забери готовую модель или датасет одним `.zip`-архивом.

![Шаг 3 — Проверка голоса](https://github.com/daswer123/xtts-finetune-webui/assets/22278673/aa05bcd4-8642-4de4-8f2f-bc0f5571af63)

---

## Консольный режим (Headless CLI)

Для обучения на сервере, в Colab или по скрипту без браузера используй `headlessXttsTrain.py` — он прогоняет весь цикл целиком: подготовка аудио → датасет → обучение → оптимизация → референсные WAV → пример озвучки → `dataset.zip`.

```bash
# Один аудиофайл
python headlessXttsTrain.py --input speaker.wav --lang ru --epochs 10

# Папка с записями (без интерактивных вопросов)
python headlessXttsTrain.py --input ./recordings --lang ru --epochs 12 --yes

# Ссылка на YouTube (нужны yt-dlp и ffmpeg в PATH)
python headlessXttsTrain.py --input "https://youtu.be/VIDEO_ID" --lang en --model_name my_voice

# Старый флаг --input_audio также работает
python headlessXttsTrain.py --input_audio speaker.wav --lang ru --epochs 10

# Все параметры
python headlessXttsTrain.py --help
```

В итоговой папке `./xtts_finetuned_models/<model_name>/` остаются только нужные файлы: `model.pth`, `config.json`, `vocab.json`, `speakers_xtts.pth`, референсы (оригинал, 16 кГц, 24 кГц), пример генерации и `dataset.zip`. Если нужен неоптимизированный чекпоинт для дообучения — добавь флаг `--no_optimize`.

---

## Установка

> **Требования:** **64-битный Python 3.10–3.12**, установленный **FFmpeg** в `PATH` и видеокарта NVIDIA от **8–12 ГБ VRAM** (CPU-режим поддерживается для тестов, но обучение на CPU идёт значительно медленнее).

### Windows
```bat
git clone https://github.com/daswer123/xtts-finetune-webui
cd xtts-finetune-webui

:: По умолчанию: NVIDIA GPU (CUDA 12.4)
install.bat

:: Или выбери нужный вариант:
install.bat cu121
install.bat cu118
install.bat cpu
```
Повторный запуск — через `start.bat`, интерфейс откроется по адресу **`http://127.0.0.1:5003`**.

### Linux
```bash
git clone https://github.com/daswer123/xtts-finetune-webui
cd xtts-finetune-webui

# По умолчанию: NVIDIA GPU (CUDA 12.4)
bash install.sh

# Или укажи версию CUDA / режим без GPU:
bash install.sh --cuda cu121
bash install.sh --cpu
```
Повторный запуск — `bash start.sh`, адрес интерфейса **`http://127.0.0.1:5003`**.

### Ручная установка (Windows / Linux / macOS)
Сначала всегда ставь **PyTorch под своё железо**, и только потом `requirements.txt`, чтобы GPU-сборка не перетёрлась CPU-версией:

```bash
python -m venv venv
# Windows: venv\Scripts\activate  |  Linux/macOS: source venv/bin/activate

# 1. PyTorch (подбери CUDA, CPU или стандартную сборку под Apple Silicon)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# 2. Зависимости проекта
pip install -r requirements.txt

# 3. Запуск
python xtts_demo.py
```

<details>
<summary><b>Docker, Apple Silicon и Manjaro</b></summary>

**Готовый Docker-образ с GPU:**
```bash
docker run -it --gpus all --pull always -p 7860:7860 --platform=linux/amd64 athomasson2/fine_tune_xtts:huggingface python app.py
```

**Локальная сборка Docker:**
```bash
docker build -t xtts-finetune-webui .
docker run --gpus all -p 5003:5003 xtts-finetune-webui
```

**Зафиксированные списки зависимостей для старых окружений:**
- Apple Silicon (Python 3.10): `pip install --no-deps -r apple_silicon_requirements.txt`
- Manjaro x86 (Python 3.11): `pip install --no-deps -r ManjaroX86Python3.11.11_requirements.txt`

</details>

---

## Совместимость и частые вопросы

- **Python 3.10–3.12 (строго 64-bit):** используется поддерживаемый форк [`idiap/coqui-ai-TTS`](https://github.com/idiap/coqui-ai-TTS) (`coqui-tts`) вместо заброшенного пакета `TTS`. На 32-битном Python PyTorch не ставится.
- **PyTorch 2.6+ (`weights_only`):** начиная с 2.6 `torch.load` по умолчанию использует `weights_only=True`, из-за чего падает загрузка XTTS/DVAE. Модуль `utils/torch_compat.py` автоматически исправляет это при старте.
- **Версия `transformers`:** ограничена `<4.50.0`, так как в более свежих релизах ломаются внутренние классы генерации XTTS.
- **Несколько GPU:** если обучение падает на системе с 2+ видеокартами NVIDIA, запускай на одной карте: `CUDA_VISIBLE_DEVICES=0 python xtts_demo.py`.
- **Нехватка VRAM (OOM на 8–12 ГБ):** начни с `batch_size=2`, `grad_acumm=2` (или `4`) и `max_audio_length=11`.
- **Сколько нужно аудио:** оптимум — **2–30 минут** чистой речи одного диктора. Больше ~50 минут повышает риск переобучения.

---

## Лицензия

Код репозитория распространяется под лицензией **MPL-2.0** (как и оригинальный [Coqui TTS](https://github.com/coqui-ai/TTS)). На предобученные веса XTTS-v2 действует [Coqui Public Model License (CPML)](https://coqui.ai/cpml).
