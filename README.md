<div align="center">

# XTTS Fine-tune WebUI

**Turn raw voice recordings into a custom XTTS-v2 voice model in three clicks — or one headless command.**

[![English](https://img.shields.io/badge/lang-English-blue?style=flat-square)](README.md)
[![Русский](https://img.shields.io/badge/lang-Русский-red?style=flat-square)](README.ru.md)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB?style=flat-square&logo=python&logoColor=white)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%20--%202.6%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](#compatibility-notes)
[![Status](https://img.shields.io/badge/Status-Maintenance%20%2F%20Community-informational?style=flat-square)](#project-status)
[![License](https://img.shields.io/badge/License-MPL--2.0-brightgreen?style=flat-square)](#license)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Spaces-yellow?style=flat&logo=huggingface)](https://huggingface.co/spaces/drewThomasson/xtts-finetune-webui-gpu)
[![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-035a7d?style=flat&logo=kaggle&logoColor=white)](notebook/kaggle-xtts-finetune-webui-gradio-gui.ipynb)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DrewThomasson/ebook2audiobook/blob/v25/Notebooks/finetune/xtts/colab_xtts_finetune_webui.ipynb)

</div>

> **Just want to run XTTS-v2 for everyday voice cloning without training?** Check out [`daswer123/xtts-webui`](https://github.com/daswer123/xtts-webui).

---

| | | |
|---|---|---|
| **[3-Step WebUI Pipeline](#3-step-pipeline)**<br>Slice audio with Faster-Whisper, fine-tune XTTS, test & export ZIP in one UI. | **[Headless CLI](#headless-cli)**<br>Feed a file, folder, or YouTube URLs — get a clean, optimized model folder. | **[1-Click Optimization](#3-step-pipeline)**<br>Strips optimizer states & DVAE weights so your ready model drops from ~5 GB to ~1.8 GB. |
| **[Incremental Datasets](#what-makes-it-better-than-the-stock-demo)**<br>Drop new recordings into the same folder — already processed clips are skipped. | **[16 Languages + Japanese](#what-makes-it-better-than-the-stock-demo)**<br>Full XTTS-v2 language set with VAD filtering and automatic `lang.txt` sync. | **[PyTorch 2.6+ & Python 3.12 Ready](#compatibility-notes)**<br>Uses maintained `coqui-tts`, safe `weights_only=False` loading, and CUDA/CPU installers. |

---

## Project Status

This repository is in **maintenance / community mode**. Core bugs, PyTorch 2.6+ compatibility, Python 3.10–3.12 dependency fixes, and community improvements (including headless CLI enhancements from `@DrewThomasson`) are kept up to date, while no major UI rewrites or new model architectures are planned.

---

## What Makes It Better Than the Stock Demo

Originally forked from the [official Coqui TTS fine-tune demo](https://github.com/coqui-ai/TTS/pull/3296), then sharpened for real-world training loops:

| Pain point in stock demo | What you get here |
|---|---|
| Re-running dataset prep re-transcribes everything | **Incremental processing** — skips already sliced audio files while still counting total duration |
| Re-downloading 2 GB base weights every run | **Cached base models** in `base_models/<version>` + custom `.pth` resume/re-finetuning |
| Raw checkpoint is ~5 GB with optimizer garbage | **Step 2.5 Optimize** strips optimizer + DVAE keys into a clean `ready/` folder + 1-click ZIP export |
| Restarting the UI wipes your paths & language | **Load Params** buttons restore dataset CSVs, `lang.txt`, and ready model paths in one click |
| Whisper crashes on older GPUs with `float16` | **Automatic compute fallback** (`float16` → `int8` → `float32`) + `large-v3-turbo` support |
| PyTorch 2.6+ crashes on `torch.load` | **Built-in `torch_compat` shim** handles `weights_only=False` transparently |

---

## 3-Step Pipeline

### Step 1 — Data Processing
Upload `.wav`, `.mp3`, `.flac`, `.ogg`, or `.m4a` files (or point to a local folder). Faster-Whisper + VAD slices clean speech segments, writes `metadata_train.csv` / `metadata_eval.csv`, and saves `lang.txt` so Step 2 never mismatches the language.

![Step 1 - Data processing](https://github.com/daswer123/xtts-finetune-webui/assets/22278673/8f09b829-098b-48f5-9668-832e7319403b)

### Step 2 — Fine-tuning & Optimization
Pick your XTTS base version (`v2.0.2` / `v2.0.3` / `main`) or pass an existing `.pth` checkpoint to continue fine-tuning. Once training finishes, click **Step 2.5 - Optimize the model** to strip training-only weights and optionally clean up `run/` or `dataset/`.

![Step 2 - Fine-tuning XTTS Encoder](https://github.com/daswer123/xtts-finetune-webui/assets/22278673/897540d9-3a6b-463c-abb8-261c289cc929)

### Step 3 — Inference & Export
Load the trained checkpoint right inside the UI, tweak temperature / repetition penalty / top-k / top-p, audition the voice against its reference clip, and download the ready model or dataset as a `.zip`.

![Step 3 - Inference](https://github.com/daswer123/xtts-finetune-webui/assets/22278673/aa05bcd4-8642-4de4-8f2f-bc0f5571af63)

---

## Headless CLI

Want to automate voice training on a server, Colab, or batch job without opening a browser? `headlessXttsTrain.py` runs the full pipeline end-to-end (dataset prep → training → optimization → reference WAVs → example generation → `dataset.zip`).

```bash
# Single audio file
python headlessXttsTrain.py --input speaker.wav --lang en --epochs 10

# Whole folder of audio files (non-interactive)
python headlessXttsTrain.py --input ./recordings --lang ru --epochs 12 --yes

# YouTube URL(s) (requires yt-dlp and ffmpeg in PATH)
python headlessXttsTrain.py --input "https://youtu.be/VIDEO_ID" --lang en --model_name my_voice

# Legacy --input_audio flag is still supported
python headlessXttsTrain.py --input_audio speaker.wav --lang en --epochs 10

# See all options
python headlessXttsTrain.py --help
```

The output folder (`./xtts_finetuned_models/<model_name>/`) stays clean: `model.pth`, `config.json`, `vocab.json`, `speakers_xtts.pth`, reference WAVs (original, 16 kHz, 24 kHz), `<model_name>_generated_example.wav`, and `dataset.zip`. Pass `--no_optimize` if you want to keep optimizer states.

---

## Installation

> **Prerequisites:** **64-bit Python 3.10–3.12**, **FFmpeg** in `PATH`, and an NVIDIA GPU with at least **8–12 GB VRAM** (CPU mode works for testing, though training is much slower).

### Windows
```bat
git clone https://github.com/daswer123/xtts-finetune-webui
cd xtts-finetune-webui

:: Default: NVIDIA GPU (CUDA 12.4)
install.bat

:: Or choose a specific backend:
install.bat cu121
install.bat cu118
install.bat cpu
```
Launch anytime afterwards with `start.bat` and open **`http://127.0.0.1:5003`**.

### Linux
```bash
git clone https://github.com/daswer123/xtts-finetune-webui
cd xtts-finetune-webui

# Default: NVIDIA GPU (CUDA 12.4)
bash install.sh

# Or choose CUDA version / CPU-only:
bash install.sh --cuda cu121
bash install.sh --cpu
```
Launch anytime afterwards with `bash start.sh` and open **`http://127.0.0.1:5003`**.

### Manual Install (Windows / Linux / macOS)
Always install **PyTorch for your hardware first**, then `requirements.txt` so GPU builds don't get overwritten by CPU wheels:

```bash
python -m venv venv
# Windows: venv\Scripts\activate  |  Linux/macOS: source venv/bin/activate

# 1. PyTorch (pick CUDA, CPU, or default Apple Silicon MPS build)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# 2. Project dependencies
pip install -r requirements.txt

# 3. Run
python xtts_demo.py
```

<details>
<summary><b>Alternative environments: Docker, Apple Silicon, Manjaro</b></summary>

**Docker (prebuilt image with GPU):**
```bash
docker run -it --gpus all --pull always -p 7860:7860 --platform=linux/amd64 athomasson2/fine_tune_xtts:huggingface python app.py
```

**Build Docker locally:**
```bash
docker build -t xtts-finetune-webui .
docker run --gpus all -p 5003:5003 xtts-finetune-webui
```

**Legacy pinned requirement files (still included):**
- Apple Silicon (Python 3.10): `pip install --no-deps -r apple_silicon_requirements.txt`
- Manjaro x86 (Python 3.11): `pip install --no-deps -r ManjaroX86Python3.11.11_requirements.txt`

</details>

---

## Compatibility Notes

- **Python 3.10–3.12 (64-bit):** Uses the maintained [`idiap/coqui-ai-TTS`](https://github.com/idiap/coqui-ai-TTS) (`coqui-tts`) fork instead of the archived `TTS` package. 32-bit Python is not supported by PyTorch.
- **PyTorch 2.6+ (`weights_only`):** PyTorch 2.6 switched `torch.load` default to `weights_only=True`, which breaks XTTS/DVAE checkpoints. `utils/torch_compat.py` patches this automatically on startup.
- **`transformers` version:** Pinned to `<4.50.0` because newer `transformers` releases break XTTS GPT beam search helpers.
- **Multi-GPU systems:** If training fails with multiple NVIDIA GPUs, launch with a single GPU: `CUDA_VISIBLE_DEVICES=0 python xtts_demo.py`.
- **OOM on 8–12 GB GPUs:** Start with `batch_size=2`, `grad_acumm=2` (or `4`), and `max_audio_length=11`.
- **Audio length:** Aim for **2–30 minutes** of clean single-speaker audio. Over ~50 minutes increases overfitting risk.

---

## License

Code in this repository follows the upstream [Coqui TTS](https://github.com/coqui-ai/TTS) **MPL-2.0** license. Pretrained XTTS-v2 model weights are subject to the [Coqui Public Model License (CPML)](https://coqui.ai/cpml).
