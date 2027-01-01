# XTTS Fine-tune WebUI v2.0

[![Python 3.10-3.12](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/backend-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![xtts-core](https://img.shields.io/badge/engine-xtts--core%5Btrain%5D-6366f1.svg)](https://github.com/daswer123/xtts-core)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> [Русская версия (README.ru.md)](README.ru.md)

**XTTS Fine-tune WebUI v2.0** is a fast, modern fine-tuning workstation for **Coqui XTTS v2** voices.
Gradio has been replaced by a **FastAPI** backend + pre-built **XTTS Studio SPA** (embedded in `web/dist/` — **zero Node.js required**), powered by **[`xtts-core[train]`](https://github.com/daswer123/xtts-core)**.

![XTTS Fine-tune WebUI v2.0](docs/assets/finetune.png)

---

## What's New in v2.0.0

- **Gradio → FastAPI + Embedded SPA**: Instant dark studio UI served directly from `web/dist/` on `http://127.0.0.1:5003` with real-time Server-Sent Events (SSE) progress, live `train_loss` / `eval_loss` SVG chart, and terminal log stream.
- **Powered by `xtts-core[train]>=0.1.0`**: Shared `DatasetBuilder` (Whisper with automatic `compute_type` fallback + idempotent skip), `GPTFineTuner` (automatic checkpoint `resume` + PyTorch 2.6+ safe loading), and `export_model` (atomic optimizer/DVAE stripping + optional FP16 + `manifest.json`).
- **One-click VRAM Profiles**: Presets for **8 GB**, **12 GB**, and **24 GB+** GPUs automatically tune `batch_size`, `grad_accum`, and `max_audio_sec`.
- **3-Step Guided Wizard**:
  1. **Dataset Prep** — Drop `.wav` / `.mp3` / `.flac`, run Whisper VAD + slicing with live SSE progress, audition every segment, download `dataset.zip`.
  2. **Train & Optimize** — Pick a VRAM profile, watch live loss curves & logs, stop safely at any time, and strip optimizer/DVAE weights (`~5.1 GB → ~1.7 GB`).
  3. **Test & Export** — Audition the fine-tuned checkpoint directly in the player, then export as `.zip` or install straight into `models/` for XTTS Studio / API Server.
- **Upgraded Headless CLI**: `headlessXttsTrain.py` now runs on `xtts-core[train]` while keeping full backward compatibility with all legacy flags (`--input`, `--input_audio`, `--lang`, `--num_epochs`, `--batch_size`, `--grad_acumm`, `--max_audio_length`, `--no_optimize`, `-y/--yes`) plus `--vram_profile` and `--fp16`.

---

## Requirements

- **Python 3.10 – 3.12** (64-bit)
- **NVIDIA GPU with 8 GB+ VRAM** recommended (CPU mode supported for dataset prep & testing)
- **FFmpeg** in `PATH` (required for MP3/FLAC/YouTube conversion)
- **No Node.js required** — the SPA is pre-bundled in `web/dist/`

---

## Quick Start

### Windows

```bat
git clone https://github.com/daswer123/xtts-finetune-webui.git
cd xtts-finetune-webui
install.bat
```

- `install.bat` — installs CUDA 12.4 PyTorch + dependencies and launches `http://127.0.0.1:5003`
- `install.bat cu121` / `install.bat cu118` — specific CUDA version
- `install.bat cpu` — CPU-only installation
- Subsequent runs: `start.bat`

### Linux / macOS

```bash
git clone https://github.com/daswer123/xtts-finetune-webui.git
cd xtts-finetune-webui
bash install.sh
```

- `bash install.sh --cuda cu121` — specific CUDA wheel
- `bash install.sh --cpu` — CPU-only installation
- Subsequent runs: `bash start.sh`

### Manual Launch Options

```bash
python xtts_demo.py --host 127.0.0.1 --port 5003 --out_path ./finetune_models --models_dir ./models --open
```

Interactive OpenAPI docs are available at `http://127.0.0.1:5003/api/docs`.

---

## Headless CLI (`headlessXttsTrain.py`)

Run the entire dataset → fine-tune → optimize → audition WAV → `dataset.zip` pipeline without a browser:

```bash
# Single file or folder of audio files with a 12 GB VRAM profile
python headlessXttsTrain.py \
  --input ./my_voice_samples \
  --lang en \
  --vram_profile 12gb \
  --num_epochs 10 \
  --yes

# Fine-tune directly from YouTube URL(s) and export FP16 weights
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

Key CLI flags:

| Flag | Description |
| --- | --- |
| `--input`, `--input_audio` | Audio file, folder of audio files, or comma-separated YouTube URLs |
| `--lang` | ISO 639-1 language code (`en`, `ru`, `de`, `es`, `fr`, `ja`, ...) |
| `--whisper_model` | Whisper model (`large-v3`, `large-v3-turbo`, `medium`, `small`) |
| `--vram_profile` | Hardware preset: `8gb`, `12gb`, or `24gb` |
| `--epochs`, `--num_epochs` | Number of training epochs (default: `10`) |
| `--batch_size`, `--grad_acumm`, `--max_audio_length` | Override training hyperparameters |
| `--no_resume` | Disable automatic checkpoint resume |
| `--no_optimize` | Keep full unoptimized checkpoint |
| `--fp16` | Downcast exported model weights to FP16 |
| `-y`, `--yes` | Skip interactive prompts (>50 min dataset warning) |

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

## REST & SSE API Overview (`/api/v2/*`)

| Endpoint | Purpose |
| --- | --- |
| `GET /` | Embedded XTTS Finetune SPA |
| `GET /api/v2/health` | Status, `mode: "finetune"`, GPU/VRAM telemetry, `capabilities` |
| `POST /api/v2/finetune/upload` | Upload raw audio files |
| `POST /api/v2/finetune/dataset` | Start Whisper dataset slicing job (`job_id`) |
| `GET /api/v2/finetune/dataset/{job_id}/events` | SSE stream with progress, segments & `dataset.zip` URL |
| `POST /api/v2/finetune/train` | Start `GPTFineTuner` job with VRAM profile & resume |
| `GET /api/v2/finetune/train/{job_id}/events` | SSE stream with `train_loss`, `eval_loss`, ETA & live logs |
| `POST /api/v2/finetune/train/{job_id}/stop` | Stop training gracefully while preserving checkpoints |
| `POST /api/v2/finetune/optimize` | Strip optimizer/DVAE weights via `xtts_core.train.export_model` |
| `POST /api/v2/finetune/test` | Synthesize audition preview WAV |
| `POST /api/v2/finetune/export` | Export to `.zip` or install into `models/` |
| `GET /api/v2/models` | List base & exported fine-tuned models |

---

## Credits

Built on [Coqui XTTS v2](https://github.com/idiap/coqui-ai-TTS), [`xtts-core`](https://github.com/daswer123/xtts-core), and [`xtts-studio-ui`](https://github.com/daswer123/xtts-studio-ui).
