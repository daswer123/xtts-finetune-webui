# syntax=docker/dockerfile:1
FROM python:3.11-slim-bookworm AS base

ARG APP_NAME=xtts-finetune-webui
ARG CUDA_VER=cu124
ARG GID=966
ARG UID=966
ARG WHISPER_MODEL="large-v3"

ENV APP_NAME=$APP_NAME \
    CUDA_VER=$CUDA_VER \
    WHISPER_MODEL=$WHISPER_MODEL \
    HOME=/app/$APP_NAME

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 && rm -rf /var/lib/apt/lists/*

RUN groupadd -r app -g $GID && \
    useradd --no-log-init -m -r -g app app -u $UID

RUN mkdir -p /app/server && chown -R $UID:$GID /app
COPY --chown=$UID:$GID *.py *.sh *.txt *.toml *.md /app/server/
COPY --chown=$UID:$GID xtts_finetune /app/server/xtts_finetune
COPY --chown=$UID:$GID web /app/server/web

WORKDIR /app/server
USER $UID:$GID

ENV NVIDIA_VISIBLE_DEVICES=all \
    PATH=$PATH:$HOME/.local/bin

RUN pip3 install --user --no-cache-dir torch torchvision torchaudio \
        --index-url https://download.pytorch.org/whl/$CUDA_VER && \
    pip3 install --user --no-cache-dir -r requirements.txt && \
    python3 -c "import os; from faster_whisper import WhisperModel; WhisperModel(os.environ['WHISPER_MODEL'], device='cpu', compute_type='int8')"

EXPOSE 5003

CMD ["bash", "start-container.sh"]
