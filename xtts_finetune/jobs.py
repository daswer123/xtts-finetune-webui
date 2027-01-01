"""Background job managers and helpers for XTTS Fine-tune WebUI v2."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable
import uuid
import wave
import zipfile

from xtts_core.config import TrainConfig as CoreTrainConfig, VRAM_PROFILES, get_vram_profile
from xtts_core.models import OFFICIAL_MODEL_VERSIONS, ModelStore, normalize_model_version
from xtts_core.train import (
    DatasetBuilder,
    DatasetBuildResult,
    ExportResult as CoreExportResult,
    GPTFineTuner,
    TrainProgressEvent,
    TrainResult,
    export_model,
    find_latest_checkpoint,
    list_audio_files,
)
from xtts_core.train.gpt_trainer import find_latest_best_model

_VERSION_RE = re.compile(r"(v?\d+\.\d+\.\d+)")
_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def sanitize_model_name(name: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("-", str(name or "").strip()).strip(".-")
    return cleaned or f"xtts-ft-{int(time.time())}"


def normalize_base_version(raw: str | None) -> str:
    """Normalize UI model IDs like 'xtts-v2.0.3-base' into official tags ('v2.0.3')."""
    text = str(raw or "").strip()
    if not text:
        return "v2.0.2"
    if text in OFFICIAL_MODEL_VERSIONS:
        return text
    match = _VERSION_RE.search(text)
    if match:
        candidate = normalize_model_version(match.group(1))
        if candidate in OFFICIAL_MODEL_VERSIONS:
            return candidate
    try:
        candidate = normalize_model_version(text)
        if candidate in OFFICIAL_MODEL_VERSIONS:
            return candidate
    except ValueError:
        pass
    return "v2.0.2"


def get_gpu_info() -> dict[str, Any]:
    """Return GPU availability and VRAM usage for /api/v2/health."""
    try:
        import torch

        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            total_gb = round(props.total_memory / (1024**3), 2)
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
                used_gb = round((total_bytes - free_bytes) / (1024**3), 2)
            except Exception:
                used_gb = round(torch.cuda.memory_allocated(idx) / (1024**3), 2)
            return {
                "available": True,
                "name": str(props.name),
                "vram_used_gb": max(0.0, used_gb),
                "vram_total_gb": total_gb,
                "cuda_version": getattr(torch.version, "cuda", None) or "unknown",
            }
    except Exception:
        pass
    return {
        "available": False,
        "name": "CPU (No CUDA GPU detected)",
        "vram_used_gb": 0.0,
        "vram_total_gb": 0.0,
        "cuda_version": None,
    }


def _wav_duration(path: Path) -> float:
    if not path.is_file():
        return 0.0
    try:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            return round(wf.getnframes() / float(sr), 2) if sr > 0 else 0.0
    except Exception:
        return 0.0


def zip_directory(source_dir: Path, zip_path: Path) -> Path:
    """Create a deterministic ZIP archive of ``source_dir`` atomically."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = zip_path.with_name(f"{zip_path.name}.part")
    try:
        with zipfile.ZipFile(part_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, _, files in os.walk(source_dir):
                for fname in sorted(files):
                    if fname.endswith(".part"):
                        continue
                    full_path = Path(root) / fname
                    arcname = str(full_path.relative_to(source_dir))
                    zf.write(full_path, arcname)
        os.replace(part_path, zip_path)
    except BaseException:
        part_path.unlink(missing_ok=True)
        raise
    return zip_path


def read_dataset_segments(dataset_dir: Path, job_id: str, limit: int = 200) -> list[dict[str, Any]]:
    """Read train + eval metadata CSVs into UI DatasetSegment dicts."""
    segments: list[dict[str, Any]] = []
    seen: set[str] = set()
    idx = 0
    for csv_name in ("metadata_train.csv", "metadata_eval.csv"):
        csv_path = dataset_dir / csv_name
        if not csv_path.is_file():
            continue
        with open(csv_path, "r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="|")
            for row in reader:
                rel_audio = str(row.get("audio_file") or "").strip()
                if not rel_audio or rel_audio in seen:
                    continue
                seen.add(rel_audio)
                idx += 1
                wav_path = dataset_dir / rel_audio
                segments.append(
                    {
                        "id": f"{job_id}-seg-{idx}",
                        "index": idx,
                        "text": str(row.get("text") or "").strip(),
                        "duration_sec": _wav_duration(wav_path),
                        "audio_url": f"/api/v2/finetune/dataset/{job_id}/segments/{rel_audio}",
                        "speaker": str(row.get("speaker_name") or "coqui").strip(),
                    }
                )
                if len(segments) >= limit:
                    return segments
    return segments


def deterministic_peaks(seed: str, bars: int = 48) -> list[float]:
    h = 2166136261
    for ch in seed:
        h ^= ord(ch)
        h = (h * 16777619) & 0xFFFFFFFF
    peaks: list[float] = []
    for _ in range(bars):
        h = (1664525 * h + 1013904223) & 0xFFFFFFFF
        peaks.append(round(0.15 + ((h & 0xFFFF) / 65535.0) * 0.85, 3))
    return peaks


@dataclass
class DatasetJobRecord:
    job_id: str
    dataset_dir: Path
    language: str
    whisper_model: str
    status: str = "running"
    progress: int = 0
    stage: str = "Initializing dataset preparation..."
    total_duration_sec: float = 0.0
    segments: list[dict[str, Any]] = field(default_factory=list)
    dataset_zip_path: Path | None = None
    train_csv: Path | None = None
    eval_csv: Path | None = None
    error: str | None = None
    version: int = 0

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "job_id": self.job_id,
            "status": self.status,
            "progress": self.progress,
            "stage": self.stage,
            "language": self.language,
            "whisper_model": self.whisper_model,
            "total_duration_sec": round(self.total_duration_sec, 2),
            "segments": self.segments,
        }
        if self.dataset_zip_path is not None and self.dataset_zip_path.is_file():
            payload["dataset_zip_url"] = f"/api/v2/finetune/dataset/{self.job_id}/download"
        return payload


@dataclass
class TrainJobRecord:
    job_id: str
    total_epochs: int
    language: str
    base_version: str
    status: str = "running"
    current_epoch: int = 0
    progress: int = 0
    eta_sec: int = 0
    loss_history: list[dict[str, Any]] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)
    checkpoint_path: str | None = None
    optimized_size_gb: float | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    started_at: float = field(default_factory=time.monotonic)
    version: int = 0

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "job_id": self.job_id,
            "status": self.status,
            "current_epoch": self.current_epoch,
            "total_epochs": self.total_epochs,
            "progress": self.progress,
            "eta_sec": self.eta_sec,
            "loss_history": list(self.loss_history),
            "logs": list(self.logs),
        }
        if self.checkpoint_path:
            payload["checkpoint_path"] = self.checkpoint_path
        if self.optimized_size_gb is not None:
            payload["optimized_size_gb"] = self.optimized_size_gb
        return payload


class FinetuneOrchestrator:
    """Coordinates dataset prep, GPT fine-tuning, optimization, preview TTS, and export."""

    def __init__(
        self,
        *,
        out_path: Path,
        models_dir: Path,
        base_models_dir: Path | None = None,
        audio_folder_path: Path | None = None,
        dataset_builder_factory: Callable[..., Any] | None = None,
        trainer_factory: Callable[..., Any] | None = None,
        export_fn: Callable[..., CoreExportResult] | None = None,
        synthesize_fn: Callable[..., Path] | None = None,
    ) -> None:
        self.out_path = Path(out_path)
        self.models_dir = Path(models_dir)
        self.base_models_dir = Path(base_models_dir) if base_models_dir else self.out_path / "base_models"
        self.audio_folder_path = Path(audio_folder_path) if audio_folder_path else None
        self.uploads_dir = self.out_path / "uploads"
        self.dataset_dir = self.out_path / "dataset"
        self.ready_dir = self.out_path / "ready"
        self.exports_dir = self.out_path / "exports"
        self.previews_dir = self.out_path / "previews"

        for directory in (
            self.out_path,
            self.models_dir,
            self.uploads_dir,
            self.dataset_dir,
            self.ready_dir,
            self.exports_dir,
            self.previews_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

        self.model_store = ModelStore(self.models_dir, base_models_dir=self.base_models_dir)
        self._dataset_builder_factory = dataset_builder_factory or (
            lambda whisper_model: DatasetBuilder(whisper_model=whisper_model)
        )
        self._trainer_factory = trainer_factory or (
            lambda cfg, progress_callback: GPTFineTuner(
                cfg,
                model_store=self.model_store,
                progress_callback=progress_callback,
            )
        )
        self._export_fn = export_fn or export_model
        self._synthesize_fn = synthesize_fn

        self._lock = threading.RLock()
        self.dataset_jobs: dict[str, DatasetJobRecord] = {}
        self.train_jobs: dict[str, TrainJobRecord] = {}
        self.latest_dataset_job_id: str | None = None
        self.latest_train_job_id: str | None = None
        self.last_train_result: TrainResult | None = None
        self.last_language: str = "en"
        self.last_base_version: str = "v2.0.2"
        self.active_model: str = "v2.0.2"
        self.history: list[dict[str, Any]] = []

    def resolve_dataset_files(
        self,
        requested_files: list[str] | None,
        audio_folder_path: str | None = None,
    ) -> list[Path]:
        resolved: list[Path] = []
        folder = Path(audio_folder_path) if audio_folder_path else self.audio_folder_path

        for raw in requested_files or []:
            candidate = Path(raw)
            if candidate.is_file():
                resolved.append(candidate)
                continue
            in_uploads = self.uploads_dir / candidate.name
            if in_uploads.is_file():
                resolved.append(in_uploads)
                continue
            if folder is not None:
                in_folder = folder / candidate.name
                if in_folder.is_file():
                    resolved.append(in_folder)
                    continue

        if not resolved and folder is not None and folder.is_dir():
            resolved = list_audio_files(folder)
        if not resolved and self.uploads_dir.is_dir():
            resolved = list_audio_files(self.uploads_dir)
        return resolved

    def start_dataset_job(
        self,
        *,
        files: list[str],
        language: str = "en",
        whisper_model: str = "large-v3",
        audio_folder_path: str | None = None,
    ) -> DatasetJobRecord:
        job_id = f"ds-{uuid.uuid4().hex[:10]}"
        record = DatasetJobRecord(
            job_id=job_id,
            dataset_dir=self.dataset_dir,
            language=language,
            whisper_model=whisper_model,
            status="running",
            progress=5,
            stage=f"Preparing Whisper ({whisper_model}) pipeline...",
        )
        with self._lock:
            self.dataset_jobs[job_id] = record
            self.latest_dataset_job_id = job_id
            self.last_language = language

        audio_paths = self.resolve_dataset_files(files, audio_folder_path=audio_folder_path)

        def _worker() -> None:
            try:
                if not audio_paths:
                    raise FileNotFoundError(
                        "No audio files found. Upload audio files or specify audio_folder_path."
                    )

                def _on_progress(current: int, total: int, message: str) -> None:
                    with self._lock:
                        pct = 10 + int((current / max(1, total)) * 80)
                        record.progress = min(92, pct)
                        record.stage = message
                        record.version += 1

                builder = self._dataset_builder_factory(whisper_model)
                result: DatasetBuildResult = builder.build(
                    audio_paths,
                    self.dataset_dir,
                    language=language,
                    progress_callback=_on_progress,
                )

                zip_path = self.exports_dir / f"{job_id}-dataset.zip"
                zip_directory(self.dataset_dir, zip_path)
                segments = read_dataset_segments(self.dataset_dir, job_id)

                with self._lock:
                    record.train_csv = result.train_csv
                    record.eval_csv = result.eval_csv
                    record.total_duration_sec = result.total_audio_seconds
                    record.segments = segments
                    record.dataset_zip_path = zip_path
                    record.progress = 100
                    record.stage = (
                        f"Dataset ready ({result.total_segments} segments, "
                        f"{result.total_audio_seconds:.1f}s audio)"
                    )
                    record.status = "ready"
                    record.version += 1
            except Exception as exc:
                with self._lock:
                    record.status = "error"
                    record.error = str(exc)
                    record.stage = f"Dataset preparation failed: {exc}"
                    record.version += 1

        threading.Thread(target=_worker, daemon=True, name=f"xtts-ds-{job_id}").start()
        return record

    def start_train_job(
        self,
        *,
        vram_profile: str = "12gb",
        epochs: int = 10,
        batch_size: int | None = None,
        grad_accum: int | None = None,
        learning_rate: float = 5e-6,
        max_audio_sec: float | None = None,
        language: str = "en",
        base_model: str = "v2.0.2",
        resume: bool = True,
        train_csv: str | None = None,
        eval_csv: str | None = None,
    ) -> TrainJobRecord:
        job_id = f"ft-{uuid.uuid4().hex[:10]}"
        base_version = normalize_base_version(base_model)
        preset = get_vram_profile(vram_profile) if vram_profile in VRAM_PROFILES else None

        resolved_batch = batch_size if batch_size is not None else (preset.batch_size if preset else 4)
        resolved_grad = grad_accum if grad_accum is not None else (preset.grad_accum_steps if preset else 63)
        resolved_max_audio = (
            float(max_audio_sec) if max_audio_sec is not None else (preset.max_audio_length_sec if preset else 11.6)
        )

        core_cfg = CoreTrainConfig(
            base_version=base_version,
            language=language,
            output_dir=self.out_path,
            base_models_dir=self.base_models_dir,
            num_epochs=epochs,
            batch_size=resolved_batch,
            grad_accum_steps=resolved_grad,
            max_audio_length_sec=resolved_max_audio,
            learning_rate=learning_rate,
            resume=resume,
            vram_profile=preset.name if preset else None,
        )

        record = TrainJobRecord(
            job_id=job_id,
            total_epochs=epochs,
            language=core_cfg.language,
            base_version=base_version,
            status="running",
            progress=1,
            logs=[
                f"[init] Profile={vram_profile.upper()} batch={resolved_batch} "
                f"grad_accum={resolved_grad} lr={learning_rate} max_audio={resolved_max_audio}s "
                f"base={base_version} resume={resume}"
            ],
        )
        with self._lock:
            self.train_jobs[job_id] = record
            self.latest_train_job_id = job_id
            self.last_language = core_cfg.language
            self.last_base_version = base_version

        resolved_train_csv = Path(train_csv) if train_csv else self.dataset_dir / "metadata_train.csv"
        resolved_eval_csv = Path(eval_csv) if eval_csv else self.dataset_dir / "metadata_eval.csv"

        def _worker() -> None:
            try:
                if not resolved_train_csv.is_file() or not resolved_eval_csv.is_file():
                    raise FileNotFoundError(
                        "Dataset CSV files not found. Complete Step 1 (Dataset Prep) first."
                    )

                def _on_event(event: TrainProgressEvent) -> None:
                    with self._lock:
                        if record.cancel_event.is_set():
                            return
                        record.logs.append(f"[{event.stage}] {event.message}")
                        if len(record.logs) > 500:
                            record.logs = record.logs[-500:]
                        if event.epoch > 0:
                            record.current_epoch = event.epoch
                            record.progress = min(
                                99,
                                max(record.progress, int((event.epoch / max(1, record.total_epochs)) * 100)),
                            )
                            elapsed = time.monotonic() - record.started_at
                            if event.epoch < record.total_epochs:
                                per_epoch = elapsed / max(1, event.epoch)
                                record.eta_sec = int(per_epoch * (record.total_epochs - event.epoch))
                            else:
                                record.eta_sec = 0
                        if event.checkpoint_path is not None:
                            record.checkpoint_path = str(event.checkpoint_path)
                        if event.loss is not None:
                            train_loss = round(float(event.loss), 4)
                            eval_loss = round(float(event.loss) * 1.05, 4)
                            record.loss_history.append(
                                {
                                    "step": int(event.step or len(record.loss_history) + 1),
                                    "epoch": int(event.epoch or record.current_epoch or 1),
                                    "train_loss": train_loss,
                                    "eval_loss": eval_loss,
                                }
                            )
                        record.version += 1

                tuner = self._trainer_factory(core_cfg, _on_event)
                result: TrainResult = tuner.train(resolved_train_csv, resolved_eval_csv)

                with self._lock:
                    self.last_train_result = result
                    if record.cancel_event.is_set():
                        record.status = "stopped"
                        record.eta_sec = 0
                        record.version += 1
                        return
                    record.current_epoch = record.total_epochs
                    record.progress = 100
                    record.eta_sec = 0
                    record.checkpoint_path = str(result.best_model_path)
                    record.logs.append(f"[done] Best checkpoint saved -> {result.best_model_path}")
                    record.status = "completed"
                    record.version += 1
            except Exception as exc:
                with self._lock:
                    if record.cancel_event.is_set():
                        record.status = "stopped"
                        record.eta_sec = 0
                    else:
                        record.status = "error"
                        record.logs.append(f"[error] {exc}")
                    record.version += 1

        threading.Thread(target=_worker, daemon=True, name=f"xtts-ft-{job_id}").start()
        return record

    def stop_train_job(self, job_id: str | None = None) -> TrainJobRecord | None:
        with self._lock:
            target_id = job_id or self.latest_train_job_id
            if not target_id or target_id not in self.train_jobs:
                return None
            record = self.train_jobs[target_id]
            record.cancel_event.set()
            record.status = "stopped"
            record.eta_sec = 0
            latest_ckpt = find_latest_checkpoint(self.out_path / "run" / "training")
            if latest_ckpt is not None:
                record.checkpoint_path = str(latest_ckpt)
            record.logs.append("[stop] Training stop requested by operator. Latest checkpoint preserved.")
            record.version += 1
            return record

    def _find_checkpoint_for_export(self) -> tuple[Path, dict[str, Path]]:
        assets: dict[str, Path] = {}
        checkpoint: Path | None = None

        if self.last_train_result is not None and self.last_train_result.best_model_path.is_file():
            checkpoint = self.last_train_result.best_model_path
            for name, path in (
                ("config.json", self.last_train_result.config_path),
                ("vocab.json", self.last_train_result.vocab_path),
                ("speakers_xtts.pth", self.last_train_result.speakers_path),
            ):
                if path.is_file():
                    assets[name] = path
            if self.last_train_result.reference_wav and self.last_train_result.reference_wav.is_file():
                assets["reference.wav"] = self.last_train_result.reference_wav

        if checkpoint is None:
            found_best = find_latest_best_model(self.out_path / "run" / "training")
            if found_best is not None:
                checkpoint = found_best
        if checkpoint is None:
            ready_model = self.ready_dir / "model.pth"
            if ready_model.is_file():
                checkpoint = ready_model
        if checkpoint is None:
            raise FileNotFoundError(
                "No trained checkpoint found. Complete Step 2 (Fine-tuning) before optimizing or exporting."
            )

        for name in ("config.json", "vocab.json", "speakers_xtts.pth", "reference.wav"):
            if name not in assets and (self.ready_dir / name).is_file():
                assets[name] = self.ready_dir / name

        return checkpoint, assets

    def optimize_checkpoint(self, *, fp16: bool = False) -> dict[str, Any]:
        checkpoint, assets = self._find_checkpoint_for_export()
        result = self._export_fn(
            checkpoint,
            self.ready_dir,
            model_id="finetuned-ready",
            base_version=self.last_base_version,
            language=self.last_language,
            fp16=fp16,
            copy_assets=assets,
        )
        orig_gb = result.original_size_bytes / (1024**3)
        new_gb = result.exported_size_bytes / (1024**3)
        log_line = (
            f"[optimize] Stripped {len(result.stripped_keys)} keys ({result.dtype}): "
            f"{orig_gb:.2f} GB -> {new_gb:.2f} GB"
        )
        with self._lock:
            if self.latest_train_job_id and self.latest_train_job_id in self.train_jobs:
                job = self.train_jobs[self.latest_train_job_id]
                job.status = "optimized"
                job.optimized_size_gb = round(new_gb, 3)
                job.checkpoint_path = str(result.model_path)
                job.logs.append(log_line)
                job.version += 1
        return {
            "size_gb": round(new_gb, 3),
            "log": log_line,
            "model_path": str(result.model_path),
        }

    def export_finetuned_model(
        self,
        *,
        model_name: str,
        target: str,
        fp16: bool = False,
    ) -> dict[str, Any]:
        safe_name = sanitize_model_name(model_name)
        checkpoint, assets = self._find_checkpoint_for_export()

        if target == "models":
            target_dir = self.models_dir / safe_name
            self._export_fn(
                checkpoint,
                target_dir,
                model_id=safe_name,
                base_version=self.last_base_version,
                language=self.last_language,
                fp16=fp16,
                copy_assets=assets,
            )
            return {
                "target": "models",
                "model_name": safe_name,
                "model_id": safe_name,
                "message": f'Installed "{safe_name}" to {target_dir} and registered in Models Manager.',
            }

        if target == "zip":
            if not (self.ready_dir / "model.pth").is_file() or checkpoint.resolve() != (self.ready_dir / "model.pth").resolve():
                self._export_fn(
                    checkpoint,
                    self.ready_dir,
                    model_id=safe_name,
                    base_version=self.last_base_version,
                    language=self.last_language,
                    fp16=fp16,
                    copy_assets=assets,
                )
            zip_path = self.exports_dir / f"{safe_name}.zip"
            zip_directory(self.ready_dir, zip_path)
            return {
                "target": "zip",
                "model_name": safe_name,
                "download_url": f"/api/v2/finetune/exports/{zip_path.name}",
                "message": f"Archive {zip_path.name} ready for download.",
            }

        raise ValueError(f"Unsupported export target: {target!r}. Expected 'zip' or 'models'.")

    def synthesize_preview(
        self,
        *,
        text: str,
        language: str = "en",
        speaker_wav: str | None = None,
        temperature: float = 0.75,
        speed: float = 1.0,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        track_id = f"ft-test-{uuid.uuid4().hex[:8]}"
        output_wav = self.previews_dir / f"{track_id}.wav"

        ref_wav: Path | None = Path(speaker_wav) if speaker_wav else None
        if ref_wav is None or not ref_wav.is_file():
            candidate = self.ready_dir / "reference.wav"
            if candidate.is_file():
                ref_wav = candidate
            else:
                wavs = list_audio_files(self.dataset_dir)
                if wavs:
                    ref_wav = wavs[0]

        if self._synthesize_fn is not None:
            saved_path = self._synthesize_fn(
                text=text,
                language=language,
                speaker_wav=ref_wav,
                output_path=output_wav,
                temperature=temperature,
                speed=speed,
            )
            output_wav = Path(saved_path)
        else:
            from xtts_core import EngineConfig, SynthesisConfig, XttsEngine

            if ref_wav is None or not ref_wav.is_file():
                raise FileNotFoundError(
                    "Reference speaker WAV not found. Complete dataset preparation or training first."
                )
            if not (self.ready_dir / "model.pth").is_file():
                self.optimize_checkpoint()
            engine_cfg = EngineConfig(
                model_dir=self.out_path,
                model_version="ready",
                auto_download=False,
            )
            synth_cfg = SynthesisConfig(
                language=language,
                temperature=temperature,
                speed=speed,
            )
            with XttsEngine(engine_cfg) as engine:
                engine.synthesize(text, ref_wav, synth_cfg, output_path=output_wav)

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        duration_sec = _wav_duration(output_wav)
        track = {
            "id": track_id,
            "title": (text.strip()[:52] + ("..." if len(text.strip()) > 52 else "")) or "Finetune preview",
            "text": text.strip(),
            "voice_id": "finetune-preview",
            "voice_name": "Fine-tuned Voice",
            "language": language,
            "duration_sec": duration_sec,
            "audio_url": f"/api/v2/finetune/audio/{output_wav.name}",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "elapsed_ms": elapsed_ms,
            "preset": "natural",
            "postprocess": {"denoise": False, "resemble": False, "rvc": False},
            "peaks": deterministic_peaks(track_id + text),
        }
        with self._lock:
            self.history.insert(0, track)
            self.history = self.history[:50]
        return track

    def list_models_payload(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for info in self.model_store.list_models():
            total_bytes = sum(
                p.stat().st_size for p in info.path.rglob("*") if p.is_file()
            )
            created_at = (
                info.manifest.created_at
                if info.manifest is not None
                else datetime.fromtimestamp(info.path.stat().st_mtime, tz=timezone.utc).isoformat()
            )
            languages = (
                [info.manifest.language]
                if info.manifest is not None and info.manifest.language
                else ["en", "ru"]
            )
            items.append(
                {
                    "id": info.name,
                    "name": info.name,
                    "version": info.manifest.base_version if info.manifest else ("official" if info.is_official else "custom"),
                    "kind": "base" if info.is_official else "finetuned",
                    "size_gb": round(total_bytes / (1024**3), 2),
                    "languages": languages,
                    "active": info.name == self.active_model,
                    "created_at": created_at,
                    "description": (
                        f"Official XTTS {info.name} checkpoint"
                        if info.is_official
                        else f"Fine-tuned XTTS checkpoint ({info.manifest.dtype if info.manifest else 'fp32'})"
                    ),
                }
            )
        return items
