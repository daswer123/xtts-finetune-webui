"""FastAPI application for XTTS Fine-tune WebUI v2.0.0."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any, AsyncIterator, Callable
import zipfile

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from xtts_finetune import __version__
from xtts_finetune.jobs import (
    FinetuneOrchestrator,
    get_gpu_info,
    sanitize_model_name,
)

DEFAULT_WEB_DIST = Path(__file__).resolve().parent.parent / "web" / "dist"


class DatasetStartRequest(BaseModel):
    files: list[str] = Field(default_factory=list)
    language: str = "en"
    whisper_model: str = "large-v3"
    audio_folder_path: str | None = None


class TrainStartRequest(BaseModel):
    vram_profile: str = "12gb"
    epochs: int = Field(default=10, ge=1, le=1000)
    batch_size: int | None = Field(default=None, ge=1, le=512)
    grad_accum: int | None = Field(default=None, ge=1, le=512)
    learning_rate: float = Field(default=5e-6, gt=0.0, le=1e-2)
    max_audio_sec: float | None = Field(default=None, gt=0.5, le=30.0)
    language: str = "en"
    base_model: str = "v2.0.2"
    resume: bool = True
    train_csv: str | None = None
    eval_csv: str | None = None


class OptimizeRequest(BaseModel):
    fp16: bool = False


class ExportRequest(BaseModel):
    model_name: str = "custom-xtts"
    target: str = "zip"
    fp16: bool = False


class FinetuneTestRequest(BaseModel):
    text: str
    language: str = "en"
    speaker_wav: str | None = None
    temperature: float = 0.75
    speed: float = 1.0


class SynthesizeRequest(BaseModel):
    text: str
    voice_id: str = "finetune-preview"
    language: str = "en"
    speed: float = 1.0
    temperature: float = 0.75


def _safe_child(root: Path, relative: str) -> Path:
    base = root.resolve()
    target = (base / relative).resolve()
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid path") from exc
    return target


def create_app(
    *,
    out_path: str | Path = "./finetune_models",
    models_dir: str | Path = "./models",
    base_models_dir: str | Path | None = None,
    audio_folder_path: str | Path | None = None,
    web_dist_dir: str | Path | None = None,
    dataset_builder_factory: Callable[..., Any] | None = None,
    trainer_factory: Callable[..., Any] | None = None,
    export_fn: Callable[..., Any] | None = None,
    synthesize_fn: Callable[..., Path] | None = None,
    gpu_info_fn: Callable[[], dict[str, Any]] | None = None,
) -> FastAPI:
    """Create the XTTS Fine-tune WebUI v2 FastAPI app with embedded SPA."""
    app = FastAPI(
        title="XTTS Fine-tune WebUI",
        version=__version__,
        docs_url="/api/docs",
        redoc_url="/api/redoc",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    orchestrator = FinetuneOrchestrator(
        out_path=Path(out_path),
        models_dir=Path(models_dir),
        base_models_dir=Path(base_models_dir) if base_models_dir else None,
        audio_folder_path=Path(audio_folder_path) if audio_folder_path else None,
        dataset_builder_factory=dataset_builder_factory,
        trainer_factory=trainer_factory,
        export_fn=export_fn,
        synthesize_fn=synthesize_fn,
    )
    app.state.orchestrator = orchestrator
    get_gpu = gpu_info_fn or get_gpu_info

    # ── Health & Capabilities ──────────────────────────────────────────────

    @app.get("/api/v2/health")
    async def api_health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "mode": "finetune",
            "active_model": orchestrator.active_model,
            "gpu": get_gpu(),
            "capabilities": {
                "tts": True,
                "streaming": False,
                "batch": False,
                "subtitles": False,
                "rvc": False,
                "openvoice": False,
                "resemble": False,
                "translate": False,
                "finetune": True,
            },
        }

    # ── Voices & History (SPA bootstrap endpoints) ─────────────────────────

    @app.get("/api/v2/voices")
    async def api_list_voices() -> list[dict[str, Any]]:
        voices: list[dict[str, Any]] = []
        ref_wav = orchestrator.ready_dir / "reference.wav"
        if ref_wav.is_file():
            voices.append(
                {
                    "id": "finetune-reference",
                    "name": "Reference Speaker",
                    "kind": "custom",
                    "language": orchestrator.last_language,
                    "duration_sec": 0.0,
                    "sample_url": "/api/v2/finetune/ready/reference.wav",
                    "tags": ["finetune", "reference"],
                    "created_at": datetime.fromtimestamp(
                        ref_wav.stat().st_mtime, tz=timezone.utc
                    ).isoformat(),
                }
            )
        return voices

    @app.get("/api/v2/tts/history")
    async def api_tts_history() -> list[dict[str, Any]]:
        return list(orchestrator.history)

    @app.post("/api/v2/tts/synthesize")
    async def api_tts_synthesize(req: SynthesizeRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(
                orchestrator.synthesize_preview,
                text=req.text,
                language=req.language,
                temperature=req.temperature,
                speed=req.speed,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    # ── Models Manager ─────────────────────────────────────────────────────

    @app.get("/api/v2/models")
    async def api_list_models() -> list[dict[str, Any]]:
        return orchestrator.list_models_payload()

    @app.post("/api/v2/models/{model_id}/activate")
    async def api_activate_model(model_id: str) -> dict[str, Any]:
        orchestrator.active_model = model_id
        return {"active_model": model_id}

    @app.post("/api/v2/models/import")
    async def api_import_model(file: UploadFile = File(...)) -> dict[str, Any]:
        filename = file.filename or "imported-model.zip"
        model_name = sanitize_model_name(Path(filename).stem)
        target_dir = orchestrator.models_dir / model_name
        target_dir.mkdir(parents=True, exist_ok=True)
        tmp_zip = orchestrator.exports_dir / f"import-{model_name}.zip"
        data = await file.read()
        tmp_zip.write_bytes(data)
        try:
            with zipfile.ZipFile(tmp_zip, "r") as zf:
                zf.extractall(target_dir)
        except zipfile.BadZipFile as exc:
            shutil.rmtree(target_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail="Invalid ZIP archive") from exc
        finally:
            tmp_zip.unlink(missing_ok=True)

        models = orchestrator.list_models_payload()
        for item in models:
            if item["id"] == model_name:
                return item
        return {
            "id": model_name,
            "name": model_name,
            "version": "ft-zip",
            "kind": "finetuned",
            "size_gb": round(len(data) / (1024**3), 2),
            "languages": [orchestrator.last_language],
            "active": False,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "description": f"Imported fine-tuned XTTS checkpoint from {filename}.",
        }

    @app.delete("/api/v2/models/{model_id}")
    async def api_delete_model(model_id: str) -> dict[str, str]:
        target_dir = _safe_child(orchestrator.models_dir, model_id)
        if not target_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
        shutil.rmtree(target_dir)
        return {"deleted": model_id}

    # ── Finetune: Step 1 (Upload & Dataset Prep + SSE) ─────────────────────

    @app.post("/api/v2/finetune/upload")
    async def api_upload_audio(
        files: list[UploadFile] = File(...),
    ) -> dict[str, Any]:
        saved: list[str] = []
        for upload in files:
            safe_name = Path(upload.filename or f"audio_{len(saved)}.wav").name
            dest = _safe_child(orchestrator.uploads_dir, safe_name)
            dest.write_bytes(await upload.read())
            saved.append(safe_name)
        return {"files": saved, "upload_dir": str(orchestrator.uploads_dir)}

    @app.post("/api/v2/finetune/dataset")
    async def api_start_dataset(req: DatasetStartRequest) -> dict[str, Any]:
        record = orchestrator.start_dataset_job(
            files=req.files,
            language=req.language,
            whisper_model=req.whisper_model,
            audio_folder_path=req.audio_folder_path,
        )
        return {"job_id": record.job_id, "status": record.status}

    @app.get("/api/v2/finetune/dataset/{job_id}/events")
    async def api_dataset_events(job_id: str) -> StreamingResponse:
        record = orchestrator.dataset_jobs.get(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Dataset job not found: {job_id}")

        async def _stream() -> AsyncIterator[str]:
            last_version = -1
            while True:
                if record.version != last_version:
                    last_version = record.version
                    yield f"data: {json.dumps(record.to_payload())}\n\n"
                if record.status in ("ready", "error"):
                    break
                await asyncio.sleep(0.1)

        return StreamingResponse(
            _stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/v2/finetune/dataset/{job_id}/download")
    async def api_dataset_download(job_id: str) -> FileResponse:
        record = orchestrator.dataset_jobs.get(job_id)
        if record is None or record.dataset_zip_path is None or not record.dataset_zip_path.is_file():
            raise HTTPException(status_code=404, detail="Dataset archive not ready")
        return FileResponse(
            path=record.dataset_zip_path,
            filename="dataset.zip",
            media_type="application/zip",
        )

    @app.get("/api/v2/finetune/dataset/{job_id}/segments/{segment_path:path}")
    async def api_dataset_segment_audio(job_id: str, segment_path: str) -> FileResponse:
        record = orchestrator.dataset_jobs.get(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Dataset job not found: {job_id}")
        target = _safe_child(record.dataset_dir, segment_path)
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Segment audio not found")
        return FileResponse(path=target, media_type="audio/wav")

    # ── Finetune: Step 2 (Train + SSE + Stop + Optimize) ───────────────────

    @app.post("/api/v2/finetune/train")
    async def api_start_train(req: TrainStartRequest) -> dict[str, Any]:
        record = orchestrator.start_train_job(
            vram_profile=req.vram_profile,
            epochs=req.epochs,
            batch_size=req.batch_size,
            grad_accum=req.grad_accum,
            learning_rate=req.learning_rate,
            max_audio_sec=req.max_audio_sec,
            language=req.language,
            base_model=req.base_model,
            resume=req.resume,
            train_csv=req.train_csv,
            eval_csv=req.eval_csv,
        )
        return {"job_id": record.job_id, "status": record.status}

    @app.get("/api/v2/finetune/train/{job_id}/events")
    async def api_train_events(job_id: str) -> StreamingResponse:
        record = orchestrator.train_jobs.get(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Training job not found: {job_id}")

        async def _stream() -> AsyncIterator[str]:
            last_version = -1
            while True:
                if record.version != last_version:
                    last_version = record.version
                    yield f"data: {json.dumps(record.to_payload())}\n\n"
                if record.status in ("completed", "stopped", "optimized", "error"):
                    break
                await asyncio.sleep(0.1)

        return StreamingResponse(
            _stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/v2/finetune/train/{job_id}/stop")
    async def api_stop_train_by_id(job_id: str) -> dict[str, Any]:
        record = orchestrator.stop_train_job(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Training job not found: {job_id}")
        return record.to_payload()

    @app.post("/api/v2/finetune/stop")
    async def api_stop_latest_train() -> dict[str, Any]:
        record = orchestrator.stop_train_job()
        if record is None:
            raise HTTPException(status_code=404, detail="No active training job")
        return record.to_payload()

    @app.post("/api/v2/finetune/optimize")
    async def api_optimize(req: OptimizeRequest | None = None) -> dict[str, Any]:
        fp16 = req.fp16 if req is not None else False
        try:
            return await asyncio.to_thread(orchestrator.optimize_checkpoint, fp16=fp16)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    # ── Finetune: Step 3 (Test & Export) ───────────────────────────────────

    @app.post("/api/v2/finetune/test")
    async def api_finetune_test(req: FinetuneTestRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(
                orchestrator.synthesize_preview,
                text=req.text,
                language=req.language,
                speaker_wav=req.speaker_wav,
                temperature=req.temperature,
                speed=req.speed,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/v2/finetune/export")
    async def api_finetune_export(req: ExportRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(
                orchestrator.export_finetuned_model,
                model_name=req.model_name,
                target=req.target,
                fp16=req.fp16,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/v2/finetune/exports/{filename}")
    async def api_download_export(filename: str) -> FileResponse:
        target = _safe_child(orchestrator.exports_dir, filename)
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Export archive not found")
        return FileResponse(path=target, filename=target.name, media_type="application/zip")

    @app.get("/api/v2/finetune/audio/{filename}")
    async def api_preview_audio(filename: str) -> FileResponse:
        target = _safe_child(orchestrator.previews_dir, filename)
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Preview audio not found")
        return FileResponse(path=target, media_type="audio/wav")

    @app.get("/api/v2/finetune/ready/{filename}")
    async def api_ready_asset(filename: str) -> FileResponse:
        target = _safe_child(orchestrator.ready_dir, filename)
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Ready asset not found")
        return FileResponse(path=target)

    # ── Embedded SPA (must be mounted last) ────────────────────────────────

    dist_path = Path(web_dist_dir) if web_dist_dir is not None else DEFAULT_WEB_DIST
    if dist_path.is_dir():
        app.mount("/", StaticFiles(directory=str(dist_path), html=True), name="spa")

    return app
