"""FastAPI & SPA integration tests for XTTS Fine-tune WebUI v2.0.0."""

from __future__ import annotations

import json
from pathlib import Path
import time
import wave
import zipfile

from fastapi.testclient import TestClient

from xtts_core.train.dataset import DatasetBuildResult
from xtts_core.train.export import ExportResult as CoreExportResult
from xtts_core.train.gpt_trainer import TrainProgressEvent, TrainResult
from xtts_finetune.server import create_app


def _write_dummy_wav(path: Path, seconds: float = 0.5, sr: int = 22050) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = b"\x00\x00" * int(sr * seconds)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(frames)
    return path


def _parse_sse_events(body: str) -> list[dict]:
    events: list[dict] = []
    for line in body.splitlines():
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: ") :]))
    return events


class _FakeDatasetBuilder:
    def __init__(self, whisper_model: str = "large-v3") -> None:
        self.whisper_model = whisper_model

    def build(self, audio_files, output_dir, *, language="en", progress_callback=None, **_):
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        wav_rel = "wavs/sample_00000000.wav"
        _write_dummy_wav(out / wav_rel, seconds=1.2)
        train_csv = out / "metadata_train.csv"
        eval_csv = out / "metadata_eval.csv"
        lang_file = out / "lang.txt"
        train_csv.write_text(
            f"audio_file|text|speaker_name\n{wav_rel}|Hello studio world.|coqui\n",
            encoding="utf-8",
        )
        eval_csv.write_text(
            f"audio_file|text|speaker_name\n{wav_rel}|Eval clip.|coqui\n",
            encoding="utf-8",
        )
        lang_file.write_text(f"{language}\n", encoding="utf-8")
        if progress_callback:
            progress_callback(1, max(1, len(audio_files)), "Processed sample.wav")
        return DatasetBuildResult(
            train_csv=train_csv,
            eval_csv=eval_csv,
            lang_file=lang_file,
            total_audio_seconds=1.2,
            processed_files=len(audio_files),
            skipped_files=0,
            total_segments=1,
        )


class _FakeFineTuner:
    def __init__(self, config, progress_callback=None) -> None:
        self.config = config
        self.progress_callback = progress_callback

    def train(self, train_csv, eval_csv) -> TrainResult:
        out_dir = self.config.output_dir
        ready = out_dir / "ready"
        run_dir = out_dir / "run" / "training" / "GPT_XTTS_FT"
        ready.mkdir(parents=True, exist_ok=True)
        run_dir.mkdir(parents=True, exist_ok=True)

        best_model = run_dir / "best_model.pth"
        best_model.write_bytes(b"fake-checkpoint-bytes" * 100)
        cfg_path = ready / "config.json"
        vocab_path = ready / "vocab.json"
        speakers_path = ready / "speakers_xtts.pth"
        ref_wav = _write_dummy_wav(ready / "reference.wav", seconds=1.0)
        cfg_path.write_text('{"model": "xtts"}', encoding="utf-8")
        vocab_path.write_text('{"vocab": []}', encoding="utf-8")
        speakers_path.write_bytes(b"speakers")

        if self.progress_callback:
            for ep in range(1, self.config.num_epochs + 1):
                self.progress_callback(
                    TrainProgressEvent(
                        stage="train_step",
                        message=f"Epoch {ep}/{self.config.num_epochs}, step {ep * 25}",
                        epoch=ep,
                        total_epochs=self.config.num_epochs,
                        step=ep * 25,
                        loss=round(2.5 - ep * 0.3, 3),
                        checkpoint_path=best_model,
                    )
                )
        return TrainResult(
            output_dir=ready,
            training_run_dir=run_dir,
            best_model_path=best_model,
            config_path=cfg_path,
            vocab_path=vocab_path,
            speakers_path=speakers_path,
            reference_wav=ref_wav,
            resumed_from=None,
        )


def _fake_export(
    checkpoint_path,
    output_dir,
    *,
    model_id="custom",
    base_version="v2.0.2",
    language="en",
    fp16=False,
    copy_assets=None,
    **_,
) -> CoreExportResult:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_path = out / "model.pth"
    model_path.write_bytes(b"optimized-weights")
    if copy_assets:
        for name, src in copy_assets.items():
            src_p = Path(src)
            if src_p.is_file():
                dst_p = out / name
                if src_p.resolve() != dst_p.resolve():
                    dst_p.write_bytes(src_p.read_bytes())
    manifest_path = out / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model_id": model_id,
                "base_version": base_version,
                "language": language,
                "dtype": "fp16" if fp16 else "fp32",
                "created_at": "2027-01-01T00:00:00+00:00",
                "files": {"model.pth": model_path.stat().st_size},
                "stripped_keys": ["optimizer", "model.dvae.encoder"],
                "metadata": {},
            }
        ),
        encoding="utf-8",
    )
    return CoreExportResult(
        model_path=model_path,
        manifest_path=manifest_path,
        original_size_bytes=5_000_000_000,
        exported_size_bytes=1_710_000_000,
        stripped_keys=["optimizer", "model.dvae.encoder"],
        dtype="fp16" if fp16 else "fp32",
    )


def _fake_synthesize(*, text, language, speaker_wav, output_path, **_):
    return _write_dummy_wav(Path(output_path), seconds=1.5)


def _build_test_client(tmp_path: Path) -> TestClient:
    app = create_app(
        out_path=tmp_path / "finetune_out",
        models_dir=tmp_path / "models",
        dataset_builder_factory=lambda whisper_model: _FakeDatasetBuilder(whisper_model),
        trainer_factory=lambda cfg, cb: _FakeFineTuner(cfg, progress_callback=cb),
        export_fn=_fake_export,
        synthesize_fn=_fake_synthesize,
        gpu_info_fn=lambda: {
            "available": True,
            "name": "NVIDIA RTX 4090 (Mock)",
            "vram_used_gb": 1.2,
            "vram_total_gb": 24.0,
            "cuda_version": "12.4",
        },
    )
    return TestClient(app)


def test_spa_root_and_health_contract(tmp_path: Path):
    client = _build_test_client(tmp_path)

    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert "text/html" in root_resp.headers["content-type"]
    assert "<div id=\"root\">" in root_resp.text

    health_resp = client.get("/api/v2/health")
    assert health_resp.status_code == 200
    payload = health_resp.json()
    assert payload["status"] == "ok"
    assert payload["version"] == "2.0.0"
    assert payload["mode"] == "finetune"
    assert payload["capabilities"]["finetune"] is True
    assert payload["gpu"]["available"] is True
    assert payload["gpu"]["vram_total_gb"] == 24.0


def test_full_three_step_finetune_wizard_flow(tmp_path: Path):
    client = _build_test_client(tmp_path)

    # Step 1: Upload audio + prepare dataset + SSE stream + download zip & segment
    wav_file = _write_dummy_wav(tmp_path / "raw_voice.wav", seconds=1.0)
    with open(wav_file, "rb") as fh:
        up = client.post("/api/v2/finetune/upload", files=[("files", ("raw_voice.wav", fh, "audio/wav"))])
    assert up.status_code == 200
    assert up.json()["files"] == ["raw_voice.wav"]

    ds_start = client.post(
        "/api/v2/finetune/dataset",
        json={"files": ["raw_voice.wav"], "language": "en", "whisper_model": "large-v3"},
    )
    assert ds_start.status_code == 200
    ds_job_id = ds_start.json()["job_id"]

    ds_sse = client.get(f"/api/v2/finetune/dataset/{ds_job_id}/events")
    assert ds_sse.status_code == 200
    assert "text/event-stream" in ds_sse.headers["content-type"]
    ds_events = _parse_sse_events(ds_sse.text)
    assert ds_events[-1]["status"] == "ready"
    assert ds_events[-1]["progress"] == 100
    assert len(ds_events[-1]["segments"]) == 1
    seg_url = ds_events[-1]["segments"][0]["audio_url"]
    zip_url = ds_events[-1]["dataset_zip_url"]

    assert client.get(seg_url).status_code == 200
    zip_resp = client.get(zip_url)
    assert zip_resp.status_code == 200
    assert zip_resp.headers["content-type"] == "application/zip"

    # Step 2: Train + SSE loss_history/logs + Optimize
    tr_start = client.post(
        "/api/v2/finetune/train",
        json={
            "vram_profile": "12gb",
            "epochs": 3,
            "batch_size": 4,
            "grad_accum": 64,
            "learning_rate": 5e-6,
            "max_audio_sec": 14,
            "language": "en",
            "base_model": "xtts-v2.0.3-base",
        },
    )
    assert tr_start.status_code == 200
    tr_job_id = tr_start.json()["job_id"]

    tr_sse = client.get(f"/api/v2/finetune/train/{tr_job_id}/events")
    assert tr_sse.status_code == 200
    tr_events = _parse_sse_events(tr_sse.text)
    final_tr = tr_events[-1]
    assert final_tr["status"] == "completed"
    assert final_tr["current_epoch"] == 3
    assert len(final_tr["loss_history"]) == 3
    assert final_tr["loss_history"][0]["train_loss"] > final_tr["loss_history"][-1]["train_loss"]
    assert any("best_model.pth" in line for line in final_tr["logs"])

    opt_resp = client.post("/api/v2/finetune/optimize", json={"fp16": True})
    assert opt_resp.status_code == 200
    opt_data = opt_resp.json()
    assert opt_data["size_gb"] > 0
    assert "[optimize]" in opt_data["log"]

    # Step 3: Audition test + Export to ZIP & Models Manager
    test_resp = client.post(
        "/api/v2/finetune/test",
        json={"text": "Audition take from fine-tuned model.", "language": "en"},
    )
    assert test_resp.status_code == 200
    track = test_resp.json()
    assert track["audio_url"].startswith("/api/v2/finetune/audio/")
    assert client.get(track["audio_url"]).status_code == 200

    export_zip = client.post(
        "/api/v2/finetune/export",
        json={"model_name": "my-studio-voice", "target": "zip"},
    )
    assert export_zip.status_code == 200
    zip_payload = export_zip.json()
    assert zip_payload["target"] == "zip"
    assert zip_payload["download_url"].endswith("my-studio-voice.zip")
    dl = client.get(zip_payload["download_url"])
    assert dl.status_code == 200

    export_models = client.post(
        "/api/v2/finetune/export",
        json={"model_name": "my-studio-voice", "target": "models"},
    )
    assert export_models.status_code == 200
    assert export_models.json()["model_id"] == "my-studio-voice"

    models_list = client.get("/api/v2/models").json()
    assert any(m["id"] == "my-studio-voice" for m in models_list)


def test_stop_training_endpoint(tmp_path: Path):
    def _slow_trainer(cfg, cb):
        class _Slow:
            def train(self, train_csv, eval_csv):
                time.sleep(0.4)
                return _FakeFineTuner(cfg, progress_callback=cb).train(train_csv, eval_csv)

        return _Slow()

    app = create_app(
        out_path=tmp_path / "finetune_out",
        models_dir=tmp_path / "models",
        trainer_factory=_slow_trainer,
    )
    ds_dir = tmp_path / "finetune_out" / "dataset"
    ds_dir.mkdir(parents=True, exist_ok=True)
    (ds_dir / "metadata_train.csv").write_text("audio_file|text|speaker_name\na.wav|hi|coqui\n", encoding="utf-8")
    (ds_dir / "metadata_eval.csv").write_text("audio_file|text|speaker_name\na.wav|hi|coqui\n", encoding="utf-8")

    client = TestClient(app)
    res = client.post("/api/v2/finetune/train", json={"epochs": 5, "language": "en"})
    job_id = res.json()["job_id"]

    stop_res = client.post(f"/api/v2/finetune/train/{job_id}/stop")
    assert stop_res.status_code == 200
    assert stop_res.json()["status"] == "stopped"
