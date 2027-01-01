"""Unit tests for headlessXttsTrain.py (v2.0.0 over xtts-core[train])."""

from __future__ import annotations

from pathlib import Path
import sys
import types
import zipfile

import pytest

import headlessXttsTrain as headless


def test_parser_accepts_all_legacy_and_v2_flags():
    parser = headless.build_parser()

    args_new = parser.parse_args(
        [
            "--input",
            "voice.wav",
            "--lang",
            "ru",
            "--num_epochs",
            "8",
            "--batch_size",
            "4",
            "--grad_acumm",
            "64",
            "--max_audio_length",
            "12",
            "--vram_profile",
            "12gb",
            "--yes",
            "--no_optimize",
            "--fp16",
        ]
    )
    assert args_new.input == "voice.wav"
    assert args_new.lang == "ru"
    assert args_new.epochs == 8
    assert args_new.batch_size == 4
    assert args_new.grad_acumm == 64
    assert args_new.max_audio_length == 12.0
    assert args_new.vram_profile == "12gb"
    assert args_new.yes is True
    assert args_new.no_optimize is True
    assert args_new.fp16 is True

    args_legacy = parser.parse_args(["--input_audio", "old.mp3", "--epochs", "6", "-y"])
    assert args_legacy.input == "old.mp3"
    assert args_legacy.epochs == 6
    assert args_legacy.yes is True
    assert args_legacy.no_optimize is False


def test_find_audio_files_and_resolve_inputs(tmp_path: Path):
    sub = tmp_path / "nested"
    sub.mkdir()
    a1 = tmp_path / "clip1.wav"
    a2 = sub / "clip2.MP3"
    ignored_hidden = tmp_path / ".hidden.wav"
    ignored_txt = tmp_path / "notes.txt"
    for p in (a1, a2, ignored_hidden, ignored_txt):
        p.write_bytes(b"data")

    found = headless.find_audio_files(tmp_path)
    assert found == sorted([a1, a2])

    assert headless.resolve_inputs(str(a1)) == [a1]
    assert headless.resolve_inputs(str(tmp_path)) == sorted([a1, a2])
    assert headless.resolve_inputs("https://youtu.be/abc, https://youtu.be/def") == [
        "https://youtu.be/abc",
        "https://youtu.be/def",
    ]

    with pytest.raises(FileNotFoundError):
        headless.resolve_inputs(str(tmp_path / "does_not_exist.wav"))


def test_derive_model_name(tmp_path: Path):
    audio = tmp_path / "speaker_01.wav"
    audio.write_bytes(b"x")

    assert headless.derive_model_name(str(audio), [audio], explicit_name="custom") == "custom"
    assert headless.derive_model_name(str(audio), [audio]) == "speaker_01"
    assert headless.derive_model_name(str(tmp_path), [audio]) == tmp_path.name
    assert (
        headless.derive_model_name(
            "https://youtu.be/dQw4w9WgXcQ?t=5",
            ["https://youtu.be/dQw4w9WgXcQ?t=5"],
        )
        == "dQw4w9WgXcQ"
    )


def test_zip_dataset(tmp_path: Path):
    ds = tmp_path / "dataset"
    (ds / "wavs").mkdir(parents=True)
    (ds / "metadata_train.csv").write_text("audio_file|text|speaker_name\n", encoding="utf-8")
    (ds / "wavs" / "a.wav").write_bytes(b"RIFF")

    out_zip = tmp_path / "dataset.zip"
    headless.zip_dataset(ds, out_zip)

    with zipfile.ZipFile(out_zip) as zf:
        names = set(zf.namelist())
    assert "metadata_train.csv" in names
    assert "wavs/a.wav" in names


def test_optimize_model_headless_uses_xtts_core_export(tmp_path: Path, monkeypatch):
    ckpt_file = tmp_path / "model.pth"
    ckpt_file.write_bytes(b"initial")

    saved_payload = {}

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
    fake_torch.device = lambda name: name

    def fake_load(path, map_location=None, weights_only=True):
        assert weights_only is False
        return {
            "optimizer": {"state": 1},
            "model": {
                "gpt.weight": [1, 2],
                "dvae.encoder.weight": [3, 4],
                "hifigan.weight": [5, 6],
            },
        }

    def fake_save(obj, path):
        saved_payload["obj"] = obj
        Path(path).write_bytes(b"optimized")

    fake_torch.load = fake_load
    fake_torch.save = fake_save
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    status, out_path = headless.optimize_model_headless(ckpt_file, model_id="voice-1", language="en")

    assert "successfully" in status.lower()
    assert Path(out_path) == ckpt_file
    assert ckpt_file.read_bytes() == b"optimized"
    assert (tmp_path / "manifest.json").is_file()
    assert "optimizer" not in saved_payload["obj"]
    assert set(saved_payload["obj"]["model"].keys()) == {"gpt.weight", "hifigan.weight"}
