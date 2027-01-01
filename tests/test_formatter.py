import csv
import importlib
import sys
import types
from pathlib import Path


class _FakeTensor:
    def __init__(self, length: int, channels: int = 1):
        self._length = length
        self._channels = channels
        self.shape = (length,) if channels == 1 else (channels, length)

    def size(self, dim: int = -1):
        if dim == 0:
            return self._channels
        return self._length

    def squeeze(self):
        return _FakeTensor(self._length, channels=1)

    def unsqueeze(self, dim: int):
        return self

    def __getitem__(self, item):
        if isinstance(item, slice):
            start = item.start or 0
            stop = self._length if item.stop is None else min(item.stop, self._length)
            return _FakeTensor(max(0, stop - start), channels=1)
        return self


class _FakeSeries:
    def __init__(self, values):
        self._values = list(values)

    def astype(self, typ):
        return _FakeSeries([typ(v) for v in self._values])

    @property
    def str(self):
        return self

    def startswith(self, prefix):
        return _FakeMask([v.startswith(prefix) for v in self._values])


class _FakeMask:
    def __init__(self, flags):
        self._flags = list(flags)

    def any(self):
        return any(self._flags)


class _FakeDataFrame:
    def __init__(self, data=None, columns=None):
        self.columns = list(columns) if columns is not None else []
        self._rows = []
        if isinstance(data, dict):
            if not self.columns:
                self.columns = list(data.keys())
            n = len(next(iter(data.values()), []))
            for i in range(n):
                self._rows.append({k: data[k][i] for k in self.columns})
        elif isinstance(data, list):
            self._rows = [dict(r) for r in data]
            if not self.columns and self._rows:
                self.columns = list(self._rows[0].keys())

    @property
    def empty(self):
        return len(self._rows) == 0

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return _FakeDataFrame(self._rows[key], columns=self.columns)
        return _FakeSeries([r[key] for r in self._rows])

    def drop_duplicates(self, subset=None):
        seen = set()
        out = []
        cols = subset or self.columns
        for r in self._rows:
            k = tuple(r[c] for c in cols)
            if k not in seen:
                seen.add(k)
                out.append(r)
        return _FakeDataFrame(out, columns=self.columns)

    def reset_index(self, drop=True):
        return _FakeDataFrame(self._rows, columns=self.columns)

    def sample(self, frac=1):
        return _FakeDataFrame(self._rows, columns=self.columns)

    def sort_values(self, col):
        return _FakeDataFrame(sorted(self._rows, key=lambda r: r[col]), columns=self.columns)

    def to_csv(self, path, sep="|", index=False):
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.columns, delimiter=sep)
            writer.writeheader()
            writer.writerows(self._rows)


def _make_fake_pandas():
    mod = types.ModuleType("pandas")
    mod.DataFrame = _FakeDataFrame

    def read_csv(path, sep="|"):
        with open(path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter=sep)
            return _FakeDataFrame(list(reader), columns=reader.fieldnames)

    def concat(dfs, ignore_index=True):
        rows = []
        cols = []
        for df in dfs:
            if not cols and df.columns:
                cols = list(df.columns)
            rows.extend(df._rows)
        return _FakeDataFrame(rows, columns=cols)

    mod.read_csv = read_csv
    mod.concat = concat
    return mod


def _load_formatter_with_mocks(monkeypatch, saved_wavs, duration_sec=180):
    sr = 22050
    total_frames = sr * duration_sec

    fake_torch = types.ModuleType("torch")
    fake_torch.set_num_threads = lambda n: None
    fake_torch.mean = lambda wav, dim=0, keepdim=True: _FakeTensor(wav.size(-1), channels=1)

    fake_torchaudio = types.ModuleType("torchaudio")
    fake_torchaudio.info = lambda path: types.SimpleNamespace(num_frames=total_frames, sample_rate=sr)
    fake_torchaudio.load = lambda path: (_FakeTensor(total_frames, channels=1), sr)
    fake_torchaudio.save = lambda path, audio, sample_rate: (
        saved_wavs.append((path, audio.size(-1), sample_rate)),
        Path(path).write_bytes(b"WAV"),
    )

    fake_tqdm = types.ModuleType("tqdm")
    fake_tqdm.tqdm = lambda iterable, **kwargs: iterable

    tts_pkg = types.ModuleType("TTS")
    tts_sub = types.ModuleType("TTS.tts")
    tts_layers = types.ModuleType("TTS.tts.layers")
    tts_xtts = types.ModuleType("TTS.tts.layers.xtts")
    tts_tok = types.ModuleType("TTS.tts.layers.xtts.tokenizer")
    tts_tok.multilingual_cleaners = lambda text, lang: text.strip().lower()

    monkeypatch.setitem(sys.modules, "pandas", _make_fake_pandas())
    monkeypatch.setitem(sys.modules, "tqdm", fake_tqdm)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torchaudio", fake_torchaudio)
    monkeypatch.setitem(sys.modules, "TTS", tts_pkg)
    monkeypatch.setitem(sys.modules, "TTS.tts", tts_sub)
    monkeypatch.setitem(sys.modules, "TTS.tts.layers", tts_layers)
    monkeypatch.setitem(sys.modules, "TTS.tts.layers.xtts", tts_xtts)
    monkeypatch.setitem(sys.modules, "TTS.tts.layers.xtts.tokenizer", tts_tok)

    sys.modules.pop("utils.formatter", None)
    return importlib.import_module("utils.formatter")


def test_format_audio_list_empty_transcript_does_not_crash(tmp_path: Path, monkeypatch):
    saved = []
    formatter = _load_formatter_with_mocks(monkeypatch, saved, duration_sec=60)

    audio = tmp_path / "silent.wav"
    audio.write_bytes(b"RIFF")

    class _EmptyASR:
        def transcribe(self, *args, **kwargs):
            return [], None

    out_dir = tmp_path / "dataset"
    train_csv, eval_csv, total_sec = formatter.format_audio_list(
        [str(audio)],
        asr_model=_EmptyASR(),
        target_language="en",
        out_path=str(out_dir),
    )

    assert not Path(train_csv).exists()
    assert not Path(eval_csv).exists()
    assert total_sec == 60.0
    assert (out_dir / "lang.txt").read_text(encoding="utf-8").strip() == "en"


def test_format_audio_list_creates_csv_and_counts_duration_on_rerun(tmp_path: Path, monkeypatch):
    saved = []
    formatter = _load_formatter_with_mocks(monkeypatch, saved, duration_sec=180)

    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"RIFF")

    word_cls = types.SimpleNamespace
    seg_cls = types.SimpleNamespace

    class _FakeASR:
        def __init__(self):
            self.calls = 0

        def transcribe(self, *args, **kwargs):
            self.calls += 1
            seg = seg_cls(
                words=[
                    word_cls(word=" Hello", start=0.0, end=0.5),
                    word_cls(word=" world.", start=0.5, end=1.2),
                    word_cls(word=" Second", start=1.5, end=2.0),
                    word_cls(word=" phrase", start=2.0, end=2.8),
                ]
            )
            return [seg], None

    asr = _FakeASR()
    out_dir = tmp_path / "dataset"

    # First run creates both segments (including final phrase without terminal punctuation)
    train_csv, eval_csv, total_sec = formatter.format_audio_list(
        [str(audio)],
        asr_model=asr,
        target_language="en",
        out_path=str(out_dir),
    )
    assert asr.calls == 1
    assert total_sec == 180.0
    assert Path(train_csv).exists()
    assert Path(eval_csv).exists()
    assert len(saved) == 2

    # Second run skips transcription of already processed file, yet still counts its duration (#92/#94)
    _, _, rerun_total_sec = formatter.format_audio_list(
        [str(audio)],
        asr_model=asr,
        target_language="en",
        out_path=str(out_dir),
    )
    assert asr.calls == 1
    assert rerun_total_sec == 180.0
