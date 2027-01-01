"""Headless XTTS v2 fine-tuning & inference CLI powered by xtts-core[train]."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import traceback
import zipfile

AUDIO_EXTENSIONS = (".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".opus")
SUPPORTED_LANGUAGES = (
    "en", "es", "fr", "de", "it", "pt", "pl", "tr",
    "ru", "nl", "cs", "ar", "zh", "hu", "ko", "ja",
)
WHISPER_MODELS = (
    "large-v3",
    "large-v3-turbo",
    "faster-whisper-large-v3-turbo",
    "large-v2",
    "large",
    "medium",
    "small",
    "tiny",
)
VRAM_PROFILE_CHOICES = ("8gb", "12gb", "24gb")


def check_yt_dlp() -> bool:
    try:
        result = subprocess.run(["yt-dlp", "--version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if result.returncode != 0:
            raise RuntimeError("yt-dlp exited with non-zero status")
        return True
    except Exception:
        print("Error: 'yt-dlp' is not installed or not found in your PATH.")
        print("Please install it from https://github.com/yt-dlp/yt-dlp or via your OS package manager.")
        sys.exit(1)


def download_youtube_audio(url: str, output_dir: str | Path) -> list[Path]:
    check_yt_dlp()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "yt-dlp",
        "-f", "bestaudio",
        "--extract-audio",
        "--audio-format", "wav",
        "-o", str(out_dir / "%(title).200s.%(ext)s"),
        url,
    ]
    print(f"Downloading YouTube audio: {url}")
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        print("yt-dlp error output:\n", result.stderr)
        raise RuntimeError(f"yt-dlp failed to download audio from {url}")
    return sorted(out_dir.glob("*.wav"))


def run_ffmpeg(cmd: list[str]) -> bool:
    try:
        print(f"Running FFmpeg command: {' '.join(cmd)}")
        process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="ignore"
        )
        _, stderr = process.communicate()
        if process.returncode != 0:
            print(f"FFmpeg Error Output:\n{stderr}")
            raise RuntimeError(f"FFmpeg command failed with exit code {process.returncode}")
        return True
    except FileNotFoundError:
        print("Error: ffmpeg command not found. Please ensure FFmpeg is installed and in your PATH.")
        return False
    except Exception as exc:
        print(f"An error occurred while running FFmpeg: {exc}")
        return False


def get_audio_duration(file_path: str | Path) -> float | None:
    try:
        import soundfile as sf

        info = sf.info(str(file_path))
        if info.samplerate > 0:
            return info.frames / float(info.samplerate)
    except Exception:
        pass

    try:
        import torchaudio

        info = torchaudio.info(str(file_path))
        if info.sample_rate > 0:
            return info.num_frames / float(info.sample_rate)
    except Exception:
        pass

    try:
        cmd = ["ffmpeg", "-i", str(file_path), "-f", "null", "-"]
        process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="ignore"
        )
        _, stderr = process.communicate()
        for line in stderr.splitlines():
            if "Duration:" in line:
                time_str = line.split("Duration:")[1].split(",")[0].strip()
                h, m, s = map(float, time_str.split(":"))
                return h * 3600 + m * 60 + s
        return None
    except Exception as ff_e:
        print(f"Error getting duration using FFmpeg for {file_path}: {ff_e}")
        return None


def find_audio_files(input_path: str | Path) -> list[Path]:
    path_obj = Path(input_path)
    if path_obj.is_file():
        return [path_obj]
    if path_obj.is_dir():
        found = [
            p
            for p in path_obj.rglob("*")
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in AUDIO_EXTENSIONS
        ]
        return sorted(set(found))
    return []


def resolve_inputs(input_arg: str) -> list[Path] | list[str]:
    """Resolve CLI --input value into a list of local Path objects or URL strings."""
    if "," in input_arg and (input_arg.startswith("http://") or input_arg.startswith("https://")):
        items = [x.strip() for x in input_arg.split(",") if x.strip()]
        if not items:
            raise ValueError(f"No valid URLs found in '{input_arg}'.")
        return items

    if input_arg.startswith("http://") or input_arg.startswith("https://"):
        return [input_arg]

    input_path = Path(input_arg)
    if not input_path.exists():
        raise FileNotFoundError(f"Input '{input_arg}' is not a valid file, folder, or URL.")
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        items = find_audio_files(input_path)
        if not items:
            raise FileNotFoundError(f"No audio files found in folder {input_path}")
        return items
    raise ValueError(f"Input path '{input_arg}' is neither a file nor a folder.")


def derive_model_name(
    input_arg: str,
    input_items: list[Path] | list[str],
    explicit_name: str | None = None,
) -> str:
    """Derive a clean output model name from explicit flag, folder/file name, or URL."""
    if explicit_name:
        return explicit_name
    input_path = Path(input_arg)
    if input_path.exists():
        return input_path.stem if input_path.is_file() else input_path.name
    if input_items and isinstance(input_items[0], str):
        url = input_items[0]
        slug = url.split("?")[0].rstrip("/").split("/")[-1]
        return slug or "yt_model"
    return "model"


def prepare_audios(
    input_items: list[Path] | list[str],
    temp_dir: str | Path,
    warning_limit_minutes: int = 50,
    assume_yes: bool = False,
) -> tuple[list[Path], float]:
    """Prepare local audio files or YouTube URLs into mono 44.1kHz WAV/MP3 files."""
    prepared_files: list[Path] = []
    temp_path = Path(temp_dir)
    temp_path.mkdir(parents=True, exist_ok=True)
    total_duration = 0.0

    for idx, item in enumerate(input_items):
        if isinstance(item, str) and (item.startswith("http://") or item.startswith("https://")):
            yt_dir = temp_path / f"yt_{idx}"
            yt_files = download_youtube_audio(item, yt_dir)
            for wav_in in yt_files:
                wav_out = temp_path / f"{idx}_{wav_in.stem}.wav"
                cmd = ["ffmpeg", "-i", str(wav_in), "-vn", "-ac", "1", "-ar", "22050", "-y", str(wav_out)]
                if not run_ffmpeg(cmd):
                    continue
                dur = get_audio_duration(wav_out)
                if dur:
                    total_duration += dur
                prepared_files.append(wav_out)
                wav_in.unlink(missing_ok=True)
        else:
            src = Path(item)
            if src.suffix.lower() == ".wav":
                dst = temp_path / f"{idx}_{src.stem}.wav"
                shutil.copy2(src, dst)
            else:
                dst = temp_path / f"{idx}_{src.stem}.wav"
                cmd = ["ffmpeg", "-i", str(src), "-vn", "-ac", "1", "-ar", "22050", "-y", str(dst)]
                if not run_ffmpeg(cmd):
                    continue
            dur = get_audio_duration(dst)
            if dur:
                total_duration += dur
            prepared_files.append(dst)

    warning_limit_seconds = warning_limit_minutes * 60
    if total_duration > warning_limit_seconds:
        print(f"WARNING: Total audio duration ({total_duration / 60:.2f} min) exceeds {warning_limit_minutes} minutes.")
        if not assume_yes and sys.stdin.isatty():
            response = input("Do you want to continue? [y/N]: ").strip().lower()
            if response not in ("y", "yes"):
                print("Aborting as per user request.")
                sys.exit(1)

    return prepared_files, total_duration


def clear_gpu_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def preprocess_dataset_headless(
    audio_files: list[Path],
    language: str,
    whisper_model_name: str,
    dataset_out_path: str | Path,
) -> tuple[str, str, str]:
    """Run Step 1 via xtts_core.train.DatasetBuilder."""
    from xtts_core.train import DatasetBuilder

    clear_gpu_cache()
    print("\n--- Step 1: Dataset Processing (xtts-core DatasetBuilder) ---")
    print(f"Language: {language} | Whisper: {whisper_model_name} | Output: {dataset_out_path}")

    def _progress(idx: int, total: int, message: str) -> None:
        print(f"  [{idx}/{total}] {message}")

    try:
        builder = DatasetBuilder(whisper_model=whisper_model_name)
        result = builder.build(
            audio_files,
            dataset_out_path,
            language=language,
            progress_callback=_progress,
        )
    except Exception as exc:
        traceback.print_exc()
        return f"Data processing failed: {exc}", "", ""

    clear_gpu_cache()

    if not result.train_csv.is_file() or not result.eval_csv.is_file():
        return "Data processing failed to create metadata CSV files.", "", ""

    if result.total_audio_seconds < 120:
        print(
            f"Warning: Total speech duration ({result.total_audio_seconds:.1f}s) "
            "is below the recommended 120s."
        )

    print(
        f"Dataset ready: {result.total_segments} segments, "
        f"{result.total_audio_seconds:.1f}s total audio."
    )
    return "Dataset Processed Successfully!", str(result.train_csv), str(result.eval_csv)


def train_model_headless(
    language: str,
    train_csv_path: str | Path,
    eval_csv_path: str | Path,
    num_epochs: int,
    batch_size: int | None,
    grad_acumm: int | None,
    output_path_base: str | Path,
    max_audio_length_sec: float | None,
    version: str = "v2.0.2",
    custom_model: str = "",
    vram_profile: str | None = None,
    resume: bool = True,
    learning_rate: float = 5e-6,
) -> tuple[str, str, str, str, str | None, str]:
    """Run Step 2 via xtts_core.train.GPTFineTuner."""
    from xtts_core.config import TrainConfig
    from xtts_core.train import GPTFineTuner

    clear_gpu_cache()
    print("\n--- Step 2: Fine-tuning XTTS GPT (xtts-core GPTFineTuner) ---")

    out_base = Path(output_path_base).resolve()
    overrides: dict[str, object] = {
        "base_version": version,
        "language": language,
        "output_dir": out_base,
        "num_epochs": num_epochs,
        "learning_rate": learning_rate,
        "resume": resume,
        "custom_model_path": Path(custom_model) if custom_model else None,
    }
    if batch_size is not None:
        overrides["batch_size"] = batch_size
    if grad_acumm is not None:
        overrides["grad_accum_steps"] = grad_acumm
    if max_audio_length_sec is not None:
        overrides["max_audio_length_sec"] = float(max_audio_length_sec)

    if vram_profile:
        cfg = TrainConfig.from_vram_profile(vram_profile, **overrides)
    else:
        cfg = TrainConfig(
            batch_size=batch_size if batch_size is not None else 2,
            grad_accum_steps=grad_acumm if grad_acumm is not None else 1,
            max_audio_length_sec=float(max_audio_length_sec if max_audio_length_sec is not None else 11.0),
            **{k: v for k, v in overrides.items() if k not in ("batch_size", "grad_accum_steps", "max_audio_length_sec")},
        )

    def _on_event(event) -> None:
        loss_str = f" loss={event.loss:.4f}" if event.loss is not None else ""
        print(f"  [{event.stage}] {event.message}{loss_str}")

    try:
        tuner = GPTFineTuner(cfg, progress_callback=_on_event)
        res = tuner.train(train_csv_path, eval_csv_path)

        target_model = out_base / "model.pth"
        shutil.copy2(res.best_model_path, target_model)
        for src in (res.config_path, res.vocab_path, res.speakers_path):
            if src.is_file():
                dst = out_base / src.name
                if src.resolve() != dst.resolve():
                    shutil.copy2(src, dst)

        ref_wav = str(res.reference_wav.resolve()) if res.reference_wav and res.reference_wav.is_file() else ""
        return (
            "Model training done!",
            str((out_base / "config.json").resolve()),
            str((out_base / "vocab.json").resolve()),
            str(target_model.resolve()),
            str((out_base / "speakers_xtts.pth").resolve()) if (out_base / "speakers_xtts.pth").is_file() else None,
            ref_wav,
        )
    except Exception as exc:
        traceback.print_exc()
        return f"Model training failed: {exc}", "", "", "", "", ""


def optimize_model_headless(
    model_path: str | Path,
    *,
    model_id: str = "custom",
    base_version: str = "v2.0.2",
    language: str | None = None,
    fp16: bool = False,
) -> tuple[str, str]:
    """Run Step 2.5 via xtts_core.train.export_model (strips optimizer/DVAE + writes manifest)."""
    from xtts_core.train import export_model

    src = Path(model_path)
    print("\n--- Step 2.5: Optimizing Checkpoint (xtts-core export_model) ---")
    if not src.is_file():
        return f"Model file not found: {src}", ""

    try:
        result = export_model(
            src,
            src.parent,
            model_id=model_id,
            base_version=base_version,
            language=language,
            fp16=fp16,
        )
        clear_gpu_cache()
        print(
            f"Optimized ({result.dtype}): stripped {len(result.stripped_keys)} keys, "
            f"{result.original_size_bytes / (1024**2):.1f} MB -> {result.exported_size_bytes / (1024**2):.1f} MB"
        )
        return "Model optimized successfully!", str(result.model_path)
    except Exception as exc:
        traceback.print_exc()
        return f"Model optimization failed: {exc}", ""


def create_reference_wavs(
    original_ref_wav_path: str | Path,
    output_dir: str | Path,
    output_basename: str,
) -> bool:
    print("\n--- Creating Reference WAV Files ---")
    ref_src = Path(original_ref_wav_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not ref_src.is_file():
        found = list(ref_src.parent.glob("*.wav")) if ref_src.parent.is_dir() else []
        if found:
            ref_src = found[0]
        else:
            print(f"Error: Cannot find any reference WAV in {ref_src.parent}.")
            return False

    final_ref = out_dir / f"{output_basename}.wav"
    shutil.copy2(ref_src, final_ref)

    run_ffmpeg(["ffmpeg", "-i", str(final_ref), "-ar", "16000", "-ac", "1", str(out_dir / f"{output_basename}_16000.wav"), "-y"])
    run_ffmpeg(["ffmpeg", "-i", str(final_ref), "-ar", "24000", "-ac", "1", str(out_dir / f"{output_basename}_24000.wav"), "-y"])
    return True


def run_example_tts_headless(
    *,
    model_dir: Path,
    lang: str,
    tts_text: str,
    speaker_audio_file: str | Path,
    output_wav_path: str | Path,
    temperature: float = 0.75,
    length_penalty: float = 1.0,
    repetition_penalty: float = 5.0,
    top_k: int = 50,
    top_p: float = 0.85,
    sentence_split: bool = True,
) -> tuple[str, str | None]:
    """Run Step 3/4 example inference via xtts_core.XttsEngine."""
    from xtts_core import EngineConfig, SynthesisConfig, XttsEngine

    print("\n--- Step 3: Generating Example TTS (xtts-core XttsEngine) ---")
    speaker_path = Path(speaker_audio_file)
    if not speaker_path.is_file():
        return f"Speaker reference audio file not found at {speaker_path}.", None

    ref_24k = speaker_path.parent / f"{speaker_path.stem}_24000.wav"
    speaker_to_use = ref_24k if ref_24k.is_file() else speaker_path

    try:
        engine_cfg = EngineConfig(
            model_dir=model_dir.parent,
            model_version=model_dir.name,
            auto_download=False,
        )
        synth_cfg = SynthesisConfig(
            language=lang,
            temperature=temperature,
            length_penalty=length_penalty,
            repetition_penalty=float(repetition_penalty),
            top_k=top_k,
            top_p=top_p,
            enable_text_splitting=sentence_split,
        )
        with XttsEngine(engine_cfg) as engine:
            engine.synthesize(tts_text, speaker_to_use, synth_cfg, output_path=output_wav_path)
        return "Speech generated successfully!", str(output_wav_path)
    except Exception as exc:
        traceback.print_exc()
        return f"TTS inference failed: {exc}", None


def zip_dataset(dataset_dir: str | Path, output_zip: str | Path) -> Path:
    ds_dir = Path(dataset_dir)
    out_zip = Path(output_zip)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zipf:
        for root, _, files in os.walk(ds_dir):
            for file in sorted(files):
                file_path = Path(root) / file
                zipf.write(str(file_path), str(file_path.relative_to(ds_dir)))
    print(f"Dataset zipped to {out_zip}")
    return out_zip


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Headless XTTS v2 Fine-tuning & Inference CLI (xtts-core[train])"
    )
    parser.add_argument(
        "--input",
        "--input_audio",
        dest="input",
        type=str,
        required=True,
        help="Path to input audio file, folder of audio files, or YouTube URL(s) (comma-separated).",
    )
    parser.add_argument(
        "--output_dir_base",
        type=str,
        default="./xtts_finetuned_models",
        help="Base directory where the output folder for this model will be created.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default=None,
        help="Name for the output folder and reference files (defaults to input filename/folder/YouTube slug).",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="en",
        choices=SUPPORTED_LANGUAGES,
        help="Language of the dataset (ISO 639-1 code).",
    )
    parser.add_argument(
        "--whisper_model",
        type=str,
        default="large-v3",
        help="Whisper model to use for transcription (e.g. large-v3, large-v3-turbo, medium).",
    )
    parser.add_argument(
        "--vram_profile",
        type=str,
        default=None,
        choices=VRAM_PROFILE_CHOICES,
        help="Optional VRAM preset (8gb, 12gb, 24gb) that seeds batch_size/grad_acumm/max_audio_length.",
    )
    parser.add_argument(
        "--epochs",
        "--num_epochs",
        dest="epochs",
        type=int,
        default=10,
        help="Number of training epochs (default: 10).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Batch size for training (defaults to VRAM profile or 2).",
    )
    parser.add_argument(
        "--grad_acumm",
        type=int,
        default=None,
        help="Gradient accumulation steps (defaults to VRAM profile or 1).",
    )
    parser.add_argument(
        "--max_audio_length",
        type=float,
        default=None,
        help="Maximum audio segment length in seconds (defaults to VRAM profile or 11).",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-6,
        help="Optimizer learning rate (default: 5e-6).",
    )
    parser.add_argument(
        "--xtts_base_version",
        type=str,
        default="v2.0.2",
        help="Base XTTS model version to fine-tune from (default: v2.0.2).",
    )
    parser.add_argument(
        "--custom_model",
        type=str,
        default="",
        help="(Optional) Path to a custom .pth base model file.",
    )
    parser.add_argument(
        "--no_resume",
        action="store_true",
        help="Start fresh instead of resuming from the latest checkpoint.",
    )
    parser.add_argument(
        "--no_optimize",
        action="store_true",
        help="Skip stripping optimizer/DVAE weights from model.pth.",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Export optimized model weights in fp16.",
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Skip interactive confirmation prompts (e.g. >50 min audio warning).",
    )
    parser.add_argument(
        "--example_text",
        type=str,
        default="This is an example sentence generated by the fine tuned model.",
        help="Text to use for generating the example output WAV.",
    )
    parser.add_argument("--temperature", type=float, default=0.75, help="TTS inference temperature.")
    parser.add_argument("--length_penalty", type=float, default=1.0, help="TTS inference length penalty.")
    parser.add_argument("--repetition_penalty", type=float, default=5.0, help="TTS inference repetition penalty.")
    parser.add_argument("--top_k", type=int, default=50, help="TTS inference top K.")
    parser.add_argument("--top_p", type=float, default=0.85, help="TTS inference top P.")
    parser.add_argument("--no_sentence_split", action="store_true", help="Disable sentence splitting during TTS inference.")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        input_items = resolve_inputs(args.input)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}")
        sys.exit(1)

    output_name = derive_model_name(args.input, input_items, explicit_name=args.model_name)
    output_dir = Path(args.output_dir_base) / output_name
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Starting Headless XTTS v2 Training Pipeline (xtts-core[train])")
    print(f"Input: {args.input}")
    print(f"Output Name: {output_name}")
    print(f"Output Directory: {output_dir}")
    print("-------------------------------------------")

    with tempfile.TemporaryDirectory() as temp_dir:
        prepared_files, total_dur = prepare_audios(
            input_items,
            temp_dir,
            warning_limit_minutes=50,
            assume_yes=args.yes,
        )
        if not prepared_files:
            print("Error: No valid audio files were prepared.")
            sys.exit(1)
        print(f"Prepared {len(prepared_files)} audio files; total duration: {total_dur / 60:.2f} min.")

        dataset_dir = output_dir / "dataset"
        status, train_csv_path, eval_csv_path = preprocess_dataset_headless(
            audio_files=prepared_files,
            language=args.lang,
            whisper_model_name=args.whisper_model,
            dataset_out_path=dataset_dir.resolve(),
        )
        if "failed" in status.lower() or "error" in status.lower() or not train_csv_path or not eval_csv_path:
            print(f"Error during data processing: {status}")
            sys.exit(1)

        status, config_path, vocab_path, model_path, speaker_xtts_path, original_speaker_wav = train_model_headless(
            language=args.lang,
            train_csv_path=Path(train_csv_path).resolve(),
            eval_csv_path=Path(eval_csv_path).resolve(),
            num_epochs=args.epochs,
            batch_size=args.batch_size,
            grad_acumm=args.grad_acumm,
            output_path_base=output_dir.resolve(),
            max_audio_length_sec=args.max_audio_length,
            version=args.xtts_base_version,
            custom_model=args.custom_model,
            vram_profile=args.vram_profile,
            resume=not args.no_resume,
            learning_rate=args.learning_rate,
        )
        if "failed" in status.lower() or "error" in status.lower() or not model_path:
            print(f"Error during training: {status}")
            sys.exit(1)

        if not args.no_optimize:
            opt_status, opt_model_path = optimize_model_headless(
                model_path,
                model_id=output_name,
                base_version=args.xtts_base_version,
                language=args.lang,
                fp16=args.fp16,
            )
            if "failed" in opt_status.lower() or not opt_model_path:
                print(f"Error during optimization: {opt_status}")
                sys.exit(1)

        if original_speaker_wav:
            create_reference_wavs(Path(original_speaker_wav).resolve(), output_dir.resolve(), output_name)

        final_reference_wav = output_dir / f"{output_name}.wav"
        example_output_wav_path = output_dir / f"{output_name}_generated_example.wav"
        if final_reference_wav.is_file():
            status, _ = run_example_tts_headless(
                model_dir=output_dir.resolve(),
                lang=args.lang,
                tts_text=args.example_text,
                speaker_audio_file=final_reference_wav.resolve(),
                output_wav_path=example_output_wav_path.resolve(),
                temperature=args.temperature,
                length_penalty=args.length_penalty,
                repetition_penalty=args.repetition_penalty,
                top_k=args.top_k,
                top_p=args.top_p,
                sentence_split=not args.no_sentence_split,
            )
            if "failed" in status.lower() or "error" in status.lower():
                print(f"Warning: Example TTS failed: {status}")

        zip_dataset(dataset_dir, output_dir / "dataset.zip")
        shutil.rmtree(dataset_dir, ignore_errors=True)
        shutil.rmtree(output_dir / "run", ignore_errors=True)
        shutil.rmtree(output_dir / "ready", ignore_errors=True)

    final_output_dir = output_dir.resolve()
    print("\n-------------------------------------------")
    print("Headless XTTS v2 pipeline finished!")
    print(f"Output directory: {final_output_dir}")
    print(f"  - Final model : {final_output_dir / 'model.pth'}")
    print(f"  - Manifest    : {final_output_dir / 'manifest.json'}")
    print(f"  - Config      : {final_output_dir / 'config.json'}")
    print(f"  - Vocab       : {final_output_dir / 'vocab.json'}")
    print(f"  - Reference   : {final_output_dir / (output_name + '.wav')}")
    print(f"  - Example WAV : {final_output_dir / (output_name + '_generated_example.wav')}")
    print(f"  - Dataset ZIP : {final_output_dir / 'dataset.zip'}")
    print("-------------------------------------------")


if __name__ == "__main__":
    main()
