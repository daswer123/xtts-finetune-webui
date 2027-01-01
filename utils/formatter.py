import os
from glob import glob

import pandas
import torch
import torchaudio
from tqdm import tqdm

from TTS.tts.layers.xtts.tokenizer import multilingual_cleaners

torch.set_num_threads(min(16, os.cpu_count() or 1))

audio_types = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus")


def find_latest_best_model(folder_path):
    search_path = os.path.join(folder_path, "**", "best_model.pth")
    files = glob(search_path, recursive=True)
    return max(files, key=os.path.getctime, default=None)


def list_audios(basePath, contains=None):
    return list_files(basePath, validExts=audio_types, contains=contains)


def list_files(basePath, validExts=None, contains=None):
    for rootDir, _, filenames in os.walk(basePath):
        for filename in sorted(filenames):
            if contains is not None and filename.find(contains) == -1:
                continue

            dot_idx = filename.rfind(".")
            ext = filename[dot_idx:].lower() if dot_idx != -1 else ""

            if validExts is None or ext.endswith(validExts):
                yield os.path.join(rootDir, filename)


def _get_audio_duration_seconds(audio_path):
    """Best-effort audio duration lookup without decoding the full waveform."""
    try:
        info = torchaudio.info(audio_path)
        if info.sample_rate > 0:
            return info.num_frames / info.sample_rate
    except Exception:
        pass
    try:
        wav, sr = torchaudio.load(audio_path)
        if sr > 0:
            return wav.size(-1) / sr
    except Exception:
        pass
    return 0.0


def format_audio_list(
    audio_files,
    asr_model,
    target_language="en",
    out_path=None,
    buffer=0.2,
    eval_percentage=0.15,
    speaker_name="coqui",
    gradio_progress=None,
):
    audio_total_size = 0.0
    os.makedirs(out_path, exist_ok=True)

    lang_file_path = os.path.join(out_path, "lang.txt")
    current_language = None
    if os.path.exists(lang_file_path):
        with open(lang_file_path, "r", encoding="utf-8") as existing_lang_file:
            current_language = existing_lang_file.read().strip()

    if current_language != target_language:
        with open(lang_file_path, "w", encoding="utf-8") as lang_file:
            lang_file.write(target_language + "\n")
        print("Warning, existing language does not match target language. Updated lang.txt with target language.")
    else:
        print("Existing language matches target language")

    train_metadata_path = os.path.join(out_path, "metadata_train.csv")
    eval_metadata_path = os.path.join(out_path, "metadata_eval.csv")

    existing_metadata = {"train": None, "eval": None}
    if os.path.exists(train_metadata_path):
        existing_metadata["train"] = pandas.read_csv(train_metadata_path, sep="|")
        print("Existing training metadata found and loaded.")

    if os.path.exists(eval_metadata_path):
        existing_metadata["eval"] = pandas.read_csv(eval_metadata_path, sep="|")
        print("Existing evaluation metadata found and loaded.")

    if gradio_progress is not None:
        tqdm_object = gradio_progress.tqdm(audio_files, desc="Formatting...")
    else:
        tqdm_object = tqdm(audio_files)

    new_rows = {"audio_file": [], "text": [], "speaker_name": []}

    for raw_audio_path in tqdm_object:
        audio_path = str(getattr(raw_audio_path, "name", raw_audio_path))
        audio_file_name_without_ext, _ = os.path.splitext(os.path.basename(audio_path))
        prefix_check = f"wavs/{audio_file_name_without_ext}_"

        skip_processing = False
        for key in ("train", "eval"):
            if existing_metadata[key] is not None and not existing_metadata[key].empty:
                mask = existing_metadata[key]["audio_file"].astype(str).str.startswith(prefix_check)
                if mask.any():
                    print(f"Segments from {audio_file_name_without_ext} have been previously processed; skipping...")
                    skip_processing = True
                    break

        if skip_processing:
            audio_total_size += _get_audio_duration_seconds(audio_path)
            continue

        wav, sr = torchaudio.load(audio_path)
        if wav.size(0) != 1:
            wav = torch.mean(wav, dim=0, keepdim=True)

        wav = wav.squeeze()
        audio_total_size += wav.size(-1) / sr

        segments, _ = asr_model.transcribe(audio_path, vad_filter=True, word_timestamps=True, language=target_language)
        segments = list(segments)
        i = 0
        sentence = ""
        sentence_start = None
        first_word = True
        words_list = []
        for segment in segments:
            if getattr(segment, "words", None):
                words_list.extend(list(segment.words))

        for word_idx, word in enumerate(words_list):
            if first_word:
                sentence_start = word.start
                if word_idx == 0:
                    sentence_start = max(sentence_start - buffer, 0)
                else:
                    previous_word_end = words_list[word_idx - 1].end
                    sentence_start = max(sentence_start - buffer, (previous_word_end + sentence_start) / 2)

                sentence = word.word
                first_word = False
            else:
                sentence += word.word

            is_last_word = word_idx == len(words_list) - 1
            ends_sentence = bool(word.word) and word.word[-1] in ("!", "。", ".", "?")

            if ends_sentence or is_last_word:
                cleaned = sentence.strip()
                cleaned = multilingual_cleaners(cleaned, target_language)
                if not cleaned:
                    first_word = True
                    sentence = ""
                    continue

                audio_file_name, _ = os.path.splitext(os.path.basename(audio_path))
                audio_file = f"wavs/{audio_file_name}_{str(i).zfill(8)}.wav"

                if word_idx + 1 < len(words_list):
                    next_word_start = words_list[word_idx + 1].start
                else:
                    next_word_start = (wav.shape[0] - 1) / sr

                word_end = min((word.end + next_word_start) / 2, word.end + buffer)

                absolute_path = os.path.join(out_path, audio_file)
                os.makedirs(os.path.dirname(absolute_path), exist_ok=True)
                i += 1
                first_word = True
                sentence = ""

                audio = wav[int(sr * sentence_start) : int(sr * word_end)].unsqueeze(0)
                if audio.size(-1) >= sr / 3:
                    torchaudio.save(absolute_path, audio, sr)
                else:
                    continue

                new_rows["audio_file"].append(audio_file)
                new_rows["text"].append(cleaned)
                new_rows["speaker_name"].append(speaker_name)

    existing_parts = [
        df for df in (existing_metadata["train"], existing_metadata["eval"]) if df is not None and not df.empty
    ]
    new_data_df = pandas.DataFrame(new_rows, columns=["audio_file", "text", "speaker_name"])
    if not new_data_df.empty:
        existing_parts.append(new_data_df)

    if not existing_parts:
        return train_metadata_path, eval_metadata_path, audio_total_size

    combined_df = pandas.concat(existing_parts, ignore_index=True).drop_duplicates(subset=["audio_file"]).reset_index(drop=True)
    combined_df_shuffled = combined_df.sample(frac=1).reset_index(drop=True)
    num_val_samples = int(len(combined_df_shuffled) * eval_percentage)
    if len(combined_df_shuffled) > 1 and num_val_samples == 0 and eval_percentage > 0:
        num_val_samples = 1

    final_eval_set = combined_df_shuffled[:num_val_samples]
    final_training_set = combined_df_shuffled[num_val_samples:]

    final_training_set.sort_values("audio_file").to_csv(train_metadata_path, sep="|", index=False)
    final_eval_set.sort_values("audio_file").to_csv(eval_metadata_path, sep="|", index=False)

    return train_metadata_path, eval_metadata_path, audio_total_size
