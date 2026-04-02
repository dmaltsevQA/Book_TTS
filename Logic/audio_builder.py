"""
Logic/audio_builder.py
───────────────────────
Сборка финального аудиофайла из сегментов с паузами.

Функции:
- Синтез всех сегментов по очереди (с колбэком прогресса)
- Вставка пауз между сегментами (silence)
- Сборка единого WAV / MP3-файла
- Сохранение по главам
"""

from __future__ import annotations

import os
import time
import tempfile
from typing import List, Dict, Optional, Callable

import numpy as np

from .config import (
    AUDIO_DIR, SENTENCE_PAUSE_MS, PARAGRAPH_PAUSE_MS,
    PYDUB_AVAILABLE, FFMPEG_AVAILABLE, DEFAULT_LANGUAGE,
)
from .tts_engine import synthesize_to_array, get_sample_rate, is_model_loaded
from .emotion_detector import detect_emotion


# ─── Пауза (тишина) ──────────────────────────────────────────────────────────

def _make_silence(duration_ms: int, sample_rate: int) -> np.ndarray:
    """Создаёт массив нулей заданной длительности (тишина)."""
    n_samples = int(sample_rate * duration_ms / 1000)
    return np.zeros(n_samples, dtype=np.float32)


# ─── Синтез с обогащением эмоциями ────────────────────────────────────────────

def synthesize_segments(
    segments:         List[Dict],
    speaker_wav:      Optional[str] = None,
    language:         str = DEFAULT_LANGUAGE,
    use_transformer:  bool = False,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    stop_flag:        Optional[Callable[[], bool]] = None,
) -> List[Dict]:
    """
    Синтезирует все сегменты и возвращает их дополненными:
    - emotion   — определённая эмоция
    - audio     — np.ndarray с аудио (или None при ошибке)
    - duration  — длительность в секундах

    Args:
        segments:          список сегментов из text_processor.build_segments()
        speaker_wav:       путь к WAV-образцу голоса
        language:          код языка
        use_transformer:   использовать transformer для детекции эмоций
        progress_callback: callback(current, total, text) для обновления UI
        stop_flag:         callable() → bool, возвращает True для остановки

    Returns:
        Тот же список сегментов, дополненный полями audio и emotion.
    """
    if not is_model_loaded():
        raise RuntimeError("TTS модель не загружена. Вызовите tts_engine.load_model() сначала.")

    total   = len(segments)
    sr      = get_sample_rate()

    for i, seg in enumerate(segments):
        if stop_flag and stop_flag():
            print("[AUDIO] Синтез остановлен пользователем")
            break

        text = seg["text"]

        # Определяем эмоцию
        emotion_result = detect_emotion(text, use_transformer=use_transformer)
        seg["emotion"] = emotion_result["emotion"]
        seg["emotion_confidence"] = emotion_result["confidence"]
        seg["emotion_method"]     = emotion_result["method"]

        # Синтезируем
        if progress_callback:
            progress_callback(i + 1, total, text[:60])

        audio = synthesize_to_array(
            text=text,
            speaker_wav=speaker_wav,
            language=language,
            emotion=seg["emotion"],
        )

        seg["audio"]    = audio
        seg["duration"] = len(audio) / sr if audio is not None else 0.0
        seg["sample_rate"] = sr

    return segments


# ─── Сборка единого аудио ────────────────────────────────────────────────────

def build_audio(
    segments: List[Dict],
    sentence_pause_ms:  int = SENTENCE_PAUSE_MS,
    paragraph_pause_ms: int = PARAGRAPH_PAUSE_MS,
) -> tuple[np.ndarray, int]:
    """
    Склеивает все сегменты в единый аудиомассив с паузами.

    Returns:
        (audio_array, sample_rate)
    """
    parts: List[np.ndarray] = []
    sr = None

    for seg in segments:
        audio = seg.get("audio")
        if audio is None or len(audio) == 0:
            continue

        if sr is None:
            sr = seg.get("sample_rate", 22050)

        parts.append(audio)

        # Пауза после сегмента
        pause_ms = (
            paragraph_pause_ms
            if seg.get("pause_after") == "paragraph"
            else sentence_pause_ms
        )
        parts.append(_make_silence(pause_ms, sr))

    if not parts:
        return np.array([], dtype=np.float32), sr or 22050

    combined = np.concatenate(parts)
    return combined, sr


# ─── Сохранение ──────────────────────────────────────────────────────────────

def save_wav(audio: np.ndarray, sample_rate: int, path: str) -> bool:
    """Сохраняет аудиомассив в WAV-файл."""
    try:
        import soundfile as sf
        sf.write(path, audio, sample_rate)
        print(f"[AUDIO] WAV сохранён: {path} ({len(audio)/sample_rate:.1f}с)")
        return True
    except ImportError:
        # Fallback: scipy
        try:
            from scipy.io import wavfile
            audio_int16 = (audio * 32767).astype(np.int16)
            wavfile.write(path, sample_rate, audio_int16)
            print(f"[AUDIO] WAV сохранён (scipy): {path}")
            return True
        except Exception as e:
            print(f"[AUDIO] Ошибка сохранения WAV: {e}")
            return False
    except Exception as e:
        print(f"[AUDIO] Ошибка сохранения WAV: {e}")
        return False


def save_mp3(audio: np.ndarray, sample_rate: int, path: str, bitrate: str = "192k") -> bool:
    """Конвертирует WAV → MP3 через pydub (требует ffmpeg)."""
    if not PYDUB_AVAILABLE:
        print("[AUDIO] pydub недоступен. pip install pydub")
        return False
    if not FFMPEG_AVAILABLE:
        print("[AUDIO] ffmpeg недоступен. Установите: https://ffmpeg.org/download.html")
        return False
    try:
        from pydub import AudioSegment
        audio_int16 = (audio * 32767).astype(np.int16)
        pydub_audio = AudioSegment(
            audio_int16.tobytes(),
            frame_rate=sample_rate,
            sample_width=2,
            channels=1,
        )
        pydub_audio.export(path, format="mp3", bitrate=bitrate)
        print(f"[AUDIO] MP3 сохранён: {path} ({len(audio)/sample_rate:.1f}с)")
        return True
    except Exception as e:
        print(f"[AUDIO] Ошибка конвертации MP3: {e}")
        return False


def generate_chapter_audio(
    segments:          List[Dict],
    chapter_num:       int,
    chapter_title:     str = "",
    export_format:     str = "wav",
    speaker_wav:       Optional[str] = None,
    language:          str = DEFAULT_LANGUAGE,
    use_transformer:   bool = False,
    sentence_pause_ms: int = SENTENCE_PAUSE_MS,
    paragraph_pause_ms: int = PARAGRAPH_PAUSE_MS,
    progress_callback: Optional[Callable] = None,
    stop_flag:         Optional[Callable] = None,
) -> Optional[str]:
    """
    Полный пайплайн: синтез + сборка + сохранение для одной главы.

    Returns:
        Путь к сохранённому файлу или None при ошибке.
    """
    # Синтез сегментов
    segments = synthesize_segments(
        segments=segments,
        speaker_wav=speaker_wav,
        language=language,
        use_transformer=use_transformer,
        progress_callback=progress_callback,
        stop_flag=stop_flag,
    )

    # Сборка
    audio, sr = build_audio(segments, sentence_pause_ms, paragraph_pause_ms)
    if len(audio) == 0:
        print("[AUDIO] Пустой аудиомассив после сборки")
        return None

    # Имя файла
    safe_title = "".join(c for c in chapter_title if c.isalnum() or c in " _-")[:40].strip()
    base_name  = f"chapter_{chapter_num:03d}"
    if safe_title:
        base_name += f"_{safe_title}"
    filename   = f"{base_name}.{export_format}"
    out_path   = os.path.join(AUDIO_DIR, filename)

    # Сохранение
    if export_format == "mp3":
        ok = save_mp3(audio, sr, out_path)
    else:
        ok = save_wav(audio, sr, out_path)

    return out_path if ok else None


def get_audio_duration(segments: List[Dict]) -> float:
    """Суммарная длительность всех синтезированных сегментов в секундах."""
    return sum(seg.get("duration", 0.0) for seg in segments)
