"""
Logic/tts_engine.py
────────────────────
Обёртка над XTTS v2 (Coqui TTS) с поддержкой:
- Русского языка
- Клонирования голоса по WAV-образцу
- Управления скоростью речи для эмоциональной окраски
- Потокового синтеза по одному сегменту
"""

from __future__ import annotations

import os
import tempfile
import time
from typing import Optional

import numpy as np

from .config import (
    XTTS_MODEL_NAME, DEFAULT_LANGUAGE, EMOTION_SPEED,
    AUDIO_DIR, TTS_AVAILABLE,
)

# ─── Глобальный экземпляр модели (lazy load) ─────────────────────────────────

_tts_model = None


def load_model(progress_callback=None) -> bool:
    """
    Загружает XTTS v2 модель (первый запуск — скачивает ~1.8 ГБ).
    Возвращает True если успешно.
    """
    global _tts_model
    if _tts_model is not None:
        return True
    if not TTS_AVAILABLE:
        print("[TTS] Coqui TTS не установлен. pip install TTS")
        return False
    try:
        from TTS.api import TTS
        import torch
        use_gpu = torch.cuda.is_available()
        print(f"[TTS] Загрузка XTTS v2... GPU={use_gpu}")
        if progress_callback:
            progress_callback("⏳ Загрузка XTTS v2 (~1.8 ГБ)...")
        _tts_model = TTS(XTTS_MODEL_NAME, gpu=use_gpu)
        print("[TTS] Модель загружена успешно")
        return True
    except Exception as e:
        print(f"[TTS] Ошибка загрузки модели: {e}")
        _tts_model = None
        return False


def is_model_loaded() -> bool:
    return _tts_model is not None


def unload_model() -> None:
    global _tts_model
    _tts_model = None
    import gc
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    print("[TTS] Модель выгружена")


# ─── Синтез речи ─────────────────────────────────────────────────────────────

def synthesize_segment(
    text:        str,
    output_path: str,
    speaker_wav: Optional[str] = None,
    language:    str = DEFAULT_LANGUAGE,
    emotion:     str = "neutral",
    speed:       Optional[float] = None,
) -> bool:
    """
    Синтезирует один текстовый сегмент → WAV-файл.

    Args:
        text:        Текст для озвучки
        output_path: Путь для сохранения WAV
        speaker_wav: Путь к образцу голоса для клонирования
        language:    Код языка ('ru', 'en' и т.д.)
        emotion:     Название эмоции (влияет на speed)
        speed:       Явное значение скорости (переопределяет emotion)

    Returns:
        True если успешно
    """
    if _tts_model is None:
        print("[TTS] Модель не загружена. Вызовите load_model() сначала.")
        return False

    if not text or not text.strip():
        return False

    # Определяем скорость по эмоции
    if speed is None:
        speed = EMOTION_SPEED.get(emotion, 1.0)

    try:
        kwargs = dict(
            text=text,
            file_path=output_path,
            language=language,
            speed=speed,
        )

        # Клонирование голоса: speaker_wav обязателен для XTTS v2
        if speaker_wav and os.path.exists(speaker_wav):
            kwargs["speaker_wav"] = speaker_wav
        else:
            # Используем встроенный голос по умолчанию (если есть)
            # XTTS v2 без speaker_wav работает только с определёнными конфигурациями
            # Попытаемся использовать первый доступный голос
            try:
                speakers = _tts_model.speakers
                if speakers:
                    kwargs["speaker"] = speakers[0]
            except Exception:
                pass

        _tts_model.tts_to_file(**kwargs)
        print(f"[TTS] Синтез: '{text[:40]}…' → {os.path.basename(output_path)}")
        return True

    except Exception as e:
        print(f"[TTS] Ошибка синтеза: {e}")
        return False


def synthesize_to_array(
    text:        str,
    speaker_wav: Optional[str] = None,
    language:    str = DEFAULT_LANGUAGE,
    emotion:     str = "neutral",
    speed:       Optional[float] = None,
) -> Optional[np.ndarray]:
    """
    Синтезирует текст → numpy массив сэмплов (для потоковой обработки).
    Возвращает None при ошибке.
    """
    if _tts_model is None:
        return None

    speed = speed or EMOTION_SPEED.get(emotion, 1.0)

    try:
        kwargs = dict(text=text, language=language, speed=speed)
        if speaker_wav and os.path.exists(speaker_wav):
            kwargs["speaker_wav"] = speaker_wav
        else:
            try:
                speakers = _tts_model.speakers
                if speakers:
                    kwargs["speaker"] = speakers[0]
            except Exception:
                pass

        wav = _tts_model.tts(**kwargs)
        return np.array(wav, dtype=np.float32)
    except Exception as e:
        print(f"[TTS] Ошибка синтеза в массив: {e}")
        return None


def get_sample_rate() -> int:
    """Возвращает частоту дискретизации модели."""
    if _tts_model is None:
        return 22050
    try:
        return _tts_model.synthesizer.output_sample_rate
    except Exception:
        return 24000


def list_available_speakers() -> list:
    """Список встроенных голосов (если модель поддерживает)."""
    if _tts_model is None:
        return []
    try:
        return _tts_model.speakers or []
    except Exception:
        return []


def validate_speaker_wav(path: str) -> tuple:
    """
    Проверяет пригодность WAV-файла для клонирования голоса.
    Возвращает (ok: bool, message: str).
    """
    if not path or not os.path.exists(path):
        return False, "Файл не найден"
    try:
        import soundfile as sf
        data, sr = sf.read(path)
        duration = len(data) / sr
        if duration < 3:
            return False, f"Слишком короткий ({duration:.1f}с). Нужно минимум 3 секунды."
        if duration > 30:
            return False, f"Слишком длинный ({duration:.1f}с). Рекомендуется до 30 секунд."
        if sr < 16000:
            return False, f"Низкая частота дискретизации ({sr} Гц). Нужно минимум 16000 Гц."
        return True, f"✅ Голосовой образец: {duration:.1f}с, {sr} Гц"
    except ImportError:
        # soundfile недоступен — просто проверяем расширение
        if path.lower().endswith(".wav"):
            return True, "✅ WAV файл принят (без проверки длины)"
        return False, "Поддерживаются только WAV файлы"
    except Exception as e:
        return False, f"Ошибка чтения файла: {e}"
