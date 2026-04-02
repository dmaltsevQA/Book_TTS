"""
Logic/config.py — Конфигурация TTS-проекта
"""
import os

BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIO_DIR     = os.path.join(BASE_DIR, "audio_output")
UPLOAD_DIR    = os.path.join(BASE_DIR, "uploads")
VOICE_DIR     = os.path.join(BASE_DIR, "voice_samples")
MODELS_DIR    = os.path.join(BASE_DIR, "models")

for d in (AUDIO_DIR, UPLOAD_DIR, VOICE_DIR, MODELS_DIR):
    os.makedirs(d, exist_ok=True)

# XTTS v2
XTTS_MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
DEFAULT_LANGUAGE = "ru"
DEFAULT_SPEAKER_WAV = None   # путь к WAV-образцу голоса (опционально)

# Обработка текста
MAX_SEGMENT_CHARS  = 250    # максимум символов в одном TTS-сегменте
SENTENCE_PAUSE_MS  = 600    # пауза между предложениями (мс)
PARAGRAPH_PAUSE_MS = 1200   # пауза между абзацами (мс)

# Эмоции — параметры XTTS speed (скорость речи)
# XTTS v2 управляет выразительностью через speed + сам speaker WAV
EMOTION_SPEED = {
    "neutral":   1.00,
    "happy":     1.08,
    "sad":       0.88,
    "angry":     1.12,
    "fearful":   1.05,
    "surprised": 1.10,
    "whisper":   0.80,
}

# Доступность библиотек
TTS_AVAILABLE = False
try:
    from TTS.api import TTS   # noqa: F401
    TTS_AVAILABLE = True
except ImportError:
    pass

PYDUB_AVAILABLE = False
try:
    from pydub import AudioSegment   # noqa: F401
    PYDUB_AVAILABLE = True
except ImportError:
    pass

NLTK_AVAILABLE = False
try:
    import nltk   # noqa: F401
    NLTK_AVAILABLE = True
except ImportError:
    pass

FFMPEG_AVAILABLE = False
try:
    import subprocess
    subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
    FFMPEG_AVAILABLE = True
except (FileNotFoundError, subprocess.CalledProcessError):
    pass
