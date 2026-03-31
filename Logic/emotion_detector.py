"""
Logic/emotion_detector.py
─────────────────────────
Детектор эмоциональной окраски текстовых сегментов.

Работает в двух режимах:
1. RULE-BASED (всегда доступен) — словари ключевых слов + пунктуация
2. TRANSFORMER (если доступен transformers) — russian sentiment model

Для каждого сегмента возвращает:
    {
        "emotion":     str,   # neutral | happy | sad | angry | fearful | surprised | whisper
        "confidence":  float, # 0.0 – 1.0
        "method":      str,   # "rules" | "transformer"
    }
"""

from __future__ import annotations
import re
from typing import Dict

# ─── Словари для rule-based детектора ────────────────────────────────────────

_HAPPY_WORDS = {
    "радость", "счастье", "смех", "улыбка", "весело", "ура", "прекрасно",
    "замечательно", "отлично", "здорово", "чудесно", "восторг", "ликование",
    "ха-ха", "хохот", "рада", "рад", "любовь", "люблю", "восхитительно",
    "блестяще", "ура!", "великолепно", "торжество",
}

_SAD_WORDS = {
    "грусть", "печаль", "слёзы", "плакал", "плакала", "горе", "скорбь",
    "тоска", "уныние", "депрессия", "страдание", "мучение", "боль",
    "рыдать", "рыдал", "рыдала", "несчастный", "горький", "потеря",
    "утрата", "траур", "прощай", "прощайте", "умер", "умерла", "погиб",
}

_ANGRY_WORDS = {
    "злость", "ярость", "гнев", "бешенство", "ненависть", "ненавижу",
    "проклятый", "ублюдок", "идиот", "негодяй", "предатель", "подлец",
    "мерзавец", "дурак", "заткнись", "убью", "уничтожу", "ненавижу",
    "злой", "злая", "взбешён", "взбешена", "орал", "орала", "кричал",
}

_FEARFUL_WORDS = {
    "страх", "ужас", "паника", "кошмар", "жуткий", "страшно", "боюсь",
    "испугался", "испугалась", "дрожал", "дрожала", "трепет", "тревога",
    "опасность", "угроза", "бежать", "спасайся", "помогите", "спасите",
    "монстр", "призрак", "тьма",
}

_SURPRISED_WORDS = {
    "удивление", "изумление", "невероятно", "невозможно", "потрясающе",
    "неужели", "правда", "серьёзно", "шутишь", "не может быть", "вот это",
    "ого", "ого!", "боже мой", "господи", "поразительно", "ошеломляющий",
}

_WHISPER_PATTERNS = [
    r"прошептал[а]?",
    r"шёпотом",
    r"тихо сказал[а]?",
    r"едва слышно",
    r"вполголоса",
    r"тихим голосом",
]

_COMPILED_WHISPER = [re.compile(p, re.IGNORECASE) for p in _WHISPER_PATTERNS]

# Пунктуационные маркеры
_EXCLAMATION_RE = re.compile(r"!{1,}")
_QUESTION_RE    = re.compile(r"\?{1,}")
_ELLIPSIS_RE    = re.compile(r"\.{3,}|…")
_CAPS_RE        = re.compile(r"\b[А-ЯЁA-Z]{3,}\b")


def _rule_based(text: str) -> Dict:
    """Детектор на основе словарей и пунктуации."""
    lower = text.lower()
    words = set(re.findall(r"[а-яёa-z]+", lower))

    # Подсчёт совпадений
    scores: Dict[str, float] = {
        "happy":     len(words & _HAPPY_WORDS),
        "sad":       len(words & _SAD_WORDS),
        "angry":     len(words & _ANGRY_WORDS),
        "fearful":   len(words & _FEARFUL_WORDS),
        "surprised": len(words & _SURPRISED_WORDS),
    }

    # Пунктуация
    excl  = len(_EXCLAMATION_RE.findall(text))
    quest = len(_QUESTION_RE.findall(text))
    elps  = len(_ELLIPSIS_RE.findall(text))
    caps  = len(_CAPS_RE.findall(text))

    scores["angry"]     += excl * 0.5 + caps * 0.8
    scores["surprised"] += quest * 0.4 + excl * 0.3
    scores["sad"]       += elps * 0.4
    scores["happy"]     += excl * 0.2

    # Шёпот
    for pat in _COMPILED_WHISPER:
        if pat.search(text):
            return {"emotion": "whisper", "confidence": 0.85, "method": "rules"}

    best_emotion = max(scores, key=lambda k: scores[k])
    best_score   = scores[best_emotion]

    if best_score < 0.5:
        return {"emotion": "neutral", "confidence": 0.90, "method": "rules"}

    max_possible = max(best_score, 1)
    confidence   = min(0.5 + best_score / (max_possible * 2), 0.95)
    return {"emotion": best_emotion, "confidence": round(confidence, 2), "method": "rules"}


# ─── Transformer детектор (опционально) ─────────────────────────────────────

_transformer_model = None

def _load_transformer():
    """Ленивая загрузка модели sentiment analysis для русского языка."""
    global _transformer_model
    if _transformer_model is not None:
        return _transformer_model
    try:
        from transformers import pipeline
        # blanchefort/rubert-base-cased-sentiment — лёгкая, хорошо работает с русским
        _transformer_model = pipeline(
            "text-classification",
            model="blanchefort/rubert-base-cased-sentiment",
            truncation=True,
            max_length=512,
        )
        print("[EMOTION] Transformer модель загружена")
    except Exception as e:
        print(f"[EMOTION] Transformer недоступен: {e}")
        _transformer_model = None
    return _transformer_model


_TRANSFORMER_LABEL_MAP = {
    "POSITIVE": "happy",
    "NEGATIVE": "sad",
    "NEUTRAL":  "neutral",
}


def _transformer_based(text: str) -> Dict:
    """Детектор на основе transformer sentiment model."""
    model = _load_transformer()
    if model is None:
        return _rule_based(text)
    try:
        result    = model(text[:512])[0]
        label     = result["label"].upper()
        score     = result["score"]
        base_emotion = _TRANSFORMER_LABEL_MAP.get(label, "neutral")

        # Уточняем через rule-based для специфичных эмоций (злость, страх и т.д.)
        rule_result = _rule_based(text)
        if rule_result["emotion"] not in ("neutral",) and rule_result["confidence"] > 0.65:
            return {**rule_result, "method": "transformer+rules"}

        return {"emotion": base_emotion, "confidence": round(score, 2), "method": "transformer"}
    except Exception as e:
        print(f"[EMOTION] Ошибка transformer: {e}")
        return _rule_based(text)


# ─── Публичный API ────────────────────────────────────────────────────────────

def detect_emotion(text: str, use_transformer: bool = False) -> Dict:
    """
    Определяет эмоциональную окраску текстового сегмента.

    Args:
        text:            Текст сегмента
        use_transformer: Использовать transformer модель (медленнее, точнее)

    Returns:
        {"emotion": str, "confidence": float, "method": str}
    """
    if not text or not text.strip():
        return {"emotion": "neutral", "confidence": 1.0, "method": "rules"}

    if use_transformer:
        return _transformer_based(text)
    return _rule_based(text)


def batch_detect_emotions(segments: list[str], use_transformer: bool = False) -> list[Dict]:
    """Массовое определение эмоций для списка сегментов."""
    return [detect_emotion(s, use_transformer) for s in segments]


EMOTION_EMOJI = {
    "neutral":   "😐",
    "happy":     "😄",
    "sad":       "😢",
    "angry":     "😠",
    "fearful":   "😨",
    "surprised": "😲",
    "whisper":   "🤫",
}

EMOTION_RU = {
    "neutral":   "Нейтрально",
    "happy":     "Радость",
    "sad":       "Грусть",
    "angry":     "Злость",
    "fearful":   "Страх",
    "surprised": "Удивление",
    "whisper":   "Шёпот",
}
