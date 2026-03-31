"""
Logic/text_processor.py
────────────────────────
Обработка текста книги: чтение, очистка, разбивка на сегменты для TTS.

Поддерживает:
- TXT (UTF-8)
- DOCX (если python-docx установлен)

Сегмент — минимальная единица для синтеза речи (1-3 предложения).
К каждому сегменту автоматически определяется тип паузы и контекст.
"""

from __future__ import annotations

import re
import os
from typing import List, Dict, Optional

from .config import MAX_SEGMENT_CHARS

# ─── Загрузка текста ──────────────────────────────────────────────────────────

def load_text_file(path: str) -> str:
    """Загружает TXT-файл с автоопределением кодировки."""
    for enc in ("utf-8", "utf-8-sig", "cp1251", "latin-1"):
        try:
            with open(path, "r", encoding=enc) as f:
                return f.read()
        except (UnicodeDecodeError, FileNotFoundError):
            continue
    raise ValueError(f"Не удалось прочитать файл: {path}")


def load_docx_file(path: str) -> str:
    """Загружает DOCX-файл (требует python-docx)."""
    try:
        from docx import Document
        doc  = Document(path)
        return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
    except ImportError:
        raise ImportError("Установите python-docx: pip install python-docx")


def load_book(path: str) -> str:
    """Автоматически выбирает загрузчик по расширению файла."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".docx":
        return load_docx_file(path)
    return load_text_file(path)


# ─── Очистка текста ───────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Базовая очистка: лишние пробелы, ремарки, спецсимволы."""
    # Убираем звёздочки-курсив и двойные звёздочки-жирный
    text = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", text)
    # Убираем html-теги если есть
    text = re.sub(r"<[^>]+>", "", text)
    # Множественные пробелы → один
    text = re.sub(r"[ \t]{2,}", " ", text)
    # Множественные переводы строк → двойной (абзац)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Убираем строки-разделители (----, ====, ####)
    text = re.sub(r"^[-=*#]{3,}\s*$", "", text, flags=re.MULTILINE)
    return text.strip()


# ─── Разбивка на абзацы и предложения ────────────────────────────────────────

_SENTENCE_END_RE = re.compile(
    r"(?<=[.!?…»\"'])\s+(?=[А-ЯЁA-ZÀ-Ö\"\«—])"
)


def split_into_sentences(paragraph: str) -> List[str]:
    """Разбивает абзац на предложения."""
    # Защищаем сокращения: г. д. т.д. и т.п.
    protected = re.sub(r"(\b[а-яёa-z]{1,3})\.\s", r"\1<DOT> ", paragraph)
    sentences = _SENTENCE_END_RE.split(protected)
    # Восстанавливаем
    return [s.replace("<DOT>", ".").strip() for s in sentences if s.strip()]


def split_into_paragraphs(text: str) -> List[str]:
    """Разбивает текст на абзацы по пустым строкам."""
    return [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]


# ─── Сегментация для TTS ──────────────────────────────────────────────────────

def _merge_short_sentences(sentences: List[str], max_chars: int) -> List[str]:
    """Объединяет короткие предложения чтобы не было слишком мелких сегментов."""
    merged: List[str] = []
    buf = ""
    for sent in sentences:
        if not buf:
            buf = sent
        elif len(buf) + len(sent) + 1 <= max_chars:
            buf = buf + " " + sent
        else:
            merged.append(buf)
            buf = sent
    if buf:
        merged.append(buf)
    return merged


def build_segments(text: str, max_chars: int = MAX_SEGMENT_CHARS) -> List[Dict]:
    """
    Разбивает весь текст на сегменты для TTS.

    Каждый сегмент — словарь:
    {
        "index":      int,
        "text":       str,
        "paragraph":  int,   # номер абзаца
        "pause_after": str,  # "sentence" | "paragraph" | "none"
        "emotion":    None,  # заполняется позже emotion_detector-ом
    }
    """
    cleaned    = clean_text(text)
    paragraphs = split_into_paragraphs(cleaned)
    segments: List[Dict] = []
    idx = 0

    for p_num, para in enumerate(paragraphs):
        sentences = split_into_sentences(para)
        merged    = _merge_short_sentences(sentences, max_chars)

        for s_num, seg_text in enumerate(merged):
            # Слишком длинные сегменты дробим грубо
            if len(seg_text) > max_chars * 1.5:
                sub_parts = _hard_split(seg_text, max_chars)
            else:
                sub_parts = [seg_text]

            for part_num, part in enumerate(sub_parts):
                is_last_in_para = (s_num == len(merged) - 1) and (part_num == len(sub_parts) - 1)
                pause = "paragraph" if is_last_in_para else "sentence"
                segments.append({
                    "index":       idx,
                    "text":        part,
                    "paragraph":   p_num,
                    "pause_after": pause,
                    "emotion":     None,
                })
                idx += 1

    return segments


def _hard_split(text: str, max_chars: int) -> List[str]:
    """Жёсткая разбивка длинного текста по запятым, затем по пробелам."""
    # Пробуем разбить по запятым
    parts = re.split(r",\s+", text)
    result: List[str] = []
    buf = ""
    for part in parts:
        chunk = (buf + ", " + part).strip(", ") if buf else part
        if len(chunk) <= max_chars:
            buf = chunk
        else:
            if buf:
                result.append(buf)
            buf = part
    if buf:
        result.append(buf)
    return result if result else [text[:max_chars]]


# ─── Вспомогательные ─────────────────────────────────────────────────────────

def get_book_stats(segments: List[Dict]) -> Dict:
    """Статистика книги по сегментам."""
    total_chars = sum(len(s["text"]) for s in segments)
    total_words = sum(len(s["text"].split()) for s in segments)
    paragraphs  = max((s["paragraph"] for s in segments), default=0) + 1
    # Примерная длительность: ~130 слов/мин для русского TTS
    est_minutes = total_words / 130
    return {
        "segments":    len(segments),
        "paragraphs":  paragraphs,
        "total_words": total_words,
        "total_chars": total_chars,
        "est_minutes": round(est_minutes, 1),
    }
