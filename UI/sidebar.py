"""
UI/sidebar.py — Боковая панель: голос, язык, паузы, эмоции
"""
from __future__ import annotations
import os
import streamlit as st
from Logic.config import (
    DEFAULT_LANGUAGE, VOICE_DIR,
    SENTENCE_PAUSE_MS, PARAGRAPH_PAUSE_MS,
    FFMPEG_AVAILABLE,
)
from Logic.tts_engine import (
    load_model, is_model_loaded, unload_model,
    list_available_speakers, validate_speaker_wav,
)


def render_sidebar() -> dict:
    """
    Рисует боковую панель и возвращает словарь настроек:
    {
        speaker_wav, language, sentence_pause_ms, paragraph_pause_ms,
        use_transformer, export_format,
    }
    """
    with st.sidebar:
        st.title("🎙️ Book TTS")
        st.caption("XTTS v2 • Coqui TTS")

        st.divider()

        # ── Модель ────────────────────────────────────────────────────────────
        st.subheader("🤖 TTS Модель")
        model_ok = is_model_loaded()
        if model_ok:
            st.success("✅ XTTS v2 загружена")
            if st.button("⏏ Выгрузить модель", key="unload_model"):
                unload_model()
                st.rerun()
        else:
            st.warning("⚠️ Модель не загружена")
            if st.button("⬇️ Загрузить XTTS v2 (~1.8 ГБ)", key="load_model", type="primary"):
                with st.spinner("Загрузка модели..."):
                    ok = load_model()
                if ok:
                    st.success("✅ Модель загружена!")
                    st.rerun()
                else:
                    st.error("❌ Ошибка загрузки. Проверьте pip install TTS")

        st.divider()

        # ── Голос / Speaker WAV ───────────────────────────────────────────────
        st.subheader("🗣️ Голос")

        # Уже загруженные образцы
        existing_wavs = [
            f for f in os.listdir(VOICE_DIR)
            if f.lower().endswith(".wav")
        ] if os.path.isdir(VOICE_DIR) else []

        speaker_wav_path = None

        if existing_wavs:
            choice = st.selectbox(
                "Выбрать образец голоса",
                ["— загрузить новый —"] + existing_wavs,
                key="speaker_wav_select",
            )
            if choice != "— загрузить новый —":
                speaker_wav_path = os.path.join(VOICE_DIR, choice)
                ok, msg = validate_speaker_wav(speaker_wav_path)
                if ok:
                    st.success(msg)
                else:
                    st.warning(msg)
                    speaker_wav_path = None

        # Загрузка нового
        uploaded_wav = st.file_uploader(
            "📁 Загрузить WAV-образец голоса",
            type=["wav"],
            key="speaker_wav_upload",
            help="3–30 секунд чистой речи, 16+ кГц. Чем лучше запись — тем лучше клонирование.",
        )
        if uploaded_wav is not None:
            save_path = os.path.join(VOICE_DIR, uploaded_wav.name)
            with open(save_path, "wb") as f:
                f.write(uploaded_wav.getbuffer())
            ok, msg = validate_speaker_wav(save_path)
            if ok:
                st.success(f"✅ Сохранён: {uploaded_wav.name}\n{msg}")
                speaker_wav_path = save_path
            else:
                st.error(f"❌ {msg}")
                os.remove(save_path)

        if not speaker_wav_path:
            # Встроенные голоса XTTS
            builtin_speakers = list_available_speakers()
            if builtin_speakers:
                st.info(f"ℹ️ Будет использован встроенный голос: {builtin_speakers[0]}")
            else:
                st.warning("⚠️ Загрузите WAV-образец для клонирования голоса")

        st.divider()

        # ── Язык ─────────────────────────────────────────────────────────────
        st.subheader("🌍 Язык")
        lang_options = {
            "🇷🇺 Русский":  "ru",
            "🇬🇧 English":  "en",
            "🇩🇪 Deutsch":  "de",
            "🇫🇷 Français": "fr",
            "🇪🇸 Español":  "es",
        }
        selected_lang_label = st.selectbox(
            "Язык текста",
            list(lang_options.keys()),
            index=0,
            key="language_select",
        )
        language = lang_options[selected_lang_label]

        st.divider()

        # ── Паузы ─────────────────────────────────────────────────────────────
        st.subheader("⏸️ Паузы")
        sentence_pause_ms = st.slider(
            "Между предложениями (мс)",
            min_value=100, max_value=2000,
            value=SENTENCE_PAUSE_MS, step=50,
            key="sentence_pause",
        )
        paragraph_pause_ms = st.slider(
            "Между абзацами (мс)",
            min_value=200, max_value=5000,
            value=PARAGRAPH_PAUSE_MS, step=100,
            key="paragraph_pause",
        )

        st.divider()

        # ── Детектор эмоций ───────────────────────────────────────────────────
        st.subheader("🎭 Эмоции")
        use_transformer = st.checkbox(
            "🧠 Использовать AI-детектор (медленнее, точнее)",
            value=False,
            key="use_transformer",
            help="Загружает rubert-base-cased-sentiment (~0.5 ГБ) для более точного определения тональности",
        )
        st.caption(
            "Быстрый режим: словари + пунктуация\n"
            "AI режим: трансформер RuBERT"
        )

        st.divider()

        # ── Экспорт ───────────────────────────────────────────────────────────
        st.subheader("💾 Формат экспорта")
        export_format = st.radio(
            "Формат",
            ["wav", "mp3"],
            index=0,
            key="export_format",
            horizontal=True,
        )
        if export_format == "mp3":
            if FFMPEG_AVAILABLE:
                st.success("✅ ffmpeg найден")
            else:
                st.error("❌ ffmpeg не найден. Установите: https://ffmpeg.org/download.html")

        return {
            "speaker_wav":        speaker_wav_path,
            "language":           language,
            "sentence_pause_ms":  sentence_pause_ms,
            "paragraph_pause_ms": paragraph_pause_ms,
            "use_transformer":    use_transformer,
            "export_format":      export_format,
        }
