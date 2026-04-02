"""
UI/synthesis_tab.py — Вкладка синтеза речи
"""
from __future__ import annotations
import os
import time
import streamlit as st
from Logic.tts_engine import is_model_loaded
from Logic.audio_builder import (
    synthesize_segments, build_audio, save_wav, save_mp3,
    get_audio_duration,
)
from Logic.emotion_detector import EMOTION_EMOJI, EMOTION_RU
from Logic.config import AUDIO_DIR


def render_synthesis_tab(settings: dict) -> None:
    """
    Вкладка «🎙️ Синтез»:
    - Запуск синтеза по сегментам
    - Прогресс-бар с текущим сегментом и эмоцией
    - Прослушивание результата
    - Кнопка остановки
    """
    st.header("🎙️ Синтез речи")

    segments = st.session_state.get("segments")

    # ── Проверки ──────────────────────────────────────────────────────────────
    if not segments:
        st.info("📖 Сначала загрузите книгу и разбейте на сегменты во вкладке «📖 Книга»")
        return

    if not is_model_loaded():
        st.warning("⚠️ Модель XTTS v2 не загружена. Загрузите её в боковой панели.")
        return

    # ── Статистика ────────────────────────────────────────────────────────────
    total_segs = len(segments)
    done_segs  = sum(1 for s in segments if s.get("audio") is not None)
    book_name  = st.session_state.get("book_name", "книга")

    col1, col2, col3 = st.columns(3)
    col1.metric("Сегментов", total_segs)
    col2.metric("Синтезировано", done_segs)
    total_dur = get_audio_duration(segments)
    col3.metric("Длительность", f"{total_dur / 60:.1f} мин" if total_dur > 0 else "—")

    st.divider()

    # ── Выбор диапазона сегментов ────────────────────────────────────────────
    st.subheader("📌 Диапазон синтеза")
    col_from, col_to = st.columns(2)
    with col_from:
        seg_from = st.number_input(
            "С сегмента",
            min_value=0, max_value=total_segs - 1,
            value=0, key="syn_from"
        )
    with col_to:
        seg_to = st.number_input(
            "По сегмент",
            min_value=0, max_value=total_segs - 1,
            value=total_segs - 1, key="syn_to"
        )

    selected_segs = segments[int(seg_from): int(seg_to) + 1]
    st.caption(f"Будет синтезировано {len(selected_segs)} сегментов")

    st.divider()

    # ── Управление синтезом ───────────────────────────────────────────────────
    col_start, col_stop, col_reset = st.columns(3)

    if "synthesis_running" not in st.session_state:
        st.session_state["synthesis_running"] = False
    if "synthesis_stop" not in st.session_state:
        st.session_state["synthesis_stop"] = False

    with col_start:
        start_btn = st.button(
            "▶️ Начать синтез",
            key="start_synthesis",
            type="primary",
            disabled=st.session_state["synthesis_running"],
        )

    with col_stop:
        if st.button("⏹ Остановить", key="stop_synthesis"):
            st.session_state["synthesis_stop"] = True

    with col_reset:
        if st.button("🔄 Сбросить аудио", key="reset_audio"):
            for seg in segments:
                seg["audio"]    = None
                seg["duration"] = 0.0
            st.session_state["segments"] = segments
            st.rerun()

    # ── Синтез ────────────────────────────────────────────────────────────────
    if start_btn:
        st.session_state["synthesis_running"] = True
        st.session_state["synthesis_stop"]    = False

        progress_bar  = st.progress(0, text="Начинаем синтез...")
        status_text   = st.empty()
        emotion_badge = st.empty()

        def _progress(current: int, total: int, text: str):
            pct = current / total
            progress_bar.progress(pct, text=f"Сегмент {current}/{total}")
            status_text.caption(f"🗣️ «{text}»")
            # Исправлена индексация: используем selected_segs вместо segments
            seg_idx = current - 1
            if 0 <= seg_idx < len(selected_segs):
                emo = selected_segs[seg_idx].get("emotion", "neutral")
            else:
                emo = "neutral"
            emoji = EMOTION_EMOJI.get(emo, "😐")
            emo_ru = EMOTION_RU.get(emo, emo)
            emotion_badge.info(f"{emoji} {emo_ru}")

        def _stop() -> bool:
            return st.session_state.get("synthesis_stop", False)

        try:
            synthesize_segments(
                segments          = selected_segs,
                speaker_wav       = settings.get("speaker_wav"),
                language          = settings.get("language", "ru"),
                use_transformer   = settings.get("use_transformer", False),
                progress_callback = _progress,
                stop_flag         = _stop,
            )
            # Обновляем сегменты в session_state
            for i, seg in enumerate(selected_segs):
                segments[seg_from + i] = seg
            st.session_state["segments"] = segments
            st.success("✅ Синтез завершён!")
        except Exception as e:
            st.error(f"❌ Ошибка синтеза: {e}")
        finally:
            st.session_state["synthesis_running"] = False
            st.rerun()

    # ── Предпросмотр ─────────────────────────────────────────────────────────
    if done_segs > 0:
        st.divider()
        st.subheader("🎧 Предпросмотр")

        preview_idx = st.slider(
            "Сегмент для прослушивания",
            min_value=0, max_value=total_segs - 1,
            value=0, key="preview_idx",
        )

        preview_seg = segments[preview_idx]
        emo    = preview_seg.get("emotion", "neutral")
        emoji  = EMOTION_EMOJI.get(emo, "😐")
        emo_ru = EMOTION_RU.get(emo, emo)

        st.markdown(
            f"**#{preview_idx}** {emoji} *{emo_ru}* — {preview_seg['text']}"
        )

        audio = preview_seg.get("audio")
        if audio is not None:
            sr = preview_seg.get("sample_rate", 22050)
            import numpy as np
            import io
            # Конвертируем в WAV-байты для st.audio
            try:
                import soundfile as sf
                buf = io.BytesIO()
                sf.write(buf, audio, sr, format="wav")
                buf.seek(0)
                st.audio(buf, format="audio/wav")
            except Exception:
                try:
                    from scipy.io import wavfile
                    buf = io.BytesIO()
                    audio_int16 = (audio * 32767).astype(np.int16)
                    wavfile.write(buf, sr, audio_int16)
                    buf.seek(0)
                    st.audio(buf, format="audio/wav")
                except Exception as e:
                    st.warning(f"Не удалось воспроизвести: {e}")
        else:
            st.info("🔇 Этот сегмент ещё не синтезирован")

        # ── Сборка и быстрое скачивание ──────────────────────────────────────
        st.divider()
        st.subheader("💾 Сохранить аудио")

        col_wav, col_mp3 = st.columns(2)

        with col_wav:
            if st.button("🔊 Собрать и скачать WAV", key="download_wav"):
                with st.spinner("Собираем аудио..."):
                    audio_all, sr = build_audio(
                        segments,
                        settings.get("sentence_pause_ms", 600),
                        settings.get("paragraph_pause_ms", 1200),
                    )
                if len(audio_all) > 0:
                    import io, numpy as np
                    try:
                        import soundfile as sf
                        buf = io.BytesIO()
                        sf.write(buf, audio_all, sr, format="wav")
                        buf.seek(0)
                        st.download_button(
                            "⬇️ Скачать WAV",
                            data=buf,
                            file_name=f"{st.session_state.get('book_name','book')}.wav",
                            mime="audio/wav",
                            key="dl_wav_btn",
                        )
                    except Exception as e:
                        st.error(f"Ошибка: {e}")
                else:
                    st.warning("Нет синтезированного аудио")

        with col_mp3:
            if st.button("🎵 Собрать и сохранить MP3", key="save_mp3_btn"):
                with st.spinner("Конвертируем в MP3..."):
                    audio_all, sr = build_audio(
                        segments,
                        settings.get("sentence_pause_ms", 600),
                        settings.get("paragraph_pause_ms", 1200),
                    )
                    mp3_path = os.path.join(
                        AUDIO_DIR,
                        f"{st.session_state.get('book_name', 'book')}.mp3"
                    )
                    ok = save_mp3(audio_all, sr, mp3_path)
                if ok:
                    st.success(f"✅ MP3 сохранён: {mp3_path}")
                else:
                    st.error("❌ Ошибка. Убедитесь что ffmpeg установлен.")
