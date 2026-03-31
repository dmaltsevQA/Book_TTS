"""
UI/export_tab.py — Вкладка экспорта аудио
"""
from __future__ import annotations
import os
import io
import streamlit as st
import numpy as np
from Logic.audio_builder import build_audio, save_wav, save_mp3
from Logic.config import AUDIO_DIR, PYDUB_AVAILABLE


def render_export_tab(settings: dict) -> None:
    """
    Вкладка «📦 Экспорт»:
    - Экспорт всей книги в один файл
    - Экспорт по главам (группировка по абзацам)
    - Управление готовыми файлами
    """
    st.header("📦 Экспорт аудио")

    segments = st.session_state.get("segments", [])
    done     = [s for s in segments if s.get("audio") is not None]

    if not done:
        st.info("🔇 Нет синтезированного аудио. Перейдите во вкладку «🎙️ Синтез».")
        return

    total_dur = sum(s.get("duration", 0) for s in done)
    st.metric("Готово к экспорту", f"{len(done)} сегментов / ~{total_dur/60:.1f} мин")

    st.divider()

    # ── Экспорт единым файлом ─────────────────────────────────────────────────
    st.subheader("📄 Единый файл")
    export_fmt = settings.get("export_format", "wav")
    book_name  = st.session_state.get("book_name", "book").replace(" ", "_")

    col_a, col_b = st.columns(2)

    with col_a:
        if st.button(f"💾 Сохранить как {export_fmt.upper()}", key="export_single", type="primary"):
            with st.spinner("Собираем аудио..."):
                audio, sr = build_audio(
                    segments,
                    settings.get("sentence_pause_ms", 600),
                    settings.get("paragraph_pause_ms", 1200),
                )
            if len(audio) == 0:
                st.warning("Нет аудио для экспорта")
            else:
                filename = f"{book_name}.{export_fmt}"
                out_path = os.path.join(AUDIO_DIR, filename)
                if export_fmt == "mp3":
                    ok = save_mp3(audio, sr, out_path)
                else:
                    ok = save_wav(audio, sr, out_path)
                if ok:
                    st.success(f"✅ Сохранён: {out_path}")
                    st.caption(f"Длительность: {len(audio)/sr/60:.1f} мин")
                else:
                    st.error("❌ Ошибка сохранения")

    with col_b:
        # Прямое скачивание WAV в браузере
        if st.button("⬇️ Скачать WAV напрямую", key="dl_direct"):
            with st.spinner("Формируем файл..."):
                audio, sr = build_audio(
                    segments,
                    settings.get("sentence_pause_ms", 600),
                    settings.get("paragraph_pause_ms", 1200),
                )
            if len(audio) > 0:
                try:
                    import soundfile as sf
                    buf = io.BytesIO()
                    sf.write(buf, audio, sr, format="wav")
                    buf.seek(0)
                    st.download_button(
                        "⬇️ Скачать",
                        data=buf,
                        file_name=f"{book_name}.wav",
                        mime="audio/wav",
                        key="dl_direct_btn",
                    )
                except Exception as e:
                    st.error(f"Ошибка: {e}")

    st.divider()

    # ── Экспорт по главам ─────────────────────────────────────────────────────
    st.subheader("📚 Экспорт по главам / абзацам")
    st.caption(
        "Каждый абзац или группа абзацев экспортируется как отдельный файл. "
        "Удобно для аудиокниг с главами."
    )

    # Группируем сегменты по абзацам
    paras: dict[int, list] = {}
    for seg in segments:
        if seg.get("audio") is None:
            continue
        p = seg["paragraph"]
        paras.setdefault(p, []).append(seg)

    if not paras:
        st.info("Нет синтезированных сегментов")
        return

    # Настройка группировки
    group_size = st.slider(
        "Абзацев в одном аудиофайле",
        min_value=1, max_value=20, value=5,
        key="chapter_group_size",
        help="Например: 5 абзацев = 1 глава",
    )

    # Формируем главы
    para_nums  = sorted(paras.keys())
    chapters   = [para_nums[i: i + group_size] for i in range(0, len(para_nums), group_size)]
    st.info(f"Будет создано {len(chapters)} аудиофайл(ов)")

    if st.button("🎵 Экспортировать по главам", key="export_chapters", type="primary"):
        progress = st.progress(0, text="Экспорт...")
        exported = []

        for ch_idx, chapter_paras in enumerate(chapters):
            ch_segs = []
            for p_num in chapter_paras:
                ch_segs.extend(paras.get(p_num, []))

            if not ch_segs:
                continue

            audio, sr = build_audio(
                ch_segs,
                settings.get("sentence_pause_ms", 600),
                settings.get("paragraph_pause_ms", 1200),
            )
            if len(audio) == 0:
                continue

            filename = f"{book_name}_chapter_{ch_idx + 1:03d}.{export_fmt}"
            out_path = os.path.join(AUDIO_DIR, filename)

            if export_fmt == "mp3":
                ok = save_mp3(audio, sr, out_path)
            else:
                ok = save_wav(audio, sr, out_path)

            if ok:
                exported.append(out_path)

            progress.progress(
                (ch_idx + 1) / len(chapters),
                text=f"Глава {ch_idx + 1}/{len(chapters)}..."
            )

        st.success(f"✅ Экспортировано {len(exported)} файлов в {AUDIO_DIR}")

    st.divider()

    # ── Список готовых файлов ─────────────────────────────────────────────────
    st.subheader("📁 Готовые файлы")
    audio_files = []
    if os.path.isdir(AUDIO_DIR):
        audio_files = sorted([
            f for f in os.listdir(AUDIO_DIR)
            if f.lower().endswith((".wav", ".mp3"))
        ], reverse=True)

    if not audio_files:
        st.info("Файлов нет. Экспортируйте аудио выше.")
    else:
        for fname in audio_files:
            fpath    = os.path.join(AUDIO_DIR, fname)
            fsize_mb = os.path.getsize(fpath) / 1024 / 1024
            col_name, col_size, col_dl, col_del = st.columns([3, 1, 1, 1])
            col_name.write(fname)
            col_size.caption(f"{fsize_mb:.1f} МБ")
            with open(fpath, "rb") as f:
                col_dl.download_button(
                    "⬇️",
                    data=f,
                    file_name=fname,
                    key=f"dl_{fname}",
                )
            if col_del.button("🗑️", key=f"del_{fname}"):
                os.remove(fpath)
                st.rerun()
