"""
UI/book_tab.py — Вкладка загрузки и предпросмотра книги
"""
from __future__ import annotations
import os
import streamlit as st
from Logic.text_processor import load_book, build_segments, get_book_stats, clean_text
from Logic.emotion_detector import detect_emotion, EMOTION_EMOJI, EMOTION_RU, batch_detect_emotions
from Logic.config import UPLOAD_DIR, MAX_SEGMENT_CHARS


def render_book_tab(settings: dict) -> None:
    """
    Вкладка «📖 Книга»:
    - Загрузка TXT / DOCX
    - Предпросмотр сегментов с эмоциями
    - Редактирование сегментов вручную
    """
    st.header("📖 Загрузка книги")

    # ── Загрузка файла ────────────────────────────────────────────────────────
    col_up, col_paste = st.columns([1, 1])

    with col_up:
        uploaded = st.file_uploader(
            "Загрузить файл книги",
            type=["txt", "docx"],
            key="book_uploader",
            help="TXT (UTF-8/CP1251) или DOCX",
        )
        if uploaded:
            save_path = os.path.join(UPLOAD_DIR, uploaded.name)
            with open(save_path, "wb") as f:
                f.write(uploaded.getbuffer())
            try:
                text = load_book(save_path)
                st.session_state["book_text"] = text
                st.session_state["book_name"] = uploaded.name
                st.session_state["segments"]  = None  # сбрасываем старые сегменты
                st.success(f"✅ Загружено: {uploaded.name} ({len(text):,} символов)")
            except Exception as e:
                st.error(f"❌ Ошибка загрузки: {e}")

    with col_paste:
        pasted = st.text_area(
            "Или вставьте текст напрямую",
            height=150,
            key="book_paste",
            placeholder="Вставьте текст книги здесь...",
        )
        if st.button("📥 Использовать вставленный текст", key="use_paste"):
            if pasted.strip():
                st.session_state["book_text"] = pasted
                st.session_state["book_name"] = "вставленный текст"
                st.session_state["segments"]  = None
                st.success(f"✅ Текст принят ({len(pasted):,} символов)")
            else:
                st.warning("⚠️ Поле пустое")

    # ── Параметры сегментации ─────────────────────────────────────────────────
    if st.session_state.get("book_text"):
        st.divider()
        st.subheader("⚙️ Параметры разбивки текста")
        max_chars = st.slider(
            "Максимум символов в сегменте",
            min_value=80, max_value=500,
            value=MAX_SEGMENT_CHARS, step=10,
            key="max_segment_chars",
            help="Меньше → короче фразы, больше пауз. Больше → дольше фразы, естественнее интонация.",
        )

        col_seg, col_emo = st.columns(2)
        with col_seg:
            if st.button("✂️ Разбить на сегменты", key="do_segment", type="primary"):
                with st.spinner("Разбиваем текст..."):
                    segs = build_segments(st.session_state["book_text"], max_chars=max_chars)
                    # Применяем детектор эмоций ко всем сегментам
                    texts = [s["text"] for s in segs]
                    emotions = batch_detect_emotions(
                        texts,
                        use_transformer=settings.get("use_transformer", False),
                    )
                    for seg, emo in zip(segs, emotions):
                        seg["emotion"] = emo["emotion"]
                        seg["emotion_confidence"] = emo["confidence"]
                        seg["emotion_method"] = emo["method"]
                    st.session_state["segments"] = segs
                stats = get_book_stats(segs)
                st.success(
                    f"✅ {stats['segments']} сегментов | "
                    f"{stats['paragraphs']} абзацев | "
                    f"{stats['total_words']:,} слов | "
                    f"~{stats['est_minutes']} мин"
                )

        with col_emo:
            if st.session_state.get("segments") and st.button("🎭 Переопределить эмоции", key="redo_emo"):
                segs = st.session_state["segments"]
                texts = [s["text"] for s in segs]
                with st.spinner("Анализируем эмоции..."):
                    emotions = batch_detect_emotions(
                        texts,
                        use_transformer=settings.get("use_transformer", False),
                    )
                for seg, emo in zip(segs, emotions):
                    seg["emotion"] = emo["emotion"]
                    seg["emotion_confidence"] = emo["confidence"]
                    seg["emotion_method"] = emo["method"]
                st.session_state["segments"] = segs
                st.success("✅ Эмоции обновлены")

    # ── Предпросмотр сегментов ────────────────────────────────────────────────
    if st.session_state.get("segments"):
        segs = st.session_state["segments"]
        st.divider()
        st.subheader(f"📋 Предпросмотр сегментов ({len(segs)})")

        # Статистика эмоций
        emotion_counts: dict = {}
        for s in segs:
            e = s.get("emotion", "neutral")
            emotion_counts[e] = emotion_counts.get(e, 0) + 1

        with st.expander("📊 Распределение эмоций"):
            cols = st.columns(len(emotion_counts))
            for col, (emo, count) in zip(cols, emotion_counts.items()):
                pct = round(count / len(segs) * 100)
                col.metric(
                    f"{EMOTION_EMOJI.get(emo, '?')} {EMOTION_RU.get(emo, emo)}",
                    f"{count} ({pct}%)"
                )

        # Фильтр по эмоции
        all_emotions = ["— все —"] + list(emotion_counts.keys())
        filter_emo = st.selectbox("Фильтр по эмоции", all_emotions, key="filter_emotion")

        # Показываем сегменты
        show_segs = [s for s in segs if filter_emo == "— все —" or s.get("emotion") == filter_emo]
        page_size = 20
        total_pages = max(1, (len(show_segs) - 1) // page_size + 1)
        page = st.number_input("Страница", min_value=1, max_value=total_pages, value=1, key="seg_page")
        page_segs = show_segs[(page - 1) * page_size: page * page_size]

        for seg in page_segs:
            emo     = seg.get("emotion", "neutral")
            emoji   = EMOTION_EMOJI.get(emo, "😐")
            emo_ru  = EMOTION_RU.get(emo, emo)
            conf    = seg.get("emotion_confidence", 0)
            idx     = seg["index"]

            with st.expander(
                f"#{idx:04d} {emoji} {emo_ru} ({conf:.0%}) | "
                f"Абз.{seg['paragraph']} | {seg['text'][:60]}…"
            ):
                col_text, col_emo_edit = st.columns([3, 1])
                with col_text:
                    new_text = st.text_area(
                        "Текст сегмента",
                        value=seg["text"],
                        height=80,
                        key=f"seg_text_{idx}",
                    )
                    if new_text != seg["text"]:
                        st.session_state["segments"][idx]["text"] = new_text

                with col_emo_edit:
                    st.caption("Эмоция")
                    new_emo = st.selectbox(
                        "Эмоция",
                        list(EMOTION_EMOJI.keys()),
                        index=list(EMOTION_EMOJI.keys()).index(emo) if emo in EMOTION_EMOJI else 0,
                        key=f"seg_emo_{idx}",
                        label_visibility="collapsed",
                    )
                    if new_emo != emo:
                        st.session_state["segments"][idx]["emotion"] = new_emo

                st.caption(
                    f"Метод: {seg.get('emotion_method', '?')} | "
                    f"Пауза: {seg.get('pause_after', '?')}"
                )
