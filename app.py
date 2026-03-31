"""
app.py — Точка входа TTS-приложения для озвучивания книг
Запуск: streamlit run app.py
"""
import streamlit as st

st.set_page_config(
    page_title="📚 Book TTS",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

from UI.sidebar import render_sidebar
from UI.book_tab import render_book_tab
from UI.synthesis_tab import render_synthesis_tab
from UI.export_tab import render_export_tab

# Инициализация session_state
for key, val in [
    ("book_text", None),
    ("book_name", ""),
    ("segments", None),
    ("synthesis_running", False),
    ("synthesis_stop", False),
]:
    if key not in st.session_state:
        st.session_state[key] = val

# Боковая панель
settings = render_sidebar()

# Вкладки
tab_book, tab_synth, tab_export = st.tabs([
    "📖 Книга",
    "🎙️ Синтез",
    "📦 Экспорт",
])

with tab_book:
    render_book_tab(settings)

with tab_synth:
    render_synthesis_tab(settings)

with tab_export:
    render_export_tab(settings)
