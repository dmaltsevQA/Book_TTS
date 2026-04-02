"""UI пакет — компоненты интерфейса TTS приложения"""
from .sidebar import render_sidebar
from .book_tab import render_book_tab
from .synthesis_tab import render_synthesis_tab
from .export_tab import render_export_tab

__all__ = [
    "render_sidebar",
    "render_book_tab",
    "render_synthesis_tab",
    "render_export_tab",
]