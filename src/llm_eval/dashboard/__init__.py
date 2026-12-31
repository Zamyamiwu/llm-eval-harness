"""Markdown reporting and self-contained HTML dashboard generators."""

from llm_eval.dashboard.html_ui import generate_html_dashboard
from llm_eval.dashboard.report import generate_markdown_report

__all__ = ["generate_html_dashboard", "generate_markdown_report"]
