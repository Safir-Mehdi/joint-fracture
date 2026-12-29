"""
Leaderboard table component.

Renders a styled HTML table of models × metrics, sorted by a given metric.
The model selected in the sidebar is highlighted (not filtered) so the full
leaderboard remains visible for context.
"""

from __future__ import annotations
import pandas as pd
from shiny import ui
from jf_dashboard.styles import COLORS

# Columns: (display label, dataframe column, is_headline)
COLUMNS = [
    ("Model",       "model_name",  False),
    ("Params (M)",  "params_M",    False),
    ("Accuracy",    "accuracy",    False),
    ("Precision",   "precision",   False),
    ("Recall",      "recall",      False),
    ("F1",          "f1",          True),
    ("AUC",         "auc",         True),
    ("Sensitivity", "sensitivity", False),
    ("Specificity", "specificity", False),
]

def _fmt(val, is_params: bool = False) -> str:
    """Format a metric value for display."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "—"
    if is_params:
        return f"{float(val):.1f}"
    return f"{float(val):.4f}"

def render_leaderboard(
    df: pd.DataFrame,
    sort_by: str = "f1",
    selected_model: str = "__all__",
) -> ui.HTML:
    """
    Build a styled HTML leaderboard.

    Args:
        df:             metrics DataFrame (from data_loader.load_metrics)
        sort_by:        metric column to sort by, descending
        selected_model: "__all__" → no highlight; else the matching row is
                        highlighted and other rows are dimmed.

    Returns:
        ui.HTML — the styled table (or a friendly message if empty).
    """
    # ── Empty state ──
    if df.empty:
        return ui.HTML(
            f'<div style="padding: 40px 20px; text-align: center; '
            f'color: {COLORS["muted"]}; '
            f'background: {COLORS["background"]}; '
            f'border: 1px dashed {COLORS["border"]}; border-radius: 8px;">'
            '<p style="margin: 0; font-size: 1.05em;">'
            'No metrics available for this split.</p>'
            '<p style="margin: 8px 0 0 0; font-size: 0.9em;">'
            'Run <code>python scripts/evaluate.py --all --split &lt;split&gt; --force</code> '
            'to populate metrics.</p>'
            '</div>'
        )

    # ── Sort ──
    if sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=False, na_position="last")
    df = df.reset_index(drop=True)

    # ── Header ──
    header_cells = []
    for label, _, is_headline in COLUMNS:
        color = COLORS["accent"] if is_headline else COLORS["muted"]
        weight = "700" if is_headline else "600"
        header_cells.append(
            f'<th style="padding: 12px 14px; text-align: left; '
            f'font-size: 0.82em; text-transform: uppercase; letter-spacing: 0.04em; '
            f'color: {color}; font-weight: {weight}; '
            f'border-bottom: 2px solid {COLORS["border"]}; '
            f'white-space: nowrap;">{label}</th>'
        )
    header_html = f"<tr>{''.join(header_cells)}</tr>"

    # ── Body ──
    rows_html = []
    has_selection = selected_model and selected_model != "__all__"

    for _, row in df.iterrows():
        model_name = row.get("model_name", "unknown")
        is_selected = has_selection and model_name == selected_model

        # Row styling
        if is_selected:
            row_bg = COLORS["accent_light"]
            row_border = f"2px solid {COLORS['accent']}"
        else:
            row_bg = "transparent"
            row_border = f"1px solid {COLORS['border']}"

        # Dim non-selected rows when a model is selected
        row_opacity = "0.45" if (has_selection and not is_selected) else "1"

        cells = []
        for _, col, is_headline in COLUMNS:
            val = row.get(col)

            if col == "model_name":
                text = f"<strong>{val}</strong>"
                color = COLORS["accent"] if is_selected else COLORS["text"]
                weight = "700" if is_selected else "600"
            elif col == "params_M":
                text = _fmt(val, is_params=True)
                color = COLORS["text"]
                weight = "400"
            elif col == "f1":
                text = _fmt(val)
                color = COLORS["accent"]
                weight = "700"
            elif col == "auc":
                text = _fmt(val)
                color = COLORS["accent"]
                weight = "700"
            else:
                text = _fmt(val)
                color = COLORS["text"]
                weight = "400"

            cells.append(
                f'<td style="padding: 12px 14px; font-size: 0.92em; '
                f'color: {color}; font-weight: {weight}; '
                f'border-bottom: 1px solid {COLORS["border"]}; '
                f'white-space: nowrap;">{text}</td>'
            )

        rows_html.append(
            f'<tr style="background: {row_bg}; opacity: {row_opacity}; '
            f'border-left: {row_border};">'
            f'{"".join(cells)}</tr>'
        )

    # ── Table wrapper ──
    html = (
        f'<div style="overflow-x: auto; border-radius: 8px; '
        f'border: 1px solid {COLORS["border"]}; '
        f'background: {COLORS["card"]}; '
        f'box-shadow: 0 1px 3px rgba(0,0,0,0.04);">'
        f'<table style="width: 100%; border-collapse: collapse;">'
        f'<thead>{header_html}</thead>'
        f'<tbody>{"".join(rows_html)}</tbody>'
        f'</table>'
        f'</div>'
    )
    return ui.HTML(html)