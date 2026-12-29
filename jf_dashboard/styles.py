"""
Shared styling for the Shiny dashboard.

Centralizes color palette, matplotlib defaults, and UI helpers
so all components look consistent.
"""

# ── Color palette ──────────────────────────────────────────
COLORS = {
    "fractured": "#C0392B",        # crimson
    "normal": "#27AE60",           # seagreen
    "primary": "#1F2937",          # deep charcoal
    "accent": "#2563EB",           # royal blue
    "accent_light": "#EFF6FF",     # light blue bg
    "grid": "#E5E7EB",             # light gray
    "text": "#111827",             # near-black
    "muted": "#6B7280",            # gray
    "background": "#F8FAFC",       # page bg
    "card": "#FFFFFF",             # card bg
    "border": "#E5E7EB",           # border color
    "warning_bg": "#FEF3C7",       # yellow bg
    "warning_border": "#F59E0B",   # amber border
    "warning_text": "#92400E",     # dark amber text
    "success": "#059669",          # green
    "danger": "#DC2626",           # red
}

# ── Matplotlib defaults ────────────────────────────────────
def apply_matplotlib_defaults() -> None:
    """Apply consistent style to all matplotlib figures."""
    import matplotlib
    matplotlib.use("Agg")   # headless backend (server-side rendering)
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": COLORS["grid"],
        "axes.labelcolor": COLORS["text"],
        "axes.titlecolor": COLORS["text"],
        "axes.grid": True,
        "grid.color": COLORS["grid"],
        "grid.alpha": 0.6,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "legend.frameon": False,
        "figure.dpi": 100,
    })


# ── Warning banner helper (Shiny HTML) ─────────────────────
def warning_banner(message: str, command: str | None = None):
    """
    Yellow notification banner for missing data warnings.

    Args:
        message: main warning text
        command: optional command to show in monospace (e.g., "python scripts/evaluate.py --all")

    Returns:
        Shiny ui element (call from inside ui.page_*)
    """
    from shiny import ui

    children = [ui.strong("⚠️  "), message]
    if command:
        children += [
            ui.br(),
            ui.tags.code(
                command,
                style=(
                    "background: white; padding: 4px 10px; border-radius: 4px; "
                    "font-family: 'Consolas', 'Monaco', monospace; "
                    "font-size: 0.9em; display: inline-block; margin-top: 8px;"
                ),
            ),
        ]

    return ui.div(
        *children,
        style=(
            f"background: {COLORS['warning_bg']}; "
            f"border-left: 4px solid {COLORS['warning_border']}; "
            f"color: {COLORS['warning_text']}; "
            "padding: 14px 18px; border-radius: 6px; "
            "margin-bottom: 20px; font-size: 0.95em;"
        ),
    )

# ── Card wrapper ────────────────────────────────────────────
def card(*children, padding: str = "20px", margin: str = "0 0 16px 0"):
    """White card with subtle border + shadow."""
    from shiny import ui
    return ui.div(
        *children,
        style=(
            f"background: {COLORS['card']}; "
            f"border: 1px solid {COLORS['border']}; "
            "border-radius: 8px; "
            f"padding: {padding}; "
            f"margin: {margin}; "
            "box-shadow: 0 1px 3px rgba(0,0,0,0.04);"
        ),
    )

# ── Section header ─────────────────────────────────────────
def section_title(text: str, subtitle: str | None = None):
    """Consistent header for card sections."""
    from shiny import ui
    items = [ui.h4(text, style=f"color: {COLORS['primary']}; margin: 0; font-weight: 600;")]
    if subtitle:
        items.append(ui.p(subtitle, style=f"color: {COLORS['muted']}; margin: 4px 0 0 0; font-size: 0.9em;"))
    return ui.div(*items, style="margin-bottom: 16px;")

# ── Placeholder panel ───────────────────────────────────────
def placeholder(title: str, phase: str):
    """Nice placeholder for components not yet built."""
    from shiny import ui
    return ui.div(
        ui.div("🚧", style="font-size: 2.5em; margin-bottom: 12px;"),
        ui.h4(title, style=f"color: {COLORS['primary']}; margin: 0; font-weight: 600;"),
        ui.p(
            f"Coming in {phase}",
            style=f"color: {COLORS['muted']}; margin: 6px 0 0 0; font-size: 0.9em;",
        ),
        style=(
            "padding: 48px 20px; text-align: center; "
            f"background: {COLORS['background']}; "
            f"border: 1px dashed {COLORS['border']}; "
            "border-radius: 8px;"
        ),
    )
