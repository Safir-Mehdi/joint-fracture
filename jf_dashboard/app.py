"""
Shiny app — Joint Fracture Classification dashboard.

Phase 4: sidebar + banner + tabs (empty placeholder components).
Phase 5+: real components in each tab.
"""

from shiny import App, ui, render, reactive

from jf_dashboard.data_loader import (
    list_runs,
    load_metrics,
    get_missing_runs,
    refresh_cache,
)
from jf_dashboard.styles import (
    COLORS,
    apply_matplotlib_defaults,
    warning_banner,
    card,
    section_title,
    placeholder,
)
from jf_dashboard.components.leaderboard import render_leaderboard
from jf_dashboard.components.bar_charts import plot_bar_charts
from jf_dashboard.components.training_curves import plot_training_curves
from jf_dashboard.components.efficiency import plot_efficiency

# Apply matplotlib defaults once at import time
apply_matplotlib_defaults()


# ═══════════════════════════════════════════════════════════════
# Global CSS
# ═══════════════════════════════════════════════════════════════
GLOBAL_CSS = f"""
<style>
    body {{
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Inter',
                     Roboto, sans-serif;
        background: {COLORS['background']};
        color: {COLORS['text']};
        margin: 0;
    }}

    /* Sidebar */
    .bslib-sidebar-layout > .sidebar {{
        background: {COLORS['card']} !important;
        border-right: 1px solid {COLORS['border']} !important;
        padding: 20px !important;
    }}

    /* Tab styling */
    .nav-tabs {{
        border-bottom: 1px solid {COLORS['border']};
        margin-bottom: 20px;
    }}
    .nav-tabs .nav-link {{
        color: {COLORS['muted']};
        font-weight: 500;
        border: none;
        padding: 10px 16px;
        border-bottom: 2px solid transparent;
        transition: all 0.15s ease;
    }}
    .nav-tabs .nav-link:hover {{
        color: {COLORS['accent']};
        border-bottom-color: {COLORS['accent']};
    }}
    .nav-tabs .nav-link.active {{
        color: {COLORS['accent']};
        border-bottom-color: {COLORS['accent']};
        background: transparent;
    }}

    /* Inputs */
    .form-control, .form-select {{
        border: 1px solid {COLORS['border']};
        border-radius: 6px;
        font-size: 0.9em;
    }}
    .form-control:focus, .form-select:focus {{
        border-color: {COLORS['accent']};
        box-shadow: 0 0 0 3px {COLORS['accent_light']};
    }}

    /* Radio buttons */
    .shiny-input-radiogroup .form-check {{
        margin-right: 12px;
    }}
    .shiny-input-radiogroup .form-check-input:checked {{
        background-color: {COLORS['accent']};
        border-color: {COLORS['accent']};
    }}

    /* Buttons */
    .btn {{
        border-radius: 6px;
        font-weight: 500;
    }}
    .btn-default, .btn-light {{
        background: {COLORS['card']};
        border: 1px solid {COLORS['border']};
        color: {COLORS['text']};
    }}
    .btn-default:hover, .btn-light:hover {{
        background: {COLORS['accent_light']};
        border-color: {COLORS['accent']};
        color: {COLORS['accent']};
    }}

</style>
"""
# ═══════════════════════════════════════════════════════════
# UI
# ═══════════════════════════════════════════════════════════
app_ui = ui.page_fluid(
    # ── Head ──
    ui.tags.head(ui.HTML(GLOBAL_CSS)),

    # ── Layout with Sidebar ──
    ui.layout_sidebar(
        # ── Sidebar ──
        ui.sidebar(
            ui.h5(
                "⚙️  Controls",
                style=f"color: {COLORS['primary']}; font-weight: 600; margin-bottom: 16px;",
            ),
            ui.input_radio_buttons(
                "split",
                "Split",
                choices={"val": "Validation", "test": "Test"},
                selected="test",
                inline=True,
            ),
            ui.input_select(
                "model",
                "Model",
                choices={"__all__": "All models"},
                selected="__all__",
            ),
            ui.input_select(
                "sort_metric",
                "Sort by",
                choices={
                    "f1": "F1-score",
                    "auc": "AUC",
                    "sensitivity": "Sensitivity",
                    "specificity": "Specificity",
                },
                selected="f1",
            ),
            ui.hr(style=f"border-color: {COLORS['border']}; margin: 20px 0;"),
            ui.input_action_button(
                "refresh",
                "🔄  Refresh data",
                class_="btn-light w-100",
            ),
        ),

        # ── Main Content ──
        ui.div(
            ui.h1(
                "Joint Fracture Classification — Dashboard",
                style=f"color: {COLORS['primary']}; font-weight: 700; margin-bottom: 6px;",
            ),
            ui.p(
                "Interactive view of training, evaluation, and XAI results.",
                style=f"color: {COLORS['muted']}; margin: 0;",
            ),
            style="margin-bottom: 24px;",
        ),

        # ── Banner ──
        ui.output_ui("banner"),

        # ── Tabs ──
        ui.navset_tab(
            ui.nav_panel("📊 Leaderboard", ui.output_ui("tab_leaderboard")),
            ui.nav_panel("📈 Bar charts", ui.output_plot("tab_bar_charts")),
            ui.nav_panel("📉 Training curves", ui.output_plot("tab_training_curves")),
            ui.nav_panel("🧮 Confusion matrix", ui.output_ui("tab_confusion")),
            ui.nav_panel("🎯 ROC curves", ui.output_ui("tab_roc")),
            ui.nav_panel("📐 PR curves", ui.output_ui("tab_pr")),
            ui.nav_panel("⚡ Efficiency", ui.output_plot("tab_efficiency")),
            ui.nav_panel("🔍 XAI gallery", ui.output_ui("tab_xai")),
        ),
    ),
)

# ═══════════════════════════════════════════════════════════
# Server
# ═══════════════════════════════════════════════════════════
def server(input, output, session):

    @reactive.calc
    def metrics_df():
        return load_metrics(input.split())

    @reactive.effect
    @reactive.event(input.split)
    def _update_model_choices():
        df = load_metrics(input.split())
        if df.empty:
            choices = {"__all__": "All models"}
        else:
            models = sorted(df["model_name"].unique())
            choices = {"__all__": "All models"}
            choices.update({m: m for m in models})
        ui.update_select("model", choices=choices, selected="__all__")

    @reactive.effect
    @reactive.event(input.refresh)
    def _refresh():
        refresh_cache()
        ui.notification_show("✅ Data refreshed", duration=2, type="message")

    @output
    @render.ui
    def banner():
        split = input.split()
        missing = get_missing_runs(split)
        if not missing:
            return ui.div()
        example_cmd = f"python scripts/evaluate.py --all --split {split} --force"
        label = "Test" if split == "test" else "Validation"
        msg = f"{label} metrics missing for {len(missing)} run(s): {', '.join(missing)}"
        return warning_banner(msg, example_cmd)

    # ── Placeholder tabs ──
    @output
    @render.ui
    def tab_leaderboard():
        return render_leaderboard(
            df=metrics_df(),
            sort_by=input.sort_metric(),
            selected_model=input.model(),
        )

    @output
    @render.plot
    def tab_bar_charts():
        return plot_bar_charts(
            df=metrics_df(),
            selected_model=input.model(),
        )

    @output
    @render.plot
    def tab_training_curves():
        return plot_training_curves(
            df=metrics_df(),
            selected_model=input.model(),
        )

    @output
    @render.ui
    def tab_confusion():
        return placeholder("Confusion matrix", "Phase 7")

    @output
    @render.ui
    def tab_roc():
        return placeholder("ROC curves", "Phase 7")

    @output
    @render.ui
    def tab_pr():
        return placeholder("PR curves", "Phase 7")

    @output
    @render.plot
    def tab_efficiency():
        return plot_efficiency(
            df=metrics_df(),
            selected_model=input.model(),
            split=input.split()
        )

    @output
    @render.ui
    def tab_xai():
        return placeholder("XAI gallery", "Phase 8")

    # @output
    # @render.text
    # def run_count():
    #     runs = list_runs()
    #     return f"Found {len(runs)} run(s) in experiments/"

# ═══════════════════════════════════════════════════════════
# App
# ═══════════════════════════════════════════════════════════
app = App(app_ui, server)