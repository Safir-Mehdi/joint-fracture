"""
Bar chart components for the dashboard.

One function → one figure with two subplots:
    - Left:  F1-score by model (horizontal bar, sorted descending)
    - Right: Sensitivity vs Specificity (grouped horizontal bars)

The model selected in the sidebar is highlighted (accent color), and
other models are dimmed for context.
"""

from __future__ import annotations
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from jf_dashboard.styles import COLORS

def plot_bar_charts(
    df: pd.DataFrame,
    selected_model: str = "__all__",
) -> plt.Figure:
    """
    Build a 2-panel bar chart figure.

    Args:
        df:             metrics DataFrame (from data_loader.load_metrics)
        selected_model: "__all__" → all models full color;
                        else the selected model is highlighted (accent),
                        others dimmed.

    Returns:
        matplotlib Figure with 2 subplots.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), facecolor="white")
    has_selection = bool(selected_model and selected_model != "__all__")

    # ═══════════════════════════════════════════════════════════
    # LEFT — F1-score by model
    # ═══════════════════════════════════════════════════════════
    ax = axes[0]
    if df.empty:
        _empty_panel(ax, "No data available")
    else:
        df_sorted = df.sort_values("f1", ascending=True).reset_index(drop=True)
        models = df_sorted["model_name"].tolist()
        f1_vals = df_sorted["f1"].fillna(0.0).to_numpy()
        y = np.arange(len(df_sorted))

        colors = [
            COLORS["accent"] if (not has_selection or m == selected_model)
            else COLORS["grid"]
            for m in df_sorted["model_name"]
        ]
        bars = ax.barh(
            y,
            f1_vals,
            height=0.62,
            color=colors,
            edgecolor="none",
            zorder=3,
        )

        for bar, val, model in zip(bars, f1_vals, models):
            is_selected = has_selection and model == selected_model
            is_dimmed = has_selection and not is_selected
            ax.text(
                val + 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}",
                va="center",
                ha="left",
                fontsize=8.5,
                fontweight="bold" if is_selected else "normal",
                color=COLORS["muted"] if is_dimmed else COLORS["text"],
            )
        _style_axis(
            ax,
            y_positions=y,
            y_labels=models,
            selected_model=selected_model if has_selection else None,
            xlabel="F1-score",
            title="F1-score by model",
            subtitle="Sorted descending · Overall precision–recall balance",
            xlim=(0, 1.12),
        )

    # ═══════════════════════════════════════════════════════════
    # RIGHT — Sensitivity vs Specificity
    # ═══════════════════════════════════════════════════════════
    ax = axes[1]
    if df.empty:
        _empty_panel(ax, "No data available")
    else:
        df_sorted = df.sort_values("sensitivity", ascending=True).reset_index(drop=True)
        models = df_sorted["model_name"].tolist()
        sens_vals = df_sorted["sensitivity"].fillna(0.0).to_numpy()
        spec_vals = df_sorted["specificity"].fillna(0.0).to_numpy()
        y = np.arange(len(df_sorted))
        h = 0.36

        # Color selection logic matching the left panel
        sens_colors = [
            COLORS["fractured"] if (not has_selection or m == selected_model)
            else COLORS["grid"]
            for m in models
        ]
        spec_colors = [
            COLORS["normal"] if (not has_selection or m == selected_model)
            else COLORS["grid"]
            for m in models
        ]


        ax.barh(
            y + h / 2,
            sens_vals,
            height=h,
            color=sens_colors,
            edgecolor="none",
            zorder=3,
        )
        ax.barh(
            y - h / 2,
            spec_vals,
            height=h,
            color=spec_colors,
            edgecolor="none",
            zorder=3,
        )

         # Direct value readouts on bars
        for idx, model in enumerate(models):
            is_selected = has_selection and model == selected_model
            is_dimmed = has_selection and not is_selected

            label_color = COLORS["muted"] if is_dimmed else COLORS["text"]
            weight = "bold" if is_selected else "normal"

            ax.text(
                sens_vals[idx] + 0.014,
                y[idx] + h / 2,
                f"{sens_vals[idx]:.3f}",
                va="center",
                ha="left",
                fontsize=7.5,
                fontweight=weight,
                color=label_color,
            )
            ax.text(
                spec_vals[idx] + 0.014,
                y[idx] - h / 2,
                f"{spec_vals[idx]:.3f}",
                va="center",
                ha="left",
                fontsize=7.5,
                fontweight=weight,
                color=label_color,
            )

        # Subtle reference line for clinical specificity floor (0.80)
        ax.axvline(
            0.80,
            color=COLORS["muted"],
            linestyle="--",
            linewidth=1.0,
            alpha=0.55,
            zorder=2,
        )

        _style_axis(
            ax,
            y_positions=y,
            y_labels=models,
            selected_model=selected_model if has_selection else None,
            xlabel="Score",
            title="Sensitivity vs Specificity",
            subtitle="Sorted by Sensitivity · Dashed line = 0.80 reference",
            xlim=(0, 1.12),
        )

        legend_handles = [
            mpatches.Patch(color=COLORS["fractured"], label="Sensitivity (Recall)"),
            mpatches.Patch(color=COLORS["normal"], label="Specificity"),
        ]
        ax.legend(
            handles=legend_handles,
            loc="lower right",
            frameon=True,
            facecolor="white",
            edgecolor=COLORS["grid"],
            framealpha=0.92,
            fontsize=8.5,
        )

    fig.tight_layout(pad=1.8, w_pad=2.8)
    return fig


# ═══════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════
def _style_axis(
    ax: plt.Axes,
    y_positions: np.ndarray,
    y_labels: list[str],
    selected_model: str | None,
    xlabel: str,
    title: str,
    subtitle: str,
    xlim: tuple[float, float] = (0, 1.12),
) -> None:
    """Apply clean, modern styling to a horizontal bar chart axis."""
    ax.set_facecolor("white")
    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels, fontsize=9.5, color=COLORS["text"])

    # Highlight selected model name on the y-axis
    if selected_model:
        for tick_label, model in zip(ax.get_yticklabels(), y_labels):
            if model == selected_model:
                tick_label.set_fontweight("bold")
                tick_label.set_color(COLORS["primary"])
            else:
                tick_label.set_color(COLORS["muted"])

    ax.set_xlim(*xlim)
    ax.set_xticks(np.linspace(0.0, 1.0, 6))
    ax.tick_params(axis="x", labelsize=8.5, colors=COLORS["muted"], length=0)
    ax.tick_params(axis="y", length=0, pad=6)

    ax.set_xlabel(xlabel, fontsize=9.5, color=COLORS["muted"], labelpad=8)
    ax.set_title(
        f"{title}\n",
        loc="left",
        fontsize=12,
        fontweight="bold",
        color=COLORS["primary"],
        pad=8,
    )
    ax.text(
        0.0,
        1.015,
        subtitle,
        transform=ax.transAxes,
        fontsize=8.5,
        color=COLORS["muted"],
    )

    ax.xaxis.grid(True, linestyle="--", linewidth=0.7, color=COLORS["grid"], alpha=0.65)
    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COLORS["grid"])
    ax.spines["bottom"].set_color(COLORS["grid"])


def _empty_panel(ax: plt.Axes, message: str) -> None:
    """Render a clean 'no data' message on a matplotlib axis."""
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        transform=ax.transAxes,
        color=COLORS["muted"],
        fontsize=11,
        style="italic",
    )
    ax.axis("off")