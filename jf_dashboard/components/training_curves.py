"""
Training curves component.

Shows two panels for a selected model:
    - Left:  Loss curves (train vs val) per epoch
    - Right: Validation F1 curve with best-epoch marker

When `selected_model == "__all__"`, shows the curves for the best model
(highest F1) in the current metrics DataFrame.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from jf_dashboard.data_loader import (
    EXPERIMENTS_DIR,
    list_runs,
    load_history,
    _get_model_name,
)
from jf_dashboard.styles import COLORS

# ═══════════════════════════════════════════════════════════════
# Internal helpers
# ═══════════════════════════════════════════════════════════════
def _find_run_for_model(model_name: str) -> Path | None:
    """Find the run directory for a given model (first match)."""
    for run_dir in list_runs():
        if _get_model_name(run_dir) == model_name:
            return run_dir
    return None

def _resolve_target_model(df: pd.DataFrame, selected_model: str) -> str | None:
    """Determine which model to show curves for."""
    if df.empty:
        return None
    if selected_model and selected_model != "__all__":
        return selected_model
    # Best model by F1
    if "f1" in df.columns:
        best_idx = df["f1"].idxmax()
        return str(df.loc[best_idx, "model_name"])
    return None

def _style_curve_axis(
    ax: plt.Axes,
    xlabel: str,
    ylabel: str,
    title: str,
    subtitle: str,
) -> None:
    """Apply clean, modern styling consistent across dashboard charts."""
    ax.set_facecolor("white")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.tick_params(axis="both", labelsize=8.5, colors=COLORS["muted"], length=0, pad=6)

    ax.set_xlabel(xlabel, fontsize=9.5, color=COLORS["muted"], labelpad=8)
    ax.set_ylabel(ylabel, fontsize=9.5, color=COLORS["muted"], labelpad=8)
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

    ax.grid(True, linestyle="--", linewidth=0.7, color=COLORS["grid"], alpha=0.65)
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


# ═══════════════════════════════════════════════════════════════
# Main function
# ═══════════════════════════════════════════════════════════════
def plot_training_curves(
    df: pd.DataFrame,
    selected_model: str = "__all__",
) -> plt.Figure:
    """
    Plot training curves for the selected (or best) model.

    Args:
        df:             metrics DataFrame (for picking the best model when __all__)
        selected_model: "__all__" → best model by F1; else specific model.

    Returns:
        matplotlib Figure with 2 subplots (Loss | F1).
    """
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), facecolor="white")
    ax_loss, ax_f1 = axes

    # ── Resolve which model to show ──
    target = _resolve_target_model(df, selected_model)
    if target is None:
        _empty_panel(ax_loss, "No model selected")
        _empty_panel(ax_f1, "No model selected")
        fig.tight_layout()
        return fig

    run_dir = _find_run_for_model(target)
    if run_dir is None:
        _empty_panel(ax_loss, f"Run not found for '{target}'")
        _empty_panel(ax_f1, f"Run not found for '{target}'")
        fig.tight_layout()
        return fig

    history = load_history(run_dir)
    if not history or "epoch" not in history:
        _empty_panel(ax_loss, "No history available")
        _empty_panel(ax_f1, "No history available")
        fig.tight_layout()
        return fig

    epochs = np.asarray(history["epoch"])
    marker_step = max(1, len(epochs) // 18)  # Keep markers clean on long runs

    # ── Subtitle numbers (for figure header) ──
    final_f1 = history.get("val_f1", [None])[-1] if history.get("val_f1") else None
    best_f1 = max(history["val_f1"]) if history.get("val_f1") else None
    best_epoch = (
        epochs[int(np.argmax(history["val_f1"]))]
        if history.get("val_f1")
        else None
    )

    # ═══════════════════════════════════════════════════════════
    # LEFT — Loss curves
    # ═══════════════════════════════════════════════════════════
    if "train_loss" in history and "val_loss" in history:
        train_loss = np.asarray(history["train_loss"], dtype=float)
        val_loss = np.asarray(history["val_loss"], dtype=float)

        ax_loss.plot(
            epochs,
            train_loss,
            label="Train loss",
            color=COLORS["accent"],
            lw=2.2,
            marker="o",
            markersize=3.8,
            markevery=marker_step,
            zorder=4,
        )
        ax_loss.plot(
            epochs,
            val_loss,
            label="Validation loss",
            color=COLORS["fractured"],
            lw=2.2,
            marker="s",
            markersize=3.6,
            markevery=marker_step,
            zorder=4,
        )

        # Subtle shaded generalization gap between train and val loss
        ax_loss.fill_between(
            epochs,
            train_loss,
            val_loss,
            color=COLORS["fractured"],
            alpha=0.07,
            zorder=2,
        )

        # Synced best-epoch reference line
        if best_epoch is not None:
            ax_loss.axvline(
                best_epoch,
                color=COLORS["muted"],
                linestyle="--",
                lw=1.0,
                alpha=0.55,
                zorder=3,
            )

        _style_curve_axis(
            ax_loss,
            xlabel="Epoch",
            ylabel="Loss",
            title="Training vs Validation Loss",
            subtitle="Shaded region highlights generalization gap",
        )
        ax_loss.legend(
            loc="upper right",
            frameon=True,
            facecolor="white",
            edgecolor=COLORS["grid"],
            framealpha=0.92,
            fontsize=8.5,
        )
    else:
        _empty_panel(ax_loss, "No loss data")

    # ═══════════════════════════════════════════════════════════
    # RIGHT — Val F1 curve
    # ═══════════════════════════════════════════════════════════
    if "val_f1" in history:
        val_f1 = np.asarray(history["val_f1"], dtype=float)

        ax_f1.plot(
            epochs,
            val_f1,
            label="Validation F1",
            color=COLORS["normal"],
            lw=2.3,
            marker="o",
            markersize=3.8,
            markevery=marker_step,
            zorder=4,
        )
        ax_f1.fill_between(
            epochs,
            0.0,
            val_f1,
            color=COLORS["normal"],
            alpha=0.08,
            zorder=2,
        )

        if best_f1 is not None and best_epoch is not None:
            ax_f1.axvline(
                best_epoch,
                color=COLORS["muted"],
                linestyle="--",
                lw=1.0,
                alpha=0.6,
                zorder=3,
            )
            ax_f1.scatter(
                (best_epoch,),
                (best_f1,),
                color=COLORS["accent"],
                s=90,
                zorder=6,
                edgecolor="white",
                linewidth=1.8,
                label=f"Best F1: {best_f1:.4f} (ep {best_epoch})",
            )

            is_near_right = best_epoch > epochs[0] + 0.72 * (epochs[-1] - epochs[0])
            offset_x = -12 if is_near_right else 12
            align_h = "right" if is_near_right else "left"

            ax_f1.annotate(
                f"Best: {best_f1:.4f}\n(Epoch {best_epoch})",
                xy=(best_epoch, best_f1),
                xytext=(offset_x, -26 if best_f1 > 0.85 else 16),
                textcoords="offset points",
                ha=align_h,
                fontsize=8.2,
                fontweight="bold",
                color=COLORS["primary"],
                bbox=dict(
                    boxstyle="round,pad=0.35",
                    facecolor="white",
                    edgecolor=COLORS["accent"],
                    lw=1.0,
                    alpha=0.95,
                ),
                arrowprops=dict(
                    arrowstyle="->",
                    color=COLORS["accent"],
                    lw=1.1,
                    connectionstyle="arc3,rad=0.15",
                ),
                zorder=7,
            )

        _style_curve_axis(
            ax_f1,
            xlabel="Epoch",
            ylabel="F1-score",
            title="Validation F1 Trajectory",
            subtitle="Peak checkpoint marked for inference selection",
        )
        ax_f1.set_ylim(0.0, 1.06)
        ax_f1.legend(
            loc="lower right",
            frameon=True,
            facecolor="white",
            edgecolor=COLORS["grid"],
            framealpha=0.92,
            fontsize=8.5,
        )
    else:
        _empty_panel(ax_f1, "No F1 data")

    # ── Clean figure header with metadata ──
    meta_parts = [f"Model: {target}"]
    if final_f1 is not None:
        meta_parts.append(f"Final F1: {final_f1:.4f}")
    if best_f1 is not None:
        meta_parts.append(f"Best F1: {best_f1:.4f} (Epoch {best_epoch})")

    fig.suptitle(
        "   •   ".join(meta_parts),
        fontsize=12.5,
        fontweight="bold",
        color=COLORS["primary"],
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94), pad=1.6, w_pad=2.8)
    return fig