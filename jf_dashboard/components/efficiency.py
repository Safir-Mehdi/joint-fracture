"""
Efficiency analysis component.

Plots the trade-off between model size (params) and performance (F1).

- X-axis: Params (M), log-scale
- Y-axis: F1-score
- Each point is annotated with the model name
- Selected model is highlighted
- Pareto frontier (best trade-off models) drawn as dashed line
"""

from __future__ import annotations
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from jf_dashboard.styles import COLORS


# ═══════════════════════════════════════════════════════════════
# Pareto frontier helper
# ═══════════════════════════════════════════════════════════════
def _pareto_frontier(df: pd.DataFrame) -> list[tuple[float, float]]:
    """
    Return Pareto-optimal (params, f1) points.

    A point is Pareto-optimal if no other model has BOTH:
        - smaller or equal params AND
        - larger or equal F1
        (with at least one strict inequality).

    Returns list of (params, f1) sorted by params ascending.
    """
    if df.empty or "params_M" not in df.columns or "f1" not in df.columns:
        return []

    d = df.dropna(subset=["params_M", "f1"]).copy()
    if d.empty:
        return []

    d = d.sort_values(["params_M", "f1"], ascending=[True, False])

    frontier = []
    best_f1_so_far = -float("inf")
    for _, row in d.iterrows():
        if row["f1"] > best_f1_so_far:
            frontier.append((float(row["params_M"]), float(row["f1"])))
            best_f1_so_far = float(row["f1"])
    return frontier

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
# Main plot
# ═══════════════════════════════════════════════════════════════
def plot_efficiency(
    df: pd.DataFrame,
    selected_model: str = "__all__",
    split: str = ""
) -> plt.Figure:
    """
    Plot the params vs F1 trade-off.

    Args:
        df:             metrics DataFrame
        selected_model: "__all__" → no highlight; else highlight that model.

    Returns:
        matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=(10.5, 6.0), facecolor="white")
    ax.set_facecolor("white")

    if df.empty:
        _empty_panel(ax, "No data available")
        return fig

    d = df.dropna(subset=["params_M", "f1"]).copy()
    if d.empty:
        _empty_panel(ax, "No data with params + F1")
        return fig

    d = d.sort_values("params_M", ascending=True).reset_index(drop=True)
    has_selection = bool(selected_model and selected_model != "__all__")

    # Identify Pareto-optimal points
    frontier = _pareto_frontier(d)
    pareto_set = {(round(px, 6), round(py, 6)) for px, py in frontier}

    # ── Pareto frontier line & subtle shaded envelope ──
    if len(frontier) >= 2:
        fx = np.array([p[0] for p in frontier], dtype=float)
        fy = np.array([p[1] for p in frontier], dtype=float)

        ax.plot(
            fx,
            fy,
            linestyle="--",
            linewidth=1.8,
            color=COLORS["accent"],
            alpha=0.75,
            zorder=3,
        )
        ax.fill_between(
            fx,
            0.0,
            fy,
            color=COLORS["accent"],
            alpha=0.05,
            zorder=1,
        )

    # ── Scatter points ──
    for _, row in d.iterrows():
        m = str(row["model_name"])
        x = float(row["params_M"])
        y = float(row["f1"])
        is_selected = has_selection and m == selected_model
        is_pareto = (round(x, 6), round(y, 6)) in pareto_set

        if is_selected:
            ax.scatter(
                (x,),
                (y,),
                s=340,
                facecolors="none",
                edgecolors=COLORS["accent"],
                linewidths=1.8,
                alpha=0.45,
                zorder=5,
            )
            ax.scatter(
                (x,),
                (y,),
                c=(COLORS["accent"],),
                s=165,
                edgecolors="white",
                linewidths=1.8,
                zorder=6,
            )
        elif has_selection:
            ax.scatter(
                (x,),
                (y,),
                c=(COLORS["grid"],),
                s=85,
                edgecolors="white",
                linewidths=1.2,
                zorder=4,
            )
        else:
            point_color = COLORS["normal"] if is_pareto else COLORS["primary"]
            point_size = 135 if is_pareto else 95
            ax.scatter(
                (x,),
                (y,),
                c=(point_color,),
                s=point_size,
                edgecolors="white",
                linewidths=1.5,
                zorder=5 if is_pareto else 4,
            )

    # ── Collision-aware annotations ──
    log_x = np.log10(d["params_M"].to_numpy(dtype=float))
    y_vals = d["f1"].to_numpy(dtype=float)
    y_span = max(float(y_vals.max() - y_vals.min()), 0.1)

    # Fan-out offsets (dx, dy, ha) to keep tight clusters separated cleanly
    cluster_layouts = (
        (-10, 12, "right"),   # Up-left (e.g., resnet50)
        (12, 12, "left"),     # Up-right (e.g., convnext_tiny)
        (12, -16, "left"),    # Down-right (e.g., swin_tiny)
        (-10, -16, "right"),  # Down-left
    )
    cluster_counter = 0

    for idx, row in d.iterrows():
        m = str(row["model_name"])
        x = float(row["params_M"])
        y = float(row["f1"])
        is_selected = has_selection and m == selected_model
        is_dimmed = has_selection and not is_selected
        is_pareto = (round(x, 6), round(y, 6)) in pareto_set

        # Check if any other point is close in (log10(x), y) space
        dists = np.hypot((log_x - log_x[idx]) / 0.25, (y_vals - y) / (0.12 * y_span))
        has_neighbor = bool(np.any((dists > 0) & (dists < 1.35)))

        if has_neighbor:
            dx, dy, ha = cluster_layouts[cluster_counter % len(cluster_layouts)]
            cluster_counter += 1
        elif idx == 0:
            dx, dy, ha = (10, 10, "left")
        elif idx == len(d) - 1:
            dx, dy, ha = (-10, 10, "right")
        else:
            dx, dy, ha = (0, 11 if idx % 2 == 0 else -15, "center")

        if is_selected:
            label_text = f"{m}\n({x:.1f}M · F1 {y:.4f})"
            ax.annotate(
                label_text,
                xy=(x, y),
                xytext=(dx * 1.4, dy * 1.4),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color=COLORS["primary"],
                bbox=dict(
                    boxstyle="round,pad=0.35",
                    facecolor="white",
                    edgecolor=COLORS["accent"],
                    lw=1.1,
                    alpha=0.96,
                ),
                arrowprops=dict(
                    arrowstyle="->",
                    color=COLORS["accent"],
                    lw=1.1,
                    connectionstyle="arc3,rad=0.12",
                ),
                zorder=7,
            )
        else:
            arrow_cfg = (
                dict(arrowstyle="-", color=COLORS["grid"], lw=0.9, shrinkB=4)
                if has_neighbor
                else None
            )
            ax.annotate(
                m,
                xy=(x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=8.8,
                fontweight="semibold" if is_pareto else "normal",
                color=COLORS["muted"] if is_dimmed else COLORS["text"],
                arrowprops=arrow_cfg,
                zorder=6,
            )

    # ── Axes & Log Formatting ──
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda val, _: f"{val:g}M")
    )
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())

    # Generous padding so top-right legend and outer labels never collide
    ax.set_xlim(d["params_M"].min() * 0.60, d["params_M"].max() * 1.80)
    y_floor = max(0.0, float(d["f1"].min()) - 0.08)
    ax.set_ylim(y_floor, 1.05)

    split_clean = split.strip().lower()
    if split_clean in ("val", "validation"):
        y_label = "Validation F1-score"
    elif split_clean == "test":
        y_label = "Test F1-score"
    else:
        y_label = "F1-score"

    ax.tick_params(axis="both", labelsize=8.8, colors=COLORS["muted"], length=0, pad=6)
    ax.set_xlabel("Model Parameters (millions, log scale)", fontsize=9.8, color=COLORS["muted"], labelpad=8)
    ax.set_ylabel(y_label, fontsize=9.8, color=COLORS["muted"], labelpad=8)

    ax.set_title(
        "Model Efficiency: Parameters vs. F1-Score\n",
        loc="left",
        fontsize=12.5,
        fontweight="bold",
        color=COLORS["primary"],
        pad=8,
    )
    ax.text(
        0.0,
        1.015,
        "Top-left indicates higher accuracy with fewer parameters (Pareto-optimal)",
        transform=ax.transAxes,
        fontsize=8.8,
        color=COLORS["muted"],
    )

    ax.grid(True, which="major", linestyle="--", linewidth=0.7, color=COLORS["grid"], alpha=0.7)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.5, color=COLORS["grid"], alpha=0.4)
    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COLORS["grid"])
    ax.spines["bottom"].set_color(COLORS["grid"])

    # ── Clean Legend at Top Right ──
    legend_handles = []
    if not has_selection:
        legend_handles.extend((
            mlines.Line2D(
                (), (), color="white", marker="o", markersize=8,
                markerfacecolor=COLORS["normal"], label="Pareto-optimal model",
            ),
            mlines.Line2D(
                (), (), color="white", marker="o", markersize=7,
                markerfacecolor=COLORS["primary"], label="Standard model",
            ),
        ))
    if len(frontier) >= 2:
        legend_handles.append(
            mlines.Line2D(
                (), (), color=COLORS["accent"], linestyle="--", linewidth=1.8,
                label="Pareto frontier",
            )
        )

    if legend_handles:
        ax.legend(
            handles=legend_handles,
            loc="upper left",
            frameon=True,
            facecolor="white",
            edgecolor=COLORS["grid"],
            framealpha=0.95,
            fontsize=8.5,
        )

    fig.tight_layout(pad=1.6)
    return fig

