"""Publication-grade CS188-style 2D GridWorld value, policy, and Q-value visualizations."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.figure import Figure

from gridworld_mdp.algorithms.common import QVIResult, VIResult
from gridworld_mdp.env.grid_spec import (
    ACTIONS,
    EXIT_ACTION,
    Action,
    AnyAction,
    Coord,
    GridSpec,
)

__all__ = [
    "GRID_CMAP",
    "GRID_NORM",
    "apply_publication_style",
    "contrast_text_color",
    "plot_policy_comparison",
    "plot_q_grid_cs188",
    "plot_qvi_last5",
    "plot_value_grid",
    "plot_vi_first5_and_final",
    "save_figure_dual",
]

WALL_FACE_COLOR: str = "#374151"
WALL_EDGE_COLOR: str = "#111827"
CELL_EDGE_COLOR: str = "#4B5563"
OPTIMAL_HIGHLIGHT_COLOR: str = "#D97706"
CHANGED_POLICY_EDGE_COLOR: str = "#2563EB"

GRID_CMAP: mcolors.LinearSegmentedColormap = mcolors.LinearSegmentedColormap.from_list(
    "cs188_red_white_green",
    [
        (0.0, "#B91C1C"),
        (0.25, "#EF9A9A"),
        (0.5, "#FFFFFF"),
        (0.75, "#A5D6A7"),
        (1.0, "#15803D"),
    ],
    N=256,
)
GRID_NORM: mcolors.TwoSlopeNorm = mcolors.TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)

_ACTION_VECTORS: dict[Action, tuple[float, float]] = {
    "N": (0.0, 1.0),
    "S": (0.0, -1.0),
    "W": (-1.0, 0.0),
    "E": (1.0, 0.0),
}


def apply_publication_style() -> None:
    """Configure clean, consistent academic Matplotlib rcParams for headless rendering."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#374151",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.0,
            "figure.titlesize": 13.5,
            "figure.titleweight": "bold",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "svg.fonttype": "none",
        }
    )


def contrast_text_color(rgba: tuple[float, float, float, float]) -> str:
    """Return high-contrast white or near-black text color based on background luminance."""
    r, g, b = rgba[0], rgba[1], rgba[2]
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#FFFFFF" if luminance < 0.48 else "#111827"


def save_figure_dual(fig: Figure, output_root: Path, stem: str) -> dict[str, Path]:
    """Save a Matplotlib figure as both vector .svg and 300 DPI .png, then close it."""
    if not stem or not stem.strip():
        raise ValueError("Figure stem must be a non-empty string.")

    root = Path(output_root)
    svg_dir = root / "figures" / "svg"
    png_dir = root / "figures" / "png"
    svg_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)

    svg_path = svg_dir / f"{stem}.svg"
    png_path = png_dir / f"{stem}.png"

    try:
        fig.savefig(svg_path, format="svg", bbox_inches="tight")
        fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)

    return {"svg": svg_path, "png": png_path}


def _configure_grid_axes(ax: Axes, grid: GridSpec, title: str, *, compact: bool = False) -> None:
    """Configure outer axes with 1-based column/row labels and equal aspect ratio."""
    ax.set_xlim(0.0, float(grid.cols))
    ax.set_ylim(0.0, float(grid.rows))
    ax.set_aspect("equal")

    ax.set_xticks([c - 0.5 for c in range(1, grid.cols + 1)])
    ax.set_xticklabels([str(c) for c in range(1, grid.cols + 1)])
    ax.set_yticks([r - 0.5 for r in range(1, grid.rows + 1)])
    ax.set_yticklabels([str(r) for r in range(1, grid.rows + 1)])

    ax.tick_params(length=0, pad=5, labelsize=8.5 if compact else 10.0)
    ax.set_xlabel("Column (x)", fontsize=9.0 if compact else 10.5, labelpad=4)
    ax.set_ylabel("Row (y)", fontsize=9.0 if compact else 10.5, labelpad=4)
    ax.set_title(title, fontsize=10.0 if compact else 12.0, pad=8 if compact else 10)

    for spine in ax.spines.values():
        spine.set_edgecolor("#1F2937")
        spine.set_linewidth(1.4)


def _format_terminal_value(val: float) -> str:
    """Format terminal exit value cleanly with explicit sign when non-zero."""
    if abs(val) <= 1e-12:
        return "0.00"
    return f"{val:+.2f}"


def _draw_policy_arrow(
    ax: Axes,
    center_x: float,
    center_y: float,
    action: Action,
    color: str,
    *,
    compact: bool = False,
) -> None:
    """Draw a crisp directional policy arrow centered near (center_x, center_y)."""
    dx, dy = _ACTION_VECTORS[action]
    half_len = 0.13 if compact else 0.15
    start = (center_x - dx * half_len, center_y - dy * half_len)
    end = (center_x + dx * half_len, center_y + dy * half_len)

    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={
            "arrowstyle": "-|>,head_length=0.42,head_width=0.28",
            "color": color,
            "lw": 1.6 if compact else 2.1,
            "shrinkA": 0.0,
            "shrinkB": 0.0,
        },
        zorder=5,
    )


def _render_value_grid_ax(
    ax: Axes,
    grid: GridSpec,
    values: Mapping[Coord, float],
    policy: Mapping[Coord, Action | None],
    title: str,
    *,
    show_zero_arrows: bool = True,
    compact: bool = False,
    highlight_cells: set[Coord] | None = None,
) -> None:
    """Render a 2D state-value heatmap with optimal policy arrows onto an existing Axes."""
    _configure_grid_axes(ax, grid, title, compact=compact)
    highlighted = highlight_cells or set()

    for coord in grid.all_coords():
        ox, oy = grid.coord_to_cell_origin(coord)
        cx, cy = grid.coord_to_plot_xy(coord)

        if grid.is_wall(coord):
            wall_patch = patches.Rectangle(
                (ox, oy),
                1.0,
                1.0,
                facecolor=WALL_FACE_COLOR,
                edgecolor=WALL_EDGE_COLOR,
                linewidth=1.5,
                zorder=2,
            )
            ax.add_patch(wall_patch)
            ax.text(
                cx,
                cy,
                "WALL",
                ha="center",
                va="center",
                color="#FFFFFF",
                fontsize=9.5 if compact else 11.5,
                fontweight="bold",
                zorder=4,
            )
            ax.text(
                ox + 0.06,
                oy + 0.93,
                grid.coord_label(coord),
                ha="left",
                va="top",
                color="#D1D5DB",
                fontsize=6.5 if compact else 7.5,
                zorder=4,
            )
            continue

        val = float(values.get(coord, 0.0))
        clamped = float(np.clip(val, -1.0, 1.0))
        rgba = GRID_CMAP(GRID_NORM(clamped))
        text_color = contrast_text_color(rgba)
        muted_color = "#E5E7EB" if text_color == "#FFFFFF" else "#4B5563"

        cell_patch = patches.Rectangle(
            (ox, oy),
            1.0,
            1.0,
            facecolor=rgba,
            edgecolor=CELL_EDGE_COLOR,
            linewidth=1.1,
            zorder=2,
        )
        ax.add_patch(cell_patch)

        if grid.is_terminal(coord):
            inner_border = patches.Rectangle(
                (ox + 0.06, oy + 0.06),
                0.88,
                0.88,
                fill=False,
                edgecolor=text_color,
                linewidth=1.5 if compact else 1.9,
                zorder=3,
            )
            ax.add_patch(inner_border)
            ax.text(
                cx,
                cy + 0.11,
                _format_terminal_value(val),
                ha="center",
                va="center",
                color=text_color,
                fontsize=10.5 if compact else 13.0,
                fontweight="bold",
                zorder=4,
            )
            ax.text(
                cx,
                cy - 0.18,
                "EXIT",
                ha="center",
                va="center",
                color=text_color,
                fontsize=7.5 if compact else 9.0,
                fontweight="bold",
                bbox={
                    "boxstyle": "round,pad=0.18",
                    "facecolor": "none",
                    "edgecolor": text_color,
                    "linewidth": 0.9,
                },
                zorder=4,
            )
            ax.text(
                ox + 0.09,
                oy + 0.91,
                grid.coord_label(coord),
                ha="left",
                va="top",
                color=muted_color,
                fontsize=6.2 if compact else 7.2,
                zorder=4,
            )
            continue

        if coord in highlighted:
            hl_patch = patches.Rectangle(
                (ox + 0.03, oy + 0.03),
                0.94,
                0.94,
                fill=False,
                edgecolor=CHANGED_POLICY_EDGE_COLOR,
                linewidth=2.0,
                linestyle="--",
                zorder=4,
            )
            ax.add_patch(hl_patch)

        ax.text(
            ox + 0.06,
            oy + 0.93,
            grid.coord_label(coord),
            ha="left",
            va="top",
            color=muted_color,
            fontsize=6.5 if compact else 7.5,
            zorder=4,
        )

        if coord == grid.start:
            ax.text(
                ox + 0.94,
                oy + 0.93,
                "START",
                ha="right",
                va="top",
                color=muted_color,
                fontsize=5.8 if compact else 6.8,
                fontweight="bold",
                zorder=4,
            )

        action = policy.get(coord)
        draw_arrow = action is not None and (show_zero_arrows or abs(val) > 1e-12)
        val_str = f"{val:.3f}" if compact else f"{val:.4f}"

        if draw_arrow and action is not None:
            _draw_policy_arrow(ax, cx, cy + 0.16, action, text_color, compact=compact)
            ax.text(
                cx,
                cy - 0.22,
                val_str,
                ha="center",
                va="center",
                color=text_color,
                fontsize=8.5 if compact else 10.5,
                fontweight="bold",
                zorder=4,
            )
        else:
            ax.text(
                cx,
                cy,
                val_str,
                ha="center",
                va="center",
                color=text_color,
                fontsize=8.5 if compact else 10.5,
                fontweight="bold",
                zorder=4,
            )


def _add_grid_colorbar(
    fig: Figure,
    label: str,
    *,
    ax: Axes | list[Axes] | np.ndarray,
    shrink: float = 0.85,
) -> None:
    """Attach a shared [-1.0, 1.0] diverging colorbar to one or more GridWorld axes."""
    mappable = ScalarMappable(norm=GRID_NORM, cmap=GRID_CMAP)
    mappable.set_array([])
    cbar = fig.colorbar(mappable, ax=ax, shrink=shrink, pad=0.03, aspect=22)
    cbar.set_label(label, fontsize=10.0, fontweight="bold")
    cbar.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])


def plot_value_grid(
    grid: GridSpec,
    values: Mapping[Coord, float],
    policy: Mapping[Coord, Action | None],
    title: str,
    output_root: Path,
    stem: str,
    *,
    show_zero_arrows: bool = True,
) -> dict[str, Path]:
    """Render and dual-export a single 3x4 GridWorld state-value and policy diagram."""
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(7.2, 5.1))
    _render_value_grid_ax(
        ax=ax,
        grid=grid,
        values=values,
        policy=policy,
        title=title,
        show_zero_arrows=show_zero_arrows,
        compact=False,
    )
    _add_grid_colorbar(fig, "State Value V(s)", ax=ax, shrink=0.88)
    return save_figure_dual(fig, output_root, stem)


def plot_vi_first5_and_final(
    vi_result: VIResult,
    grid: GridSpec,
    output_root: Path,
) -> dict[str, dict[str, Path]]:
    """Save individual V1 grids for k=1..5 and final convergence, plus a 2x3 composite panel."""
    apply_publication_style()
    by_iter = {snap.iteration: snap for snap in vi_result.snapshots}
    final_snap = vi_result.snapshots[-1]

    saved: dict[str, dict[str, Path]] = {}
    panel_snaps = []

    for k in range(1, 6):
        snap = by_iter.get(k, final_snap)
        panel_snaps.append((snap, False, f"Iteration k = {snap.iteration}"))
        stem = f"v1_iter_{k:02d}"
        saved[stem] = plot_value_grid(
            grid=grid,
            values=snap.values,
            policy=snap.policy,
            title=f"Value Iteration (V1) — Iteration k = {snap.iteration}",
            output_root=output_root,
            stem=stem,
            show_zero_arrows=False,
        )

    final_title = f"Value Iteration (V1) — Converged (k = {final_snap.iteration})"
    saved["v1_converged"] = plot_value_grid(
        grid=grid,
        values=final_snap.values,
        policy=final_snap.policy,
        title=final_title,
        output_root=output_root,
        stem="v1_converged",
        show_zero_arrows=True,
    )
    panel_snaps.append((final_snap, True, f"Converged (k = {final_snap.iteration})"))

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.6), constrained_layout=True)
    for ax, (snap, show_zero, subtitle) in zip(axes.flat, panel_snaps, strict=True):
        _render_value_grid_ax(
            ax=ax,
            grid=grid,
            values=snap.values,
            policy=snap.policy,
            title=subtitle,
            show_zero_arrows=show_zero,
            compact=True,
        )

    _add_grid_colorbar(fig, "State Value V(s)", ax=axes, shrink=0.92)
    fig.suptitle(
        "Value Iteration (V1): First 5 Iterations and Converged Optimal Policy",
        fontsize=14.0,
        fontweight="bold",
    )
    saved["v1_first5_and_final_panel"] = save_figure_dual(
        fig, output_root, "v1_first5_and_final_panel"
    )
    return saved


def _inset_triangle(
    verts: list[tuple[float, float]],
    inset_frac: float = 0.14,
) -> list[tuple[float, float]]:
    """Shrink triangle vertices slightly toward their centroid for clean inner highlighting."""
    cx = sum(pt[0] for pt in verts) / 3.0
    cy = sum(pt[1] for pt in verts) / 3.0
    return [(x + inset_frac * (cx - x), y + inset_frac * (cy - y)) for x, y in verts]


def _render_q_grid_ax(
    ax: Axes,
    grid: GridSpec,
    q_values: Mapping[Coord, Mapping[AnyAction, float]],
    title: str,
    *,
    compact: bool = False,
) -> None:
    """Render a CS188-style 4-triangle Q-value GridWorld diagram onto an existing Axes."""
    _configure_grid_axes(ax, grid, title, compact=compact)

    for coord in grid.all_coords():
        ox, oy = grid.coord_to_cell_origin(coord)
        cx, cy = grid.coord_to_plot_xy(coord)

        if grid.is_wall(coord):
            wall_patch = patches.Rectangle(
                (ox, oy),
                1.0,
                1.0,
                facecolor=WALL_FACE_COLOR,
                edgecolor=WALL_EDGE_COLOR,
                linewidth=1.5,
                zorder=2,
            )
            ax.add_patch(wall_patch)
            ax.text(
                cx,
                cy,
                "WALL",
                ha="center",
                va="center",
                color="#FFFFFF",
                fontsize=9.5 if compact else 11.5,
                fontweight="bold",
                zorder=4,
            )
            continue

        state_q = q_values.get(coord, {})
        if grid.is_terminal(coord):
            q_exit = float(state_q.get(EXIT_ACTION, 0.0))
            clamped = float(np.clip(q_exit, -1.0, 1.0))
            rgba = GRID_CMAP(GRID_NORM(clamped))
            text_color = contrast_text_color(rgba)

            term_patch = patches.Rectangle(
                (ox, oy),
                1.0,
                1.0,
                facecolor=rgba,
                edgecolor=WALL_EDGE_COLOR,
                linewidth=1.4,
                zorder=2,
            )
            ax.add_patch(term_patch)
            inner_border = patches.Rectangle(
                (ox + 0.06, oy + 0.06),
                0.88,
                0.88,
                fill=False,
                edgecolor=text_color,
                linewidth=1.5 if compact else 1.9,
                zorder=3,
            )
            ax.add_patch(inner_border)
            ax.text(
                cx,
                cy,
                f"EXIT\n{_format_terminal_value(q_exit)}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=9.0 if compact else 11.0,
                fontweight="bold",
                zorder=4,
            )
            continue

        bl = (ox, oy)
        br = (ox + 1.0, oy)
        tr = (ox + 1.0, oy + 1.0)
        tl = (ox, oy + 1.0)
        center = (cx, cy)

        tri_geometry: dict[Action, tuple[list[tuple[float, float]], tuple[float, float]]] = {
            "N": ([tl, tr, center], (cx, oy + 0.81)),
            "S": ([bl, br, center], (cx, oy + 0.19)),
            "W": ([bl, tl, center], (ox + 0.22, cy)),
            "E": ([br, tr, center], (ox + 0.78, cy)),
        }

        action_vals: dict[Action, float] = {
            action: float(state_q.get(action, 0.0)) for action in ACTIONS
        }
        max_q = max(action_vals.values())

        for action in ACTIONS:
            verts, (tx, ty) = tri_geometry[action]
            q_val = action_vals[action]
            clamped = float(np.clip(q_val, -1.0, 1.0))
            rgba = GRID_CMAP(GRID_NORM(clamped))
            text_color = contrast_text_color(rgba)
            is_optimal = abs(q_val - max_q) <= 1e-12

            tri_patch = patches.Polygon(
                verts,
                closed=True,
                facecolor=rgba,
                edgecolor="#6B7280",
                linewidth=0.75,
                zorder=2,
            )
            ax.add_patch(tri_patch)

            if is_optimal:
                hl_verts = _inset_triangle(verts, inset_frac=0.12)
                hl_patch = patches.Polygon(
                    hl_verts,
                    closed=True,
                    fill=False,
                    edgecolor=OPTIMAL_HIGHLIGHT_COLOR,
                    linewidth=1.5 if compact else 2.0,
                    zorder=3,
                )
                ax.add_patch(hl_patch)

            ax.text(
                tx,
                ty,
                f"{q_val:.3f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=6.4 if compact else 8.0,
                fontweight="bold" if is_optimal else "normal",
                zorder=4,
            )

        outer_border = patches.Rectangle(
            (ox, oy),
            1.0,
            1.0,
            fill=False,
            edgecolor="#1F2937",
            linewidth=1.4,
            zorder=5,
        )
        ax.add_patch(outer_border)


def plot_q_grid_cs188(
    grid: GridSpec,
    q_values: Mapping[Coord, Mapping[AnyAction, float]],
    title: str,
    output_root: Path,
    stem: str,
) -> dict[str, Path]:
    """Render and dual-export a CS188-style 4-triangle Q-value GridWorld diagram."""
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    _render_q_grid_ax(ax=ax, grid=grid, q_values=q_values, title=title, compact=False)
    _add_grid_colorbar(fig, "Action Value Q(s, a)", ax=ax, shrink=0.88)
    return save_figure_dual(fig, output_root, stem)


def plot_qvi_last5(
    qvi_result: QVIResult,
    grid: GridSpec,
    output_root: Path,
) -> dict[str, dict[str, Path]]:
    """Save individual CS188 Q-grids for the last 5 iterations plus a 2x3 composite panel."""
    apply_publication_style()
    non_zero = [snap for snap in qvi_result.snapshots if snap.iteration >= 1]
    selected = non_zero[-5:] if non_zero else list(qvi_result.snapshots[-5:])

    saved: dict[str, dict[str, Path]] = {}
    for idx, snap in enumerate(selected, start=1):
        stem = f"v2_q_last5_{idx:02d}"
        saved[stem] = plot_q_grid_cs188(
            grid=grid,
            q_values=snap.q_values,
            title=f"Q-Value Iteration (V2) — Iteration k = {snap.iteration}",
            output_root=output_root,
            stem=stem,
        )

    fig, axes = plt.subplots(2, 3, figsize=(15.6, 9.0), constrained_layout=True)
    flat_axes = list(axes.flat)
    for ax, snap in zip(flat_axes[: len(selected)], selected, strict=True):
        subtitle = (
            f"Iteration k = {snap.iteration} (Final)"
            if snap.iteration == qvi_result.iterations
            else f"Iteration k = {snap.iteration}"
        )
        _render_q_grid_ax(
            ax=ax,
            grid=grid,
            q_values=snap.q_values,
            title=subtitle,
            compact=True,
        )

    for unused_ax in flat_axes[len(selected) :]:
        unused_ax.axis("off")

    if len(selected) < len(flat_axes):
        legend_ax = flat_axes[-1]
        final_snap = selected[-1]
        legend_text = (
            "CS188 4-Triangle Cell Key\n\n"
            "  Top Triangle:    North (N)\n"
            "  Bottom Triangle: South (S)\n"
            "  Left Triangle:   West  (W)\n"
            "  Right Triangle:  East  (E)\n\n"
            "Gold Inner Border + Bold:\n"
            "  Optimal Action argmax_a Q(s, a)\n\n"
            f"Converged Iteration: k = {final_snap.iteration}\n"
            f"Max Abs Diff: {final_snap.metrics.max_abs_diff:.2e}\n"
            f"Max Rel Diff: {final_snap.metrics.max_rel_diff_pct:.2e}%"
        )
        legend_ax.text(
            0.08,
            0.5,
            legend_text,
            ha="left",
            va="center",
            fontsize=9.5,
            family="DejaVu Sans",
            color="#111827",
            bbox={
                "boxstyle": "round,pad=0.7",
                "facecolor": "#F9FAFB",
                "edgecolor": "#9CA3AF",
                "linewidth": 1.1,
            },
            transform=legend_ax.transAxes,
        )

    _add_grid_colorbar(fig, "Action Value Q(s, a)", ax=axes, shrink=0.92)
    fig.suptitle(
        "Q-Value Iteration (V2): Final 5 Iterations Before Convergence",
        fontsize=14.0,
        fontweight="bold",
    )
    saved["v2_q_last5_panel"] = save_figure_dual(fig, output_root, "v2_q_last5_panel")
    return saved


def plot_policy_comparison(
    grid: GridSpec,
    base_vi: VIResult,
    penalty_vi: VIResult,
    output_root: Path,
) -> dict[str, Path]:
    """Compare baseline (living_reward = 0.0) vs penalty (living_reward = -0.03) policies."""
    apply_publication_style()
    changed_cells = {
        coord
        for coord in grid.non_terminal_coords()
        if base_vi.final_policy.get(coord) != penalty_vi.final_policy.get(coord)
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), constrained_layout=True)
    _render_value_grid_ax(
        ax=axes[0],
        grid=grid,
        values=base_vi.final_values,
        policy=base_vi.final_policy,
        title=f"Baseline (Living Reward = 0.00, k = {base_vi.iterations})",
        show_zero_arrows=True,
        compact=False,
        highlight_cells=changed_cells,
    )
    _render_value_grid_ax(
        ax=axes[1],
        grid=grid,
        values=penalty_vi.final_values,
        policy=penalty_vi.final_policy,
        title=f"Living Penalty (Living Reward = -0.03, k = {penalty_vi.iterations})",
        show_zero_arrows=True,
        compact=False,
        highlight_cells=changed_cells,
    )

    _add_grid_colorbar(fig, "State Value V*(s)", ax=axes, shrink=0.88)
    changed_summary = (
        ", ".join(grid.coord_label(c) for c in sorted(changed_cells)) if changed_cells else "None"
    )
    fig.suptitle(
        f"Optimal Value and Policy Comparison (Changed Cells Highlighted in Blue: {changed_summary})",
        fontsize=12.5,
        fontweight="bold",
    )
    return save_figure_dual(fig, output_root, "policy_living_reward_comparison")
