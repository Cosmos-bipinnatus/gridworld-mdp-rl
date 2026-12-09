"""Headless Matplotlib visualization utilities for GridWorld heatmaps and analytical charts."""

from __future__ import annotations

from gridworld_mdp.visualization.chart_plotter import (
    plot_convergence_curves,
    plot_empirical_convergence,
    plot_gamma_sensitivity,
    plot_monte_carlo_validation,
)
from gridworld_mdp.visualization.grid_plotter import (
    GRID_CMAP,
    GRID_NORM,
    apply_publication_style,
    contrast_text_color,
    plot_policy_comparison,
    plot_q_grid_cs188,
    plot_qvi_last5,
    plot_value_grid,
    plot_vi_first5_and_final,
    save_figure_dual,
)

__all__ = [
    "GRID_CMAP",
    "GRID_NORM",
    "apply_publication_style",
    "contrast_text_color",
    "plot_convergence_curves",
    "plot_empirical_convergence",
    "plot_gamma_sensitivity",
    "plot_monte_carlo_validation",
    "plot_policy_comparison",
    "plot_q_grid_cs188",
    "plot_qvi_last5",
    "plot_value_grid",
    "plot_vi_first5_and_final",
    "save_figure_dual",
]
