"""Analytical Matplotlib charts for gamma sensitivity, Mode B convergence, MC validation, and solvers."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from gridworld_mdp.algorithms.common import QVIResult, VIResult
from gridworld_mdp.experiments.gamma_analysis import GammaSweepResult
from gridworld_mdp.experiments.monte_carlo_eval import Z_99, MonteCarloResult
from gridworld_mdp.experiments.runner import EmpiricalSweepPoint
from gridworld_mdp.visualization.grid_plotter import (
    apply_publication_style,
    save_figure_dual,
)

__all__ = [
    "plot_convergence_curves",
    "plot_empirical_convergence",
    "plot_gamma_sensitivity",
    "plot_monte_carlo_validation",
]

PRIMARY_BLUE: str = "#1D4ED8"
ACCENT_ORANGE: str = "#D97706"
ACCENT_GREEN: str = "#15803D"
ACCENT_RED: str = "#B91C1C"
MUTED_GRAY: str = "#6B7280"


def plot_gamma_sensitivity(
    gamma_sweep: GammaSweepResult,
    output_root: Path,
) -> dict[str, Path]:
    """Plot convergence iterations (V1 & V2) and start-state optimal value V*(1,1) vs gamma."""
    if not gamma_sweep.entries:
        raise ValueError("gamma_sweep.entries must be non-empty.")

    apply_publication_style()
    gammas = np.array([e.gamma for e in gamma_sweep.entries], dtype=np.float64)
    vi_iters = np.array([e.vi_iterations for e in gamma_sweep.entries], dtype=np.float64)
    qvi_iters = np.array([e.qvi_iterations for e in gamma_sweep.entries], dtype=np.float64)
    v_starts = np.array([e.v_start for e in gamma_sweep.entries], dtype=np.float64)
    ref_gamma = float(gamma_sweep.reference_gamma)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), constrained_layout=True)

    # Left panel: Convergence Iterations vs gamma
    ax_left = axes[0]
    ax_left.plot(
        gammas,
        vi_iters,
        marker="o",
        linewidth=2.2,
        markersize=6.5,
        color=PRIMARY_BLUE,
        label="Value Iteration (V1)",
    )
    ax_left.plot(
        gammas,
        qvi_iters,
        marker="s",
        linestyle="--",
        linewidth=2.0,
        markersize=5.8,
        color=ACCENT_ORANGE,
        label="Q-Value Iteration (V2)",
    )
    ax_left.axvline(
        ref_gamma,
        color=ACCENT_RED,
        linestyle=":",
        linewidth=1.8,
        label=rf"Reference $\gamma^* = {ref_gamma:.1f}$",
    )
    ax_left.set_title("Convergence Iterations vs. Discount Factor")
    ax_left.set_xlabel(r"Discount Factor ($\gamma$)")
    ax_left.set_ylabel("Iterations to Convergence (K)")
    ax_left.grid(True, linestyle="--", alpha=0.35)
    ax_left.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB")

    # Right panel: Start-State Optimal Value V*(1,1) vs gamma
    ax_right = axes[1]
    ax_right.plot(
        gammas,
        v_starts,
        marker="o",
        linewidth=2.2,
        markersize=6.5,
        color=ACCENT_GREEN,
        label=r"Optimal Start Value $V^*(1,1)$",
    )
    ax_right.axvline(
        ref_gamma,
        color=ACCENT_RED,
        linestyle=":",
        linewidth=1.8,
        label=rf"Reference $\gamma^* = {ref_gamma:.1f}$",
    )
    ax_right.set_title(r"Start-State Optimal Value $V^*(1,1)$ vs. Discount Factor")
    ax_right.set_xlabel(r"Discount Factor ($\gamma$)")
    ax_right.set_ylabel(r"Start-State Value $V^*(1,1)$")
    ax_right.grid(True, linestyle="--", alpha=0.35)
    ax_right.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB")

    fig.suptitle(
        r"Discount Factor ($\gamma$) Sensitivity Analysis (Mode A Exact MDP)",
        fontsize=13.5,
        fontweight="bold",
    )
    return save_figure_dual(fig, output_root, "gamma_sensitivity")


def plot_empirical_convergence(
    empirical_sweep: Sequence[EmpiricalSweepPoint],
    output_root: Path,
) -> dict[str, Path]:
    """Plot log-scale transition probability error and V*(1,1) error vs samples per (s, a)."""
    if not empirical_sweep:
        raise ValueError("empirical_sweep must be non-empty.")

    apply_publication_style()
    samples = np.array([pt.samples_per_sa for pt in empirical_sweep], dtype=np.float64)
    tp_errors = np.maximum(
        np.array([pt.max_tp_error for pt in empirical_sweep], dtype=np.float64),
        1e-12,
    )
    v_errors = np.maximum(
        np.array([pt.v_start_error for pt in empirical_sweep], dtype=np.float64),
        1e-12,
    )

    fig, ax = plt.subplots(figsize=(8.6, 5.2), constrained_layout=True)
    ax.loglog(
        samples,
        tp_errors,
        marker="o",
        linewidth=2.2,
        markersize=6.8,
        color=PRIMARY_BLUE,
        label=r"$\max |TP_{\mathrm{emp}} - TP_{\mathrm{exact}}|$",
    )
    ax.loglog(
        samples,
        v_errors,
        marker="s",
        linewidth=2.2,
        markersize=6.5,
        color=ACCENT_ORANGE,
        label=r"$|V^*_{\mathrm{emp}}(1,1) - V^*_{\mathrm{exact}}(1,1)|$",
    )

    # Reference O(N^{-1/2}) statistical convergence rate anchored at the first point
    if len(samples) >= 2:
        ref_curve = tp_errors[0] * np.sqrt(samples[0] / samples)
        ax.loglog(
            samples,
            ref_curve,
            linestyle="--",
            linewidth=1.5,
            color=MUTED_GRAY,
            alpha=0.85,
            label=r"Reference Rate $O(N^{-1/2})$",
        )

    ax.set_title("Mode B Model-Based RL Estimation Error vs. Sample Size")
    ax.set_xlabel("Samples per Non-Terminal State-Action Pair (N)")
    ax.set_ylabel("Absolute Estimation Error (Log Scale)")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB")

    return save_figure_dual(fig, output_root, "empirical_tp_convergence")


def plot_monte_carlo_validation(
    mc_eval: MonteCarloResult,
    output_root: Path,
) -> dict[str, Path]:
    """Plot Monte Carlo running mean convergence (with 99% CI band) and return histogram."""
    if not mc_eval.episode_returns or not mc_eval.running_means:
        raise ValueError("mc_eval must contain non-empty episode_returns and running_means.")

    apply_publication_style()
    returns = np.asarray(mc_eval.episode_returns, dtype=np.float64)
    running_mean = np.asarray(mc_eval.running_means, dtype=np.float64)
    episodes = np.arange(1, len(returns) + 1, dtype=np.float64)

    # Compute running 99% confidence band from cumulative second moments
    cum_sq = np.cumsum(returns * returns)
    running_var = np.maximum((cum_sq / episodes) - (running_mean * running_mean), 0.0)
    running_se = np.sqrt(running_var / episodes)
    ci_half = Z_99 * running_se
    ci_low = running_mean - ci_half
    ci_high = running_mean + ci_half

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), constrained_layout=True)

    # Left panel: Running Mean vs Episode Count
    ax_left = axes[0]
    ax_left.fill_between(
        episodes,
        ci_low,
        ci_high,
        color=PRIMARY_BLUE,
        alpha=0.18,
        label="Running 99% Confidence Band",
    )
    ax_left.plot(
        episodes,
        running_mean,
        color=PRIMARY_BLUE,
        linewidth=2.0,
        label=f"Empirical Running Mean (Final = {mc_eval.mean_return:.4f})",
    )
    ax_left.axhline(
        mc_eval.theoretical_v_start,
        color=ACCENT_RED,
        linestyle="--",
        linewidth=1.9,
        label=rf"Theoretical $V^*(1,1) = {mc_eval.theoretical_v_start:.4f}$",
    )
    ax_left.set_title("Monte Carlo Running Mean Convergence")
    ax_left.set_xlabel("Episode Count")
    ax_left.set_ylabel("Mean Discounted Return G")
    ax_left.grid(True, linestyle="--", alpha=0.35)
    ax_left.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB", loc="best")

    # Right panel: Histogram of Episode Discounted Returns
    ax_right = axes[1]
    bins = min(35, max(10, int(np.sqrt(len(returns)))))
    ax_right.hist(
        returns,
        bins=bins,
        color="#60A5FA",
        edgecolor="#1E3A8A",
        alpha=0.78,
        linewidth=0.8,
    )
    ax_right.axvline(
        mc_eval.mean_return,
        color=PRIMARY_BLUE,
        linestyle="-",
        linewidth=2.0,
        label=f"Empirical Mean = {mc_eval.mean_return:.4f}",
    )
    ax_right.axvline(
        mc_eval.theoretical_v_start,
        color=ACCENT_RED,
        linestyle="--",
        linewidth=2.0,
        label=rf"Theoretical $V^*(1,1) = {mc_eval.theoretical_v_start:.4f}$",
    )
    ax_right.set_title("Distribution of Episode Discounted Returns")
    ax_right.set_xlabel("Discounted Episode Return G")
    ax_right.set_ylabel("Episode Frequency")
    ax_right.grid(True, linestyle="--", alpha=0.35)
    ax_right.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB", loc="upper left")

    summary_text = (
        f"Episodes: {mc_eval.episodes:,}\n"
        f"99% CI: [{mc_eval.ci99_low:.4f}, {mc_eval.ci99_high:.4f}]\n"
        f"Abs Error: {mc_eval.abs_error:.4f}\n"
        f"+1 Exit Rate: {mc_eval.positive_terminal_rate * 100:.2f}%\n"
        f"-1 Exit Rate: {mc_eval.negative_terminal_rate * 100:.2f}%"
    )
    ax_right.text(
        0.03,
        0.72,
        summary_text,
        transform=ax_right.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        color="#111827",
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "#F9FAFB",
            "edgecolor": "#9CA3AF",
            "linewidth": 0.9,
        },
    )

    fig.suptitle(
        r"Monte Carlo Policy Rollout Validation Against Theoretical $V^*(1,1)$",
        fontsize=13.5,
        fontweight="bold",
    )
    return save_figure_dual(fig, output_root, "monte_carlo_mcr_validation")


def plot_convergence_curves(
    exact_vi: VIResult,
    exact_qvi: QVIResult,
    output_root: Path,
) -> dict[str, Path]:
    """Plot semi-log absolute Bellman change Delta_abs over iterations for V1 and V2."""
    vi_snaps = [snap for snap in exact_vi.snapshots if snap.iteration >= 1]
    qvi_snaps = [snap for snap in exact_qvi.snapshots if snap.iteration >= 1]
    if not vi_snaps or not qvi_snaps:
        raise ValueError("Both exact_vi and exact_qvi must have at least one iteration k >= 1.")

    apply_publication_style()
    vi_iters = np.array([snap.iteration for snap in vi_snaps], dtype=np.int64)
    vi_diffs = np.maximum(
        np.array([snap.metrics.max_abs_diff for snap in vi_snaps], dtype=np.float64),
        1e-16,
    )
    qvi_iters = np.array([snap.iteration for snap in qvi_snaps], dtype=np.int64)
    qvi_diffs = np.maximum(
        np.array([snap.metrics.max_abs_diff for snap in qvi_snaps], dtype=np.float64),
        1e-16,
    )

    fig, ax = plt.subplots(figsize=(8.6, 5.2), constrained_layout=True)
    ax.semilogy(
        vi_iters,
        vi_diffs,
        linewidth=2.2,
        marker="o",
        markersize=3.8,
        markevery=max(1, len(vi_iters) // 18),
        color=PRIMARY_BLUE,
        label=f"Value Iteration V1 (K = {exact_vi.iterations})",
    )
    ax.semilogy(
        qvi_iters,
        qvi_diffs,
        linewidth=2.0,
        linestyle="--",
        marker="s",
        markersize=3.6,
        markevery=max(1, len(qvi_iters) // 18),
        color=ACCENT_ORANGE,
        label=f"Q-Value Iteration V2 (K = {exact_qvi.iterations})",
    )
    ax.axhline(
        1e-8,
        color=ACCENT_RED,
        linestyle=":",
        linewidth=1.8,
        label=r"Absolute Convergence Threshold ($10^{-8}$)",
    )

    ax.set_title(r"Bellman Optimality Convergence Trajectories ($\Delta_{\mathrm{abs}}$ vs. k)")
    ax.set_xlabel("Iteration (k)")
    ax.set_ylabel(r"Max Absolute Change $\Delta_{\mathrm{abs}}$ (Log Scale)")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB")

    return save_figure_dual(fig, output_root, "solver_convergence_curves")
