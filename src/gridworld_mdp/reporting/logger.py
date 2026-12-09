"""Structured UTF-8 execution logging for GridWorld MDP and Model-Based RL runs."""

from __future__ import annotations

import logging
import platform
from datetime import UTC, datetime
from pathlib import Path

from gridworld_mdp.algorithms.common import QVISnapshot, VISnapshot
from gridworld_mdp.experiments.runner import FullExperimentBundle

__all__ = [
    "configure_file_logger",
    "write_execution_summary_log",
]


def configure_file_logger(log_path: Path, name: str = "gridworld_mdp") -> logging.Logger:
    """Create or reconfigure a UTF-8 file logger for runtime diagnostics."""
    destination = Path(log_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    resolved = destination.resolve()
    for existing in list(logger.handlers):
        if isinstance(existing, logging.FileHandler) and Path(existing.baseFilename) == resolved:
            return logger

    handler = logging.FileHandler(destination, mode="w", encoding="utf-8")
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(handler)
    return logger


def _select_v1_rows(snapshots: tuple[VISnapshot, ...]) -> list[VISnapshot]:
    """Select k=0..5 detailed rows, milestone iterations, and final converged row."""
    if not snapshots:
        return []

    selected_indices: set[int] = set()
    total = len(snapshots)
    for idx, snap in enumerate(snapshots):
        k = snap.iteration
        if k <= 5 or idx == total - 1 or (k % 10 == 0 and k < snapshots[-1].iteration):
            selected_indices.add(idx)

    return [snapshots[idx] for idx in sorted(selected_indices)]


def _select_v2_rows(snapshots: tuple[QVISnapshot, ...]) -> list[QVISnapshot]:
    """Select first 3 non-zero iterations (plus k=0) and last 5 iterations."""
    if not snapshots:
        return []

    total = len(snapshots)
    selected_indices: set[int] = set()
    for idx, snap in enumerate(snapshots):
        if snap.iteration <= 3:
            selected_indices.add(idx)
    for idx in range(max(0, total - 5), total):
        selected_indices.add(idx)

    return [snapshots[idx] for idx in sorted(selected_indices)]


def write_execution_summary_log(
    bundle: FullExperimentBundle,
    output_dir: Path,
) -> Path:
    """Write a structured plain-text execution summary to <output_dir>/logs/execution_summary.log."""
    log_path = Path(output_dir) / "logs" / "execution_summary.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = bundle.base_config
    grid = bundle.exact_model.grid
    timestamp_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    lines: list[str] = [
        "=" * 88,
        "AI GRIDWORLD MDP & MODEL-BASED RL — EXECUTION SUMMARY LOG",
        "=" * 88,
        f"Timestamp (UTC)          : {timestamp_utc}",
        f"Python Version           : {platform.python_version()}",
        f"Random Seed              : {cfg.seed}",
        f"Discount Factor (gamma)  : {cfg.env.gamma}",
        f"Transition Noise         : {cfg.env.noise}",
        f"Living Reward (Base)     : {cfg.env.living_reward}",
        f"Living Reward (Penalty)  : {bundle.living_penalty_config.env.living_reward}",
        f"Abs Tolerance (Delta_abs): {cfg.solver.abs_tol:.2e}",
        f"Rel Tolerance (Delta_rel): {cfg.solver.rel_tol_pct:.2e}%",
        f"Max Iterations           : {cfg.solver.max_iterations}",
        f"Mode B Samples / (s, a)  : {cfg.empirical.samples_per_sa:,}",
        f"Mode B Sampling Mode     : {cfg.empirical.sampling_mode}",
        f"Monte Carlo Episodes     : {cfg.monte_carlo.episodes:,}",
        f"Monte Carlo Max Steps    : {cfg.monte_carlo.max_steps}",
        f"Report Image Format      : {cfg.report.image_format}",
        "",
        "-" * 88,
        "1. VERSION 1 (STATE-VALUE ITERATION, MODE A EXACT MDP)",
        "-" * 88,
        (
            f"Status: {'CONVERGED' if bundle.exact_vi.converged else 'NOT CONVERGED'} "
            f"in {bundle.exact_vi.iterations} iterations"
        ),
        (
            f"{'Iter':>6} | {'V(1,1)':>10} | {'V(2,3)':>10} | {'V(3,2)':>10} | "
            f"{'V(3,3)':>10} | {'Delta_abs':>12} | {'Delta_rel(%)':>13} | {'Conv':>5}"
        ),
        "-" * 88,
    ]

    v1_rows = _select_v1_rows(bundle.exact_vi.snapshots)
    prev_k: int | None = None
    for snap in v1_rows:
        if prev_k is not None and snap.iteration > prev_k + 1:
            lines.append("   ...")
        m = snap.metrics
        lines.append(
            f"{snap.iteration:>6d} | "
            f"{snap.values[(1, 1)]:>10.6f} | "
            f"{snap.values[(2, 3)]:>10.6f} | "
            f"{snap.values[(3, 2)]:>10.6f} | "
            f"{snap.values[(3, 3)]:>10.6f} | "
            f"{m.max_abs_diff:>12.3e} | "
            f"{m.max_rel_diff_pct:>13.3e} | "
            f"{'YES' if m.converged else 'NO':>5}"
        )
        prev_k = snap.iteration

    lines.extend(
        [
            "",
            "-" * 88,
            "2. VERSION 2 (Q-VALUE ITERATION, MODE A EXACT MDP)",
            "-" * 88,
            (
                f"Status: {'CONVERGED' if bundle.exact_qvi.converged else 'NOT CONVERGED'} "
                f"in {bundle.exact_qvi.iterations} iterations"
            ),
            (
                f"{'Iter':>6} | {'maxQ(1,1)':>10} | {'a*(1,1)':>7} | {'maxQ(3,3)':>10} | "
                f"{'Delta_abs':>12} | {'Delta_rel(%)':>13} | {'Conv':>5}"
            ),
            "-" * 88,
        ]
    )

    v2_rows = _select_v2_rows(bundle.exact_qvi.snapshots)
    prev_q_k: int | None = None
    for snap in v2_rows:
        if prev_q_k is not None and snap.iteration > prev_q_k + 1:
            lines.append("   ...")
        m = snap.metrics
        start_act = str(snap.policy.get(grid.start, "-"))
        lines.append(
            f"{snap.iteration:>6d} | "
            f"{snap.derived_values[(1, 1)]:>10.6f} | "
            f"{start_act:>7} | "
            f"{snap.derived_values[(3, 3)]:>10.6f} | "
            f"{m.max_abs_diff:>12.3e} | "
            f"{m.max_rel_diff_pct:>13.3e} | "
            f"{'YES' if m.converged else 'NO':>5}"
        )
        prev_q_k = snap.iteration

    uniform_max_err = bundle.empirical_model.max_tp_error(bundle.exact_model)
    uniform_mean_err = bundle.empirical_model.mean_abs_tp_error(bundle.exact_model)
    uniform_v_err = abs(
        bundle.empirical_vi.final_values[grid.start] - bundle.exact_vi.final_values[grid.start]
    )
    rand_mean_err = bundle.random_traj_model.mean_abs_tp_error(bundle.exact_model)

    lines.extend(
        [
            "",
            "-" * 88,
            "3. MODE B (MODEL-BASED RL: TC -> TP ESTIMATION SUMMARY)",
            "-" * 88,
            (
                f"Uniform Sampling (N={bundle.empirical_model.samples_per_sa:,}/sa, "
                f"Total={bundle.empirical_model.total_non_terminal_samples:,}):"
            ),
            f"  Unvisited (s, a) pairs : {len(bundle.empirical_model.unvisited_pairs)}",
            f"  Max TP Error           : {uniform_max_err:.6f}",
            f"  Mean Abs TP Error      : {uniform_mean_err:.6f}",
            f"  |V*_emp(1,1)-V*(1,1)|  : {uniform_v_err:.6f}",
            (
                f"Random Trajectory Sampling (Total="
                f"{bundle.random_traj_model.total_non_terminal_samples:,}):"
            ),
            f"  Unvisited (s, a) pairs : {len(bundle.random_traj_model.unvisited_pairs)}",
            f"  Max TP Error           : {bundle.random_traj_max_tp_error:.6f}",
            f"  Mean Abs TP Error      : {rand_mean_err:.6f}",
            "",
            "-" * 88,
            "4. EXACT & MONTE CARLO MCR VERIFICATION VERDICT",
            "-" * 88,
            (
                f"Mode A Exact V1 vs V2    : "
                f"V*(1,1)={bundle.exact_mcr_check.v_start:.6f}, "
                f"maxQ*(1,1)={bundle.exact_mcr_check.q_start_max:.6f}, "
                f"diff={bundle.exact_mcr_check.start_abs_diff:.2e}, "
                f"max_all={bundle.exact_mcr_check.max_all_state_diff:.2e}, "
                f"policies_identical={bundle.exact_mcr_check.policies_identical} "
                f"=> {'PASS' if bundle.exact_mcr_check.passed else 'FAIL'}"
            ),
            (
                f"Mode B Empirical V1 vs V2: "
                f"V*(1,1)={bundle.empirical_mcr_check.v_start:.6f}, "
                f"maxQ*(1,1)={bundle.empirical_mcr_check.q_start_max:.6f}, "
                f"diff={bundle.empirical_mcr_check.start_abs_diff:.2e}, "
                f"max_all={bundle.empirical_mcr_check.max_all_state_diff:.2e}, "
                f"policies_identical={bundle.empirical_mcr_check.policies_identical} "
                f"=> {'PASS' if bundle.empirical_mcr_check.passed else 'FAIL'}"
            ),
            (
                f"Monte Carlo ({bundle.mc_eval.episodes:,} eps) : "
                f"mean={bundle.mc_eval.mean_return:.6f}, "
                f"99% CI=[{bundle.mc_eval.ci99_low:.6f}, {bundle.mc_eval.ci99_high:.6f}], "
                f"theoretical={bundle.mc_eval.theoretical_v_start:.6f}, "
                f"abs_err={bundle.mc_eval.abs_error:.6f}, "
                f"+1_rate={bundle.mc_eval.positive_terminal_rate * 100:.2f}%, "
                f"-1_rate={bundle.mc_eval.negative_terminal_rate * 100:.2f}% "
                f"=> {'PASS' if bundle.mc_eval.within_ci99 else 'FAIL'}"
            ),
        ]
    )

    overall_pass = (
        bundle.exact_mcr_check.passed
        and bundle.empirical_mcr_check.passed
        and bundle.mc_eval.within_ci99
    )
    lines.extend(
        [
            "=" * 88,
            f"OVERALL VERIFICATION VERDICT: {'PASS' if overall_pass else 'FAIL'}",
            "=" * 88,
            "",
        ]
    )

    log_path.write_text("\n".join(lines), encoding="utf-8")
    return log_path
