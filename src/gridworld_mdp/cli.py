"""Command-line interface entry point for gridworld-mdp-rl."""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from gridworld_mdp.algorithms.q_value_iteration import run_q_value_iteration
from gridworld_mdp.algorithms.value_iteration import run_value_iteration
from gridworld_mdp.config import (
    ReportConfig,
    ReportImageFormat,
    load_experiment_config,
    load_gamma_sweep_config,
)
from gridworld_mdp.env.exact_model import ExactMDPModel
from gridworld_mdp.env.grid_spec import DEFAULT_GRID, Coord
from gridworld_mdp.experiments.runner import run_all_experiments, verify_mcr_equivalence
from gridworld_mdp.reporting.exporters import export_all_artifacts
from gridworld_mdp.reporting.logger import write_execution_summary_log
from gridworld_mdp.reporting.report_builder import build_report
from gridworld_mdp.visualization.chart_plotter import (
    plot_convergence_curves,
    plot_empirical_convergence,
    plot_gamma_sensitivity,
    plot_monte_carlo_validation,
)
from gridworld_mdp.visualization.grid_plotter import (
    plot_policy_comparison,
    plot_qvi_last5,
    plot_vi_first5_and_final,
)

DEFAULT_BASE_CONFIG: Path = Path("configs/base_cs188.yaml")
DEFAULT_PENALTY_CONFIG: Path = Path("configs/living_penalty.yaml")
DEFAULT_GAMMA_CONFIG: Path = Path("configs/gamma_sweep.yaml")


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser with 'all' and 'verify' subcommands."""
    parser = argparse.ArgumentParser(
        prog="gridworld",
        description=(
            "Run CS188 GridWorld MDP (Mode A) and Model-Based RL (Mode B) experiments, "
            "generate dual-format figures, export tables/logs, and build report.md."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    all_parser = subparsers.add_parser(
        "all",
        help="Run all experiments, generate figures, export tables/logs, and build report.md.",
    )
    all_parser.add_argument(
        "--base-config",
        type=Path,
        default=DEFAULT_BASE_CONFIG,
        help="Path to the baseline CS188 YAML configuration file.",
    )
    all_parser.add_argument(
        "--penalty-config",
        type=Path,
        default=DEFAULT_PENALTY_CONFIG,
        help="Path to the living-reward penalty YAML configuration file.",
    )
    all_parser.add_argument(
        "--gamma-config",
        type=Path,
        default=DEFAULT_GAMMA_CONFIG,
        help="Path to the discount factor (gamma) sweep YAML configuration file.",
    )
    all_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional override for the output directory.",
    )
    all_parser.add_argument(
        "--image-format",
        choices=("svg", "png"),
        default=None,
        help="Optional override for report.md embedded figure format ('svg' or 'png').",
    )

    verify_parser = subparsers.add_parser(
        "verify",
        help="Run a fast Mode A exact V1/V2 and MCR consistency verification to stdout.",
    )
    verify_parser.add_argument(
        "--base-config",
        type=Path,
        default=DEFAULT_BASE_CONFIG,
        help="Path to the baseline CS188 YAML configuration file.",
    )

    return parser


def _run_all_command(args: argparse.Namespace) -> int:
    """Execute the full experiment, visualization, export, logging, and report pipeline."""
    base_config = load_experiment_config(args.base_config)
    penalty_config = load_experiment_config(args.penalty_config)
    gamma_config = load_gamma_sweep_config(args.gamma_config)

    output_dir: Path = (
        args.output_dir if args.output_dir is not None else base_config.report.output_dir
    )
    image_format: ReportImageFormat = (
        args.image_format if args.image_format is not None else base_config.report.image_format
    )

    effective_report_cfg = ReportConfig(image_format=image_format, output_dir=output_dir)
    effective_base_cfg = replace(base_config, report=effective_report_cfg)

    bundle = run_all_experiments(
        base_config=effective_base_cfg,
        penalty_config=penalty_config,
        gamma_config=gamma_config,
    )
    grid = bundle.exact_model.grid

    # Generate all dual-format (.svg + 300 DPI .png) figures
    plot_vi_first5_and_final(bundle.exact_vi, grid, output_dir)
    plot_qvi_last5(bundle.exact_qvi, grid, output_dir)
    plot_convergence_curves(bundle.exact_vi, bundle.exact_qvi, output_dir)
    plot_empirical_convergence(bundle.empirical_sweep, output_dir)
    plot_gamma_sensitivity(bundle.gamma_sweep, output_dir)
    plot_policy_comparison(grid, bundle.exact_vi, bundle.living_penalty_vi, output_dir)
    plot_monte_carlo_validation(bundle.mc_eval, output_dir)

    # Export all tables, matrices, JSON summary, config snapshot, execution log, and report.md
    artifacts = export_all_artifacts(bundle, output_dir)
    log_path = write_execution_summary_log(bundle, output_dir)
    report_path = build_report(bundle, artifacts, output_dir, image_format=image_format)

    overall_pass = (
        bundle.exact_mcr_check.passed
        and bundle.empirical_mcr_check.passed
        and bundle.mc_eval.within_ci99
    )

    print("GridWorld MDP & Model-Based RL Pipeline Complete")
    print(f"  Output Directory : {output_dir}")
    print(f"  Report Markdown  : {report_path}")
    print(f"  Execution Log    : {log_path}")
    print(f"  Summary JSON     : {artifacts.summary_json}")
    print(f"  Image Format     : {image_format}")
    print(
        f"  Mode A Exact MCR : V*(1,1)={bundle.exact_mcr_check.v_start:.6f}, "
        f"maxQ*(1,1)={bundle.exact_mcr_check.q_start_max:.6f} "
        f"[{'PASS' if bundle.exact_mcr_check.passed else 'FAIL'}]"
    )
    print(
        f"  Mode B Emp MCR   : V*(1,1)={bundle.empirical_mcr_check.v_start:.6f}, "
        f"maxQ*(1,1)={bundle.empirical_mcr_check.q_start_max:.6f} "
        f"[{'PASS' if bundle.empirical_mcr_check.passed else 'FAIL'}]"
    )
    print(
        f"  Monte Carlo MCR  : mean={bundle.mc_eval.mean_return:.6f}, "
        f"99% CI=[{bundle.mc_eval.ci99_low:.6f}, {bundle.mc_eval.ci99_high:.6f}] "
        f"[{'PASS' if bundle.mc_eval.within_ci99 else 'FAIL'}]"
    )
    print(f"  Overall Verdict  : {'PASS' if overall_pass else 'FAIL'}")
    return 0


def _run_verify_command(args: argparse.Namespace) -> int:
    """Execute a fast exact Mode A V1/V2 & MCR consistency verification summary to stdout."""
    base_config = load_experiment_config(args.base_config)
    grid = DEFAULT_GRID
    exact_model = ExactMDPModel.from_env_config(base_config.env, grid=grid)

    vi_res = run_value_iteration(
        model=exact_model,
        gamma=base_config.env.gamma,
        abs_tol=base_config.solver.abs_tol,
        rel_tol_pct=base_config.solver.rel_tol_pct,
        max_iterations=base_config.solver.max_iterations,
    )
    qvi_res = run_q_value_iteration(
        model=exact_model,
        gamma=base_config.env.gamma,
        abs_tol=base_config.solver.abs_tol,
        rel_tol_pct=base_config.solver.rel_tol_pct,
        max_iterations=base_config.solver.max_iterations,
    )
    mcr = verify_mcr_equivalence(
        grid=grid,
        vi_result=vi_res,
        qvi_result=qvi_res,
        tol=base_config.solver.abs_tol,
    )

    golden_passed = True
    is_default = (
        math.isclose(base_config.env.gamma, 0.9, abs_tol=1e-12)
        and math.isclose(base_config.env.noise, 0.2, abs_tol=1e-12)
        and math.isclose(base_config.env.living_reward, 0.0, abs_tol=1e-12)
    )
    if is_default:
        vi_by_iter = {snap.iteration: snap for snap in vi_res.snapshots}
        qvi_by_iter = {snap.iteration: snap for snap in qvi_res.snapshots}
        expected_targets: list[tuple[int, Coord, float]] = [
            (1, (4, 3), 1.0),
            (1, (4, 2), -1.0),
            (2, (3, 3), 0.72),
            (3, (3, 3), 0.7848),
            (3, (2, 3), 0.5184),
            (3, (3, 2), 0.4284),
        ]
        for k, coord, expected in expected_targets:
            v1_ok = k in vi_by_iter and math.isclose(
                vi_by_iter[k].values[coord], expected, abs_tol=1e-12
            )
            v2_ok = k in qvi_by_iter and math.isclose(
                qvi_by_iter[k].derived_values[coord], expected, abs_tol=1e-12
            )
            if not (v1_ok and v2_ok):
                golden_passed = False

    passed = mcr.passed and golden_passed
    print("GridWorld Exact Mode A Verification Summary")
    print(f"  Config              : {args.base_config}")
    print(
        f"  V1 (Value Iter)     : converged={vi_res.converged}, "
        f"iterations={vi_res.iterations}, V*(1,1)={mcr.v_start:.6f}"
    )
    print(
        f"  V2 (Q-Value Iter)   : converged={qvi_res.converged}, "
        f"iterations={qvi_res.iterations}, max_a Q*(1,1,a)={mcr.q_start_max:.6f}"
    )
    print(f"  Start Abs Diff      : {mcr.start_abs_diff:.2e}")
    print(f"  Max All-State Diff  : {mcr.max_all_state_diff:.2e}")
    print(f"  Policies Identical  : {mcr.policies_identical}")
    if is_default:
        print(f"  CS188 k=1,2,3 Check : {'PASS' if golden_passed else 'FAIL'}")
    print(f"  Verification Status : {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the GridWorld CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "all":
        return _run_all_command(args)
    if args.command == "verify":
        return _run_verify_command(args)
    raise ValueError(f"Unsupported command: {args.command!r}.")


if __name__ == "__main__":
    raise SystemExit(main())
