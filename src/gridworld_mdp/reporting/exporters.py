"""Structured CSV, Markdown, JSON, and YAML exporters for GridWorld experiments."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gridworld_mdp.algorithms.common import QVIResult, VIResult
from gridworld_mdp.config import config_to_dict, save_config_snapshot
from gridworld_mdp.env.grid_spec import ACTIONS, EXIT_ACTION, Action, Coord, GridSpec
from gridworld_mdp.experiments.gamma_analysis import GammaSweepResult
from gridworld_mdp.experiments.monte_carlo_eval import MonteCarloResult
from gridworld_mdp.experiments.runner import (
    EmpiricalSweepPoint,
    FullExperimentBundle,
    MCRVerificationResult,
)

__all__ = [
    "ExportedArtifacts",
    "export_all_artifacts",
    "format_markdown_table",
    "render_matrix_markdown",
]

MATRIX_FOOTNOTE: str = (
    "*Note: Wall cell `(2,2)` (index 5) is impassable and has `0` / `0.0000` across all "
    "directional actions `{N, S, W, E}`. Terminal states `(4,2)` (index 7, exit reward `-1.0`) "
    "and `(4,3)` (index 11, exit reward `+1.0`) exclusively execute the deterministic `EXIT` "
    "action into the absorbing state, so their directional `{N, S, W, E}` rows are `0` / `0.0000`.*"
)


@dataclass(frozen=True)
class ExportedArtifacts:
    """Paths to all exported CSV, Markdown, JSON, and YAML artifacts."""

    tables_dir: Path
    data_dir: Path
    exact_tp_csv: dict[Action, Path]
    exact_tp_md: dict[Action, Path]
    empirical_tc_csv: dict[Action, Path]
    empirical_tc_md: dict[Action, Path]
    empirical_tp_csv: dict[Action, Path]
    empirical_tp_md: dict[Action, Path]
    v1_summary_csv: Path
    v1_summary_md: Path
    v2_q_table_csv: Path
    v2_q_table_md: Path
    gamma_sweep_csv: Path
    gamma_sweep_md: Path
    empirical_sweep_csv: Path
    empirical_sweep_md: Path
    mcr_summary_csv: Path
    mcr_summary_md: Path
    living_reward_csv: Path
    living_reward_md: Path
    summary_json: Path
    config_yaml: Path


def format_markdown_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    alignments: Sequence[str] | None = None,
) -> str:
    """Format a GitHub/Pandoc-compatible Markdown pipe table without external dependencies."""
    if not headers:
        raise ValueError("headers must be non-empty.")

    col_count = len(headers)
    if alignments is None:
        align_tokens = ["---"] * col_count
    else:
        if len(alignments) != col_count:
            raise ValueError("alignments length must match headers length.")
        align_map = {"left": ":---", "center": ":---:", "right": "---:"}
        align_tokens = [align_map.get(item, "---") for item in alignments]

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(align_tokens) + " |",
    ]
    for row in rows:
        if len(row) != col_count:
            raise ValueError(f"Row length {len(row)} does not match header length {col_count}.")
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def _annotated_row_label(grid: GridSpec, coord: Coord) -> str:
    """Return a coordinate label annotated with WALL or TERMINAL role for Markdown matrices."""
    base = grid.coord_label(coord)
    if grid.is_wall(coord):
        return f"{base} [WALL]"
    if grid.is_terminal(coord):
        return f"{base} [TERMINAL (EXIT-ONLY)]"
    return base


def _state_role_label(grid: GridSpec, coord: Coord) -> str:
    """Return a concise academic English role label for a reachable state."""
    if coord == grid.start:
        return "Start"
    if grid.is_terminal(coord):
        reward = grid.terminals[coord]
        return f"Terminal ({reward:+.1f})"
    return "Non-Terminal"


def _write_text_utf8(path: Path, content: str) -> Path:
    """Write UTF-8 text ensuring parent directories exist and trailing newline is present."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = content if content.endswith("\n") else f"{content}\n"
    path.write_text(text, encoding="utf-8")
    return path


def _export_matrix_pair(
    matrix: np.ndarray,
    grid: GridSpec,
    *,
    title: str,
    csv_path: Path,
    md_path: Path,
    is_integer: bool,
) -> tuple[Path, Path]:
    """Export a 12x12 TC or TP matrix to both UTF-8 CSV and annotated UTF-8 Markdown."""
    coords = grid.all_coords()
    labels = [grid.coord_label(c) for c in coords]

    df = pd.DataFrame(matrix, index=labels, columns=labels)
    df.index.name = "State"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if is_integer:
        df.astype(np.int64).to_csv(csv_path, encoding="utf-8")
    else:
        df.to_csv(csv_path, encoding="utf-8", float_format="%.6f")

    md_content = render_matrix_markdown(
        matrix=matrix,
        grid=grid,
        title=title,
        is_integer=is_integer,
    )
    _write_text_utf8(md_path, md_content)
    return csv_path, md_path


def render_matrix_markdown(
    matrix: np.ndarray,
    grid: GridSpec,
    *,
    title: str | None = None,
    is_integer: bool = False,
) -> str:
    """Render a 12x12 TC or TP matrix as an annotated Pandoc-ready Markdown table."""
    coords = grid.all_coords()
    col_labels = [grid.coord_label(c) for c in coords]
    headers = ["From \\ To", *col_labels]
    alignments = ["left", *(["right"] * len(col_labels))]

    rows: list[list[str]] = []
    for row_idx, coord in enumerate(coords):
        row_label = _annotated_row_label(grid, coord)
        if is_integer:
            formatted = [f"{int(matrix[row_idx, col_idx])}" for col_idx in range(len(coords))]
        else:
            formatted = [f"{float(matrix[row_idx, col_idx]):.4f}" for col_idx in range(len(coords))]
        rows.append([row_label, *formatted])

    table_md = format_markdown_table(headers, rows, alignments=alignments)
    parts: list[str] = []
    if title:
        parts.append(f"### {title}\n")
    parts.append(table_md)
    parts.append("")
    parts.append(MATRIX_FOOTNOTE)
    return "\n".join(parts)


def _export_v1_summary(
    vi_result: VIResult,
    grid: GridSpec,
    tables_dir: Path,
) -> tuple[Path, Path]:
    """Export V1 first-5 iterations plus final converged state values and optimal policy."""
    by_iter = {snap.iteration: snap for snap in vi_result.snapshots}
    final_snap = vi_result.snapshots[-1]
    k_cols = [1, 2, 3, 4, 5]

    records: list[dict[str, Any]] = []
    md_rows: list[list[str]] = []
    for coord in grid.reachable_coords():
        label = grid.coord_label(coord)
        role = _state_role_label(grid, coord)
        policy_act = (
            EXIT_ACTION if grid.is_terminal(coord) else str(vi_result.final_policy.get(coord, "-"))
        )

        record: dict[str, Any] = {"State": label, "Role": role}
        md_row = [label, role]
        for k in k_cols:
            snap = by_iter.get(k, final_snap)
            val = float(snap.values[coord])
            record[f"k={k}"] = val
            md_row.append(f"{val:.4f}")

        final_val = float(vi_result.final_values[coord])
        final_col = f"V*(s) (k={vi_result.iterations})"
        record[final_col] = final_val
        record["pi*(s)"] = policy_act
        records.append(record)

        md_row.append(f"{final_val:.6f}")
        md_row.append(policy_act)
        md_rows.append(md_row)

    csv_path = tables_dir / "v1_first5_and_final.csv"
    md_path = tables_dir / "v1_first5_and_final.md"
    pd.DataFrame(records).to_csv(csv_path, index=False, encoding="utf-8", float_format="%.6f")

    headers = [
        "State",
        "Role",
        "k=1",
        "k=2",
        "k=3",
        "k=4",
        "k=5",
        f"V*(s) (k={vi_result.iterations})",
        "pi*(s)",
    ]
    alignments = ["left", "left", "right", "right", "right", "right", "right", "right", "center"]
    md_text = format_markdown_table(headers, md_rows, alignments=alignments)
    _write_text_utf8(md_path, md_text)
    return csv_path, md_path


def _export_v2_q_table(
    qvi_result: QVIResult,
    grid: GridSpec,
    tables_dir: Path,
) -> tuple[Path, Path]:
    """Export V2 final Q-table across all 9 non-terminal states x {N, S, W, E} + max Q* + a*."""
    records: list[dict[str, Any]] = []
    md_rows: list[list[str]] = []

    for coord in grid.non_terminal_coords():
        label = grid.coord_label(coord)
        q_map = qvi_result.final_q_values[coord]
        q_n = float(q_map["N"])
        q_s = float(q_map["S"])
        q_w = float(q_map["W"])
        q_e = float(q_map["E"])
        max_q = float(qvi_result.final_values[coord])
        best_act = str(qvi_result.final_policy[coord])

        records.append(
            {
                "State": label,
                "Q*(s,N)": q_n,
                "Q*(s,S)": q_s,
                "Q*(s,W)": q_w,
                "Q*(s,E)": q_e,
                "max_a Q*(s,a)": max_q,
                "a*": best_act,
            }
        )
        md_rows.append(
            [
                label,
                f"{q_n:.6f}",
                f"{q_s:.6f}",
                f"{q_w:.6f}",
                f"{q_e:.6f}",
                f"{max_q:.6f}",
                best_act,
            ]
        )

    csv_path = tables_dir / "v2_final_q_table.csv"
    md_path = tables_dir / "v2_final_q_table.md"
    pd.DataFrame(records).to_csv(csv_path, index=False, encoding="utf-8", float_format="%.6f")

    headers = ["State", "Q*(s, N)", "Q*(s, S)", "Q*(s, W)", "Q*(s, E)", "max_a Q*(s, a)", "a*"]
    alignments = ["left", "right", "right", "right", "right", "right", "center"]
    _write_text_utf8(md_path, format_markdown_table(headers, md_rows, alignments=alignments))
    return csv_path, md_path


def _export_gamma_sweep(
    gamma_sweep: GammaSweepResult,
    grid: GridSpec,
    tables_dir: Path,
) -> tuple[Path, Path]:
    """Export discount factor (gamma) sensitivity sweep table."""
    records: list[dict[str, Any]] = []
    md_rows: list[list[str]] = []

    for entry in gamma_sweep.entries:
        changed_str = (
            ", ".join(grid.coord_label(c) for c in entry.changed_cells)
            if entry.changed_cells
            else "None"
        )
        records.append(
            {
                "gamma": entry.gamma,
                "vi_iterations": entry.vi_iterations,
                "qvi_iterations": entry.qvi_iterations,
                "v_start": entry.v_start,
                "q_start_max": entry.q_start_max,
                "mcr_gap": entry.mcr_gap,
                "v_3_3": entry.v_3_3,
                "policy_diff_from_opt": entry.policy_diff_from_opt,
                "changed_cells": changed_str,
            }
        )
        md_rows.append(
            [
                f"{entry.gamma:.2f}",
                str(entry.vi_iterations),
                str(entry.qvi_iterations),
                f"{entry.v_start:.6f}",
                f"{entry.q_start_max:.6f}",
                f"{entry.mcr_gap:.2e}",
                f"{entry.v_3_3:.6f}",
                str(entry.policy_diff_from_opt),
                changed_str,
            ]
        )

    csv_path = tables_dir / "gamma_sweep.csv"
    md_path = tables_dir / "gamma_sweep.md"
    pd.DataFrame(records).to_csv(csv_path, index=False, encoding="utf-8")

    headers = [
        "Gamma",
        "V1 Iters",
        "V2 Iters",
        "V*(1,1)",
        "max_a Q*(1,1,a)",
        "MCR Gap",
        "V*(3,3)",
        f"Policy Diff vs {gamma_sweep.reference_gamma:.1f}",
        "Changed Cells",
    ]
    alignments = [
        "right",
        "right",
        "right",
        "right",
        "right",
        "right",
        "right",
        "right",
        "left",
    ]
    _write_text_utf8(md_path, format_markdown_table(headers, md_rows, alignments=alignments))
    return csv_path, md_path


def _export_empirical_sweep(
    empirical_sweep: Sequence[EmpiricalSweepPoint],
    grid: GridSpec,
    tables_dir: Path,
) -> tuple[Path, Path]:
    """Export Mode B uniform sample-size convergence sweep table."""
    num_sa = len(grid.non_terminal_coords()) * len(ACTIONS)
    num_non_term = len(grid.non_terminal_coords())
    records: list[dict[str, Any]] = []
    md_rows: list[list[str]] = []

    for pt in empirical_sweep:
        total_samples = pt.samples_per_sa * num_sa
        records.append(
            {
                "samples_per_sa": pt.samples_per_sa,
                "total_samples": total_samples,
                "max_tp_error": pt.max_tp_error,
                "mean_abs_tp_error": pt.mean_abs_tp_error,
                "v_start_error": pt.v_start_error,
                "policy_match_count": pt.policy_match_count,
                "non_terminal_states": num_non_term,
            }
        )
        md_rows.append(
            [
                f"{pt.samples_per_sa:,}",
                f"{total_samples:,}",
                f"{pt.max_tp_error:.6f}",
                f"{pt.mean_abs_tp_error:.6f}",
                f"{pt.v_start_error:.6f}",
                f"{pt.policy_match_count}/{num_non_term}",
            ]
        )

    csv_path = tables_dir / "empirical_sweep.csv"
    md_path = tables_dir / "empirical_sweep.md"
    pd.DataFrame(records).to_csv(csv_path, index=False, encoding="utf-8")

    headers = [
        "Samples per (s, a)",
        "Total Samples",
        "Max TP Error",
        "Mean Abs TP Error",
        "|V*_emp(1,1) - V*_exact(1,1)|",
        "Policy Match",
    ]
    alignments = ["right", "right", "right", "right", "right", "center"]
    _write_text_utf8(md_path, format_markdown_table(headers, md_rows, alignments=alignments))
    return csv_path, md_path


def _export_mcr_summary(
    exact_mcr: MCRVerificationResult,
    empirical_mcr: MCRVerificationResult,
    mc_eval: MonteCarloResult,
    tables_dir: Path,
) -> tuple[Path, Path]:
    """Export cross-solver and Monte Carlo MCR verification summary table."""
    records = [
        {
            "Check": "Mode A Exact (V1 vs V2)",
            "Reference Value": exact_mcr.v_start,
            "Compared Value": exact_mcr.q_start_max,
            "Abs Difference": exact_mcr.start_abs_diff,
            "Diagnostic Detail": (
                f"max_all_state_diff={exact_mcr.max_all_state_diff:.2e}; "
                f"policies_identical={exact_mcr.policies_identical}"
            ),
            "Status": "PASS" if exact_mcr.passed else "FAIL",
        },
        {
            "Check": "Mode B Empirical (V1 vs V2)",
            "Reference Value": empirical_mcr.v_start,
            "Compared Value": empirical_mcr.q_start_max,
            "Abs Difference": empirical_mcr.start_abs_diff,
            "Diagnostic Detail": (
                f"max_all_state_diff={empirical_mcr.max_all_state_diff:.2e}; "
                f"policies_identical={empirical_mcr.policies_identical}"
            ),
            "Status": "PASS" if empirical_mcr.passed else "FAIL",
        },
        {
            "Check": f"Monte Carlo Rollout ({mc_eval.episodes:,} eps)",
            "Reference Value": mc_eval.theoretical_v_start,
            "Compared Value": mc_eval.mean_return,
            "Abs Difference": mc_eval.abs_error,
            "Diagnostic Detail": (
                f"99% CI=[{mc_eval.ci99_low:.6f}, {mc_eval.ci99_high:.6f}]; "
                f"SE={mc_eval.se_return:.6f}; "
                f"+1 Exit={mc_eval.positive_terminal_rate * 100:.2f}%"
            ),
            "Status": "PASS" if mc_eval.within_ci99 else "FAIL",
        },
    ]

    md_rows = [
        [
            row["Check"],
            f"{row['Reference Value']:.6f}",
            f"{row['Compared Value']:.6f}",
            f"{row['Abs Difference']:.2e}"
            if row["Abs Difference"] < 1e-4
            else f"{row['Abs Difference']:.6f}",
            row["Diagnostic Detail"],
            row["Status"],
        ]
        for row in records
    ]

    csv_path = tables_dir / "mcr_verification_summary.csv"
    md_path = tables_dir / "mcr_verification_summary.md"
    pd.DataFrame(records).to_csv(csv_path, index=False, encoding="utf-8")

    headers = [
        "Verification Check",
        "Theoretical / V*(1,1)",
        "Compared Estimate",
        "Abs Diff",
        "Diagnostic Detail",
        "Status",
    ]
    alignments = ["left", "right", "right", "right", "left", "center"]
    _write_text_utf8(md_path, format_markdown_table(headers, md_rows, alignments=alignments))
    return csv_path, md_path


def _export_living_reward_comparison(
    bundle: FullExperimentBundle,
    grid: GridSpec,
    tables_dir: Path,
) -> tuple[Path, Path]:
    """Export living reward comparison table (baseline vs penalty)."""
    r_base = bundle.base_config.env.living_reward
    r_pen = bundle.living_penalty_config.env.living_reward
    records: list[dict[str, Any]] = []
    md_rows: list[list[str]] = []

    for coord in grid.reachable_coords():
        label = grid.coord_label(coord)
        v_base = float(bundle.exact_vi.final_values[coord])
        v_pen = float(bundle.living_penalty_vi.final_values[coord])
        pi_base = (
            EXIT_ACTION
            if grid.is_terminal(coord)
            else str(bundle.exact_vi.final_policy.get(coord, "-"))
        )
        pi_pen = (
            EXIT_ACTION
            if grid.is_terminal(coord)
            else str(bundle.living_penalty_vi.final_policy.get(coord, "-"))
        )
        delta_v = v_pen - v_base
        changed = pi_base != pi_pen

        records.append(
            {
                "State": label,
                "V_base": v_base,
                "Policy_base": pi_base,
                "V_penalty": v_pen,
                "Policy_penalty": pi_pen,
                "Delta_V": delta_v,
                "Policy_Changed": changed,
            }
        )
        md_rows.append(
            [
                label,
                f"{v_base:.6f}",
                pi_base,
                f"{v_pen:.6f}",
                pi_pen,
                f"{delta_v:+.6f}",
                "Yes" if changed else "No",
            ]
        )

    csv_path = tables_dir / "living_reward_comparison.csv"
    md_path = tables_dir / "living_reward_comparison.md"
    pd.DataFrame(records).to_csv(csv_path, index=False, encoding="utf-8", float_format="%.6f")

    headers = [
        "State",
        f"V*(s) [R={r_base:.2f}]",
        f"pi*(s) [R={r_base:.2f}]",
        f"V*(s) [R={r_pen:.2f}]",
        f"pi*(s) [R={r_pen:.2f}]",
        "Delta V*(s)",
        "Policy Changed",
    ]
    alignments = ["left", "right", "center", "right", "center", "right", "center"]
    _write_text_utf8(md_path, format_markdown_table(headers, md_rows, alignments=alignments))
    return csv_path, md_path


def _build_summary_json_payload(bundle: FullExperimentBundle) -> dict[str, Any]:
    """Assemble a complete machine-readable JSON summary of the experiment bundle."""
    grid = bundle.exact_model.grid

    def _coord_val_dict(mapping: dict[Coord, float]) -> dict[str, float]:
        return {grid.coord_label(c): float(mapping[c]) for c in grid.reachable_coords()}

    def _coord_policy_dict(mapping: dict[Coord, Action | None]) -> dict[str, str]:
        return {
            grid.coord_label(c): (
                EXIT_ACTION if grid.is_terminal(c) else str(mapping.get(c, "NONE"))
            )
            for c in grid.reachable_coords()
        }

    q_final_serialized = {
        grid.coord_label(c): {
            act: float(val) for act, val in bundle.exact_qvi.final_q_values[c].items()
        }
        for c in grid.reachable_coords()
    }

    vi_by_iter = {snap.iteration: snap for snap in bundle.exact_vi.snapshots}
    qvi_by_iter = {snap.iteration: snap for snap in bundle.exact_qvi.snapshots}
    golden_checks: list[dict[str, Any]] = []
    if (
        math.isclose(bundle.base_config.env.gamma, 0.9, abs_tol=1e-12)
        and math.isclose(bundle.base_config.env.noise, 0.2, abs_tol=1e-12)
        and math.isclose(bundle.base_config.env.living_reward, 0.0, abs_tol=1e-12)
    ):
        expected_targets: list[tuple[int, Coord, float]] = [
            (1, (4, 3), 1.0),
            (1, (4, 2), -1.0),
            (2, (3, 3), 0.72),
            (3, (3, 3), 0.7848),
            (3, (2, 3), 0.5184),
            (3, (3, 2), 0.4284),
        ]
        for k, coord, expected in expected_targets:
            v1_val = float(vi_by_iter[k].values[coord]) if k in vi_by_iter else float("nan")
            v2_val = (
                float(qvi_by_iter[k].derived_values[coord]) if k in qvi_by_iter else float("nan")
            )
            golden_checks.append(
                {
                    "iteration": k,
                    "state": grid.coord_label(coord),
                    "expected": expected,
                    "v1_computed": v1_val,
                    "v2_computed": v2_val,
                    "passed": (
                        math.isclose(v1_val, expected, abs_tol=1e-12)
                        and math.isclose(v2_val, expected, abs_tol=1e-12)
                    ),
                }
            )

    return {
        "config": config_to_dict(bundle.base_config),
        "living_penalty_config": config_to_dict(bundle.living_penalty_config),
        "mode_a_exact": {
            "v1_iterations": bundle.exact_vi.iterations,
            "v1_converged": bundle.exact_vi.converged,
            "v1_final_abs_diff": bundle.exact_vi.snapshots[-1].metrics.max_abs_diff,
            "v1_final_rel_diff_pct": bundle.exact_vi.snapshots[-1].metrics.max_rel_diff_pct,
            "v2_iterations": bundle.exact_qvi.iterations,
            "v2_converged": bundle.exact_qvi.converged,
            "v2_final_abs_diff": bundle.exact_qvi.snapshots[-1].metrics.max_abs_diff,
            "v2_final_rel_diff_pct": bundle.exact_qvi.snapshots[-1].metrics.max_rel_diff_pct,
            "final_values": _coord_val_dict(bundle.exact_vi.final_values),
            "final_policy": _coord_policy_dict(bundle.exact_vi.final_policy),
            "final_q_values": q_final_serialized,
            "mcr_check": {
                "v_start": bundle.exact_mcr_check.v_start,
                "q_start_max": bundle.exact_mcr_check.q_start_max,
                "start_abs_diff": bundle.exact_mcr_check.start_abs_diff,
                "max_all_state_diff": bundle.exact_mcr_check.max_all_state_diff,
                "policies_identical": bundle.exact_mcr_check.policies_identical,
                "passed": bundle.exact_mcr_check.passed,
            },
            "cs188_golden_checks": golden_checks,
        },
        "mode_b_empirical": {
            "sampling_mode": bundle.empirical_model.sampling_mode,
            "samples_per_sa": bundle.empirical_model.samples_per_sa,
            "total_non_terminal_samples": bundle.empirical_model.total_non_terminal_samples,
            "unvisited_pair_count": len(bundle.empirical_model.unvisited_pairs),
            "max_tp_error": bundle.empirical_model.max_tp_error(bundle.exact_model),
            "mean_abs_tp_error": bundle.empirical_model.mean_abs_tp_error(bundle.exact_model),
            "v1_iterations": bundle.empirical_vi.iterations,
            "v2_iterations": bundle.empirical_qvi.iterations,
            "final_values": _coord_val_dict(bundle.empirical_vi.final_values),
            "final_policy": _coord_policy_dict(bundle.empirical_vi.final_policy),
            "mcr_check": {
                "v_start": bundle.empirical_mcr_check.v_start,
                "q_start_max": bundle.empirical_mcr_check.q_start_max,
                "start_abs_diff": bundle.empirical_mcr_check.start_abs_diff,
                "max_all_state_diff": bundle.empirical_mcr_check.max_all_state_diff,
                "policies_identical": bundle.empirical_mcr_check.policies_identical,
                "passed": bundle.empirical_mcr_check.passed,
            },
            "random_trajectory_comparison": {
                "total_non_terminal_samples": bundle.random_traj_model.total_non_terminal_samples,
                "unvisited_pair_count": len(bundle.random_traj_model.unvisited_pairs),
                "max_tp_error": bundle.random_traj_max_tp_error,
                "mean_abs_tp_error": bundle.random_traj_model.mean_abs_tp_error(bundle.exact_model),
            },
            "sample_sweep": [
                {
                    "samples_per_sa": pt.samples_per_sa,
                    "max_tp_error": pt.max_tp_error,
                    "mean_abs_tp_error": pt.mean_abs_tp_error,
                    "v_start_error": pt.v_start_error,
                    "policy_match_count": pt.policy_match_count,
                }
                for pt in bundle.empirical_sweep
            ],
        },
        "monte_carlo_eval": {
            "episodes": bundle.mc_eval.episodes,
            "gamma": bundle.mc_eval.gamma,
            "mean_return": bundle.mc_eval.mean_return,
            "std_return": bundle.mc_eval.std_return,
            "se_return": bundle.mc_eval.se_return,
            "ci99_low": bundle.mc_eval.ci99_low,
            "ci99_high": bundle.mc_eval.ci99_high,
            "theoretical_v_start": bundle.mc_eval.theoretical_v_start,
            "abs_error": bundle.mc_eval.abs_error,
            "within_ci99": bundle.mc_eval.within_ci99,
            "positive_terminal_rate": bundle.mc_eval.positive_terminal_rate,
            "negative_terminal_rate": bundle.mc_eval.negative_terminal_rate,
            "truncated_rate": bundle.mc_eval.truncated_rate,
            "mean_steps": bundle.mc_eval.mean_steps,
        },
        "gamma_sweep": {
            "reference_gamma": bundle.gamma_sweep.reference_gamma,
            "entries": [
                {
                    "gamma": e.gamma,
                    "vi_iterations": e.vi_iterations,
                    "qvi_iterations": e.qvi_iterations,
                    "v_start": e.v_start,
                    "q_start_max": e.q_start_max,
                    "mcr_gap": e.mcr_gap,
                    "v_3_3": e.v_3_3,
                    "policy_diff_from_opt": e.policy_diff_from_opt,
                    "changed_cells": [grid.coord_label(c) for c in e.changed_cells],
                }
                for e in bundle.gamma_sweep.entries
            ],
        },
        "living_penalty": {
            "living_reward": bundle.living_penalty_config.env.living_reward,
            "v1_iterations": bundle.living_penalty_vi.iterations,
            "v2_iterations": bundle.living_penalty_qvi.iterations,
            "final_values": _coord_val_dict(bundle.living_penalty_vi.final_values),
            "final_policy": _coord_policy_dict(bundle.living_penalty_vi.final_policy),
            "changed_cells": [
                grid.coord_label(c)
                for c in grid.non_terminal_coords()
                if bundle.exact_vi.final_policy[c] != bundle.living_penalty_vi.final_policy[c]
            ],
        },
    }


def export_all_artifacts(
    bundle: FullExperimentBundle,
    output_dir: Path,
) -> ExportedArtifacts:
    """Export all structured CSV, Markdown, JSON, and YAML artifacts for an experiment bundle."""
    root = Path(output_dir)
    tables_dir = root / "tables"
    data_dir = root / "data"
    tables_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    grid = bundle.exact_model.grid
    exact_tp_mats = bundle.exact_model.tp_matrices()
    emp_tc_mats = bundle.empirical_model.tc_matrices()
    emp_tp_mats = bundle.empirical_model.tp_matrices()

    exact_tp_csv: dict[Action, Path] = {}
    exact_tp_md: dict[Action, Path] = {}
    empirical_tc_csv: dict[Action, Path] = {}
    empirical_tc_md: dict[Action, Path] = {}
    empirical_tp_csv: dict[Action, Path] = {}
    empirical_tp_md: dict[Action, Path] = {}

    for action in ACTIONS:
        c_path, m_path = _export_matrix_pair(
            exact_tp_mats[action],
            grid,
            title=f"Exact Transition Probability Matrix TP[{action}] (12x12)",
            csv_path=tables_dir / f"exact_tp_{action}.csv",
            md_path=tables_dir / f"exact_tp_{action}.md",
            is_integer=False,
        )
        exact_tp_csv[action] = c_path
        exact_tp_md[action] = m_path

        tc_c, tc_m = _export_matrix_pair(
            emp_tc_mats[action],
            grid,
            title=f"Empirical Transition Count Matrix TC[{action}] (12x12)",
            csv_path=tables_dir / f"empirical_tc_{action}.csv",
            md_path=tables_dir / f"empirical_tc_{action}.md",
            is_integer=True,
        )
        empirical_tc_csv[action] = tc_c
        empirical_tc_md[action] = tc_m

        tp_c, tp_m = _export_matrix_pair(
            emp_tp_mats[action],
            grid,
            title=f"Empirical Transition Probability Matrix TP[{action}] (12x12)",
            csv_path=tables_dir / f"empirical_tp_{action}.csv",
            md_path=tables_dir / f"empirical_tp_{action}.md",
            is_integer=False,
        )
        empirical_tp_csv[action] = tp_c
        empirical_tp_md[action] = tp_m

    v1_csv, v1_md = _export_v1_summary(bundle.exact_vi, grid, tables_dir)
    v2_csv, v2_md = _export_v2_q_table(bundle.exact_qvi, grid, tables_dir)
    gamma_csv, gamma_md = _export_gamma_sweep(bundle.gamma_sweep, grid, tables_dir)
    emp_sweep_csv, emp_sweep_md = _export_empirical_sweep(bundle.empirical_sweep, grid, tables_dir)
    mcr_csv, mcr_md = _export_mcr_summary(
        bundle.exact_mcr_check,
        bundle.empirical_mcr_check,
        bundle.mc_eval,
        tables_dir,
    )
    living_csv, living_md = _export_living_reward_comparison(bundle, grid, tables_dir)

    summary_json = data_dir / "experiment_summary.json"
    summary_payload = _build_summary_json_payload(bundle)
    _write_text_utf8(summary_json, json.dumps(summary_payload, indent=2))

    config_yaml = save_config_snapshot(bundle.base_config, data_dir / "config_used.yaml")

    return ExportedArtifacts(
        tables_dir=tables_dir,
        data_dir=data_dir,
        exact_tp_csv=exact_tp_csv,
        exact_tp_md=exact_tp_md,
        empirical_tc_csv=empirical_tc_csv,
        empirical_tc_md=empirical_tc_md,
        empirical_tp_csv=empirical_tp_csv,
        empirical_tp_md=empirical_tp_md,
        v1_summary_csv=v1_csv,
        v1_summary_md=v1_md,
        v2_q_table_csv=v2_csv,
        v2_q_table_md=v2_md,
        gamma_sweep_csv=gamma_csv,
        gamma_sweep_md=gamma_md,
        empirical_sweep_csv=emp_sweep_csv,
        empirical_sweep_md=emp_sweep_md,
        mcr_summary_csv=mcr_csv,
        mcr_summary_md=mcr_md,
        living_reward_csv=living_csv,
        living_reward_md=living_md,
        summary_json=summary_json,
        config_yaml=config_yaml,
    )
