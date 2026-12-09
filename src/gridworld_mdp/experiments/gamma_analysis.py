"""Discount factor (gamma) sensitivity experiments across V1 and V2 MDP solvers."""

from __future__ import annotations

import math
from dataclasses import dataclass

from gridworld_mdp.algorithms.q_value_iteration import run_q_value_iteration
from gridworld_mdp.algorithms.value_iteration import run_value_iteration
from gridworld_mdp.config import GammaSweepConfig
from gridworld_mdp.env.exact_model import ExactMDPModel
from gridworld_mdp.env.grid_spec import DEFAULT_GRID, Action, Coord, GridSpec

DEFAULT_REFERENCE_GAMMA: float = 0.9


@dataclass(frozen=True)
class GammaSweepEntry:
    """Solver metrics, start-state MCR values, and policy comparison for a single gamma."""

    gamma: float
    vi_iterations: int
    qvi_iterations: int
    v_start: float
    q_start_max: float
    mcr_gap: float
    v_3_3: float
    policy: dict[Coord, Action | None]
    policy_diff_from_opt: int
    changed_cells: tuple[Coord, ...]


@dataclass(frozen=True)
class GammaSweepResult:
    """Immutable collection of discount factor sensitivity sweep entries."""

    entries: tuple[GammaSweepEntry, ...]
    reference_gamma: float


def run_gamma_sweep(
    sweep_config: GammaSweepConfig,
    *,
    reference_gamma: float = DEFAULT_REFERENCE_GAMMA,
    grid: GridSpec = DEFAULT_GRID,
) -> GammaSweepResult:
    """Execute independent V1 and V2 solvers across all configured discount factors.

    Records iteration counts, start-state values, V1/V2 MCR gaps, value at (3, 3),
    and non-terminal optimal policy differences relative to ``reference_gamma`` (0.9).
    """
    if not isinstance(sweep_config, GammaSweepConfig):
        raise TypeError(
            f"sweep_config must be a GammaSweepConfig instance, got {type(sweep_config).__name__}."
        )
    if not isinstance(grid, GridSpec):
        raise TypeError(f"grid must be a GridSpec instance, got {type(grid).__name__}.")
    if isinstance(reference_gamma, bool) or not isinstance(reference_gamma, (int, float)):
        raise TypeError(f"reference_gamma must be a finite real number, got {reference_gamma!r}.")
    ref_gamma_val = float(reference_gamma)
    if not math.isfinite(ref_gamma_val) or not (0.0 < ref_gamma_val < 1.0):
        raise ValueError(
            f"reference_gamma must satisfy 0.0 < reference_gamma < 1.0, got {reference_gamma!r}."
        )

    exact_model = ExactMDPModel(
        grid=grid,
        noise=sweep_config.noise,
        living_reward=sweep_config.living_reward,
    )
    solver_cfg = sweep_config.solver

    solved_rows: list[
        tuple[float, int, int, float, float, float, float, dict[Coord, Action | None]]
    ] = []
    ref_policy: dict[Coord, Action | None] | None = None

    for gamma in sweep_config.gammas:
        vi_res = run_value_iteration(
            model=exact_model,
            gamma=gamma,
            abs_tol=solver_cfg.abs_tol,
            rel_tol_pct=solver_cfg.rel_tol_pct,
            max_iterations=solver_cfg.max_iterations,
        )
        qvi_res = run_q_value_iteration(
            model=exact_model,
            gamma=gamma,
            abs_tol=solver_cfg.abs_tol,
            rel_tol_pct=solver_cfg.rel_tol_pct,
            max_iterations=solver_cfg.max_iterations,
        )

        v_start = float(vi_res.final_values[grid.start])
        q_start_max = float(max(qvi_res.final_q_values[grid.start].values()))
        mcr_gap = float(abs(v_start - q_start_max))
        v_3_3 = float(vi_res.final_values[(3, 3)])
        policy_copy = dict(vi_res.final_policy)

        if math.isclose(gamma, ref_gamma_val, rel_tol=0.0, abs_tol=1e-12):
            ref_policy = policy_copy

        solved_rows.append(
            (
                float(gamma),
                vi_res.iterations,
                qvi_res.iterations,
                v_start,
                q_start_max,
                mcr_gap,
                v_3_3,
                policy_copy,
            )
        )

    if ref_policy is None:
        ref_vi = run_value_iteration(
            model=exact_model,
            gamma=ref_gamma_val,
            abs_tol=solver_cfg.abs_tol,
            rel_tol_pct=solver_cfg.rel_tol_pct,
            max_iterations=solver_cfg.max_iterations,
        )
        ref_policy = dict(ref_vi.final_policy)

    non_terminals = grid.non_terminal_coords()
    entries: list[GammaSweepEntry] = []
    for (
        gamma_val,
        vi_iters,
        qvi_iters,
        v_start,
        q_start_max,
        mcr_gap,
        v_3_3,
        policy_map,
    ) in solved_rows:
        changed = tuple(coord for coord in non_terminals if policy_map[coord] != ref_policy[coord])
        entries.append(
            GammaSweepEntry(
                gamma=gamma_val,
                vi_iterations=vi_iters,
                qvi_iterations=qvi_iters,
                v_start=v_start,
                q_start_max=q_start_max,
                mcr_gap=mcr_gap,
                v_3_3=v_3_3,
                policy=dict(policy_map),
                policy_diff_from_opt=len(changed),
                changed_cells=changed,
            )
        )

    return GammaSweepResult(
        entries=tuple(entries),
        reference_gamma=ref_gamma_val,
    )
