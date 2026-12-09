"""End-to-end Mode A (analytical MDP) and Mode B (Model-Based RL) experiment orchestrator."""

from __future__ import annotations

import math
from dataclasses import dataclass

from gridworld_mdp.algorithms.common import QVIResult, VIResult
from gridworld_mdp.algorithms.q_value_iteration import run_q_value_iteration
from gridworld_mdp.algorithms.value_iteration import run_value_iteration
from gridworld_mdp.config import ExperimentConfig, GammaSweepConfig
from gridworld_mdp.env.empirical_model import EmpiricalMDPModel
from gridworld_mdp.env.exact_model import ExactMDPModel
from gridworld_mdp.env.grid_spec import DEFAULT_GRID, GridSpec
from gridworld_mdp.experiments.gamma_analysis import GammaSweepResult, run_gamma_sweep
from gridworld_mdp.experiments.monte_carlo_eval import (
    MonteCarloResult,
    evaluate_policy_monte_carlo,
)


@dataclass(frozen=True)
class MCRVerificationResult:
    """Cross-solver equivalence check between Version 1 (V*) and Version 2 (Q*)."""

    v_start: float
    q_start_max: float
    start_abs_diff: float
    max_all_state_diff: float
    policies_identical: bool
    passed: bool


@dataclass(frozen=True)
class EmpiricalSweepPoint:
    """Mode B transition estimation accuracy and planning quality at sample size N."""

    samples_per_sa: int
    max_tp_error: float
    mean_abs_tp_error: float
    v_start_error: float
    policy_match_count: int


@dataclass(frozen=True)
class FullExperimentBundle:
    """Complete immutable output bundle across Mode A, Mode B, Monte Carlo, and sweeps."""

    base_config: ExperimentConfig
    exact_model: ExactMDPModel
    exact_vi: VIResult
    exact_qvi: QVIResult
    exact_mcr_check: MCRVerificationResult
    empirical_model: EmpiricalMDPModel
    empirical_vi: VIResult
    empirical_qvi: QVIResult
    empirical_mcr_check: MCRVerificationResult
    empirical_sweep: tuple[EmpiricalSweepPoint, ...]
    random_traj_model: EmpiricalMDPModel
    random_traj_max_tp_error: float
    mc_eval: MonteCarloResult
    gamma_sweep: GammaSweepResult
    living_penalty_vi: VIResult
    living_penalty_qvi: QVIResult
    living_penalty_config: ExperimentConfig


def verify_mcr_equivalence(
    grid: GridSpec,
    vi_result: VIResult,
    qvi_result: QVIResult,
    tol: float = 1e-8,
) -> MCRVerificationResult:
    """Verify mathematical equivalence between independent V1 and V2 solver outputs."""
    if not isinstance(grid, GridSpec):
        raise TypeError(f"grid must be a GridSpec instance, got {type(grid).__name__}.")
    if not isinstance(vi_result, VIResult):
        raise TypeError(f"vi_result must be a VIResult instance, got {type(vi_result).__name__}.")
    if not isinstance(qvi_result, QVIResult):
        raise TypeError(
            f"qvi_result must be a QVIResult instance, got {type(qvi_result).__name__}."
        )
    if isinstance(tol, bool) or not isinstance(tol, (int, float)):
        raise TypeError(f"tol must be a finite real number, got {tol!r}.")
    tol_val = float(tol)
    if not math.isfinite(tol_val) or tol_val <= 0.0:
        raise ValueError(f"tol must be finite and > 0.0, got {tol!r}.")

    reachable = grid.reachable_coords()
    v_start = float(vi_result.final_values[grid.start])
    q_start_max = float(max(qvi_result.final_q_values[grid.start].values()))
    start_abs_diff = float(abs(v_start - q_start_max))
    max_all_state_diff = float(
        max(
            abs(vi_result.final_values[state] - max(qvi_result.final_q_values[state].values()))
            for state in reachable
        )
    )
    policies_identical = all(
        vi_result.final_policy[state] == qvi_result.final_policy[state] for state in reachable
    )
    passed = bool(
        vi_result.converged
        and qvi_result.converged
        and start_abs_diff <= tol_val
        and max_all_state_diff <= tol_val
        and policies_identical
    )

    return MCRVerificationResult(
        v_start=v_start,
        q_start_max=q_start_max,
        start_abs_diff=start_abs_diff,
        max_all_state_diff=max_all_state_diff,
        policies_identical=policies_identical,
        passed=passed,
    )


def run_empirical_sample_sweep(
    exact_model: ExactMDPModel,
    exact_vi: VIResult,
    base_config: ExperimentConfig,
    *,
    primary_uniform_model: EmpiricalMDPModel | None = None,
    primary_uniform_vi: VIResult | None = None,
) -> tuple[EmpiricalSweepPoint, ...]:
    """Evaluate Mode B uniform sample complexity across configured samples_per_sa values."""
    grid = exact_model.grid
    non_terminals = grid.non_terminal_coords()
    exact_v_start = float(exact_vi.final_values[grid.start])
    solver_cfg = base_config.solver

    sweep_points: list[EmpiricalSweepPoint] = []
    for samples_n in base_config.empirical.sample_sweep:
        if (
            primary_uniform_model is not None
            and primary_uniform_vi is not None
            and primary_uniform_model.sampling_mode == "uniform"
            and primary_uniform_model.samples_per_sa == samples_n
        ):
            emp_n = primary_uniform_model
            vi_n = primary_uniform_vi
        else:
            emp_n = EmpiricalMDPModel(
                exact_model,
                samples_per_sa=samples_n,
                sampling_mode="uniform",
                seed=base_config.seed,
                max_episode_steps=base_config.monte_carlo.max_steps,
            )
            vi_n = run_value_iteration(
                model=emp_n,
                gamma=base_config.env.gamma,
                abs_tol=solver_cfg.abs_tol,
                rel_tol_pct=solver_cfg.rel_tol_pct,
                max_iterations=solver_cfg.max_iterations,
            )

        v_start_err = float(abs(vi_n.final_values[grid.start] - exact_v_start))
        match_count = sum(
            1 for state in non_terminals if vi_n.final_policy[state] == exact_vi.final_policy[state]
        )
        sweep_points.append(
            EmpiricalSweepPoint(
                samples_per_sa=samples_n,
                max_tp_error=emp_n.max_tp_error(exact_model),
                mean_abs_tp_error=emp_n.mean_abs_tp_error(exact_model),
                v_start_error=v_start_err,
                policy_match_count=match_count,
            )
        )

    return tuple(sweep_points)


def run_all_experiments(
    base_config: ExperimentConfig,
    penalty_config: ExperimentConfig,
    gamma_config: GammaSweepConfig,
    *,
    grid: GridSpec = DEFAULT_GRID,
) -> FullExperimentBundle:
    """Execute the complete Mode A, Mode B, Monte Carlo, gamma, and living-penalty suite."""
    if not isinstance(base_config, ExperimentConfig):
        raise TypeError(
            f"base_config must be an ExperimentConfig instance, got {type(base_config).__name__}."
        )
    if not isinstance(penalty_config, ExperimentConfig):
        raise TypeError(
            f"penalty_config must be an ExperimentConfig instance, "
            f"got {type(penalty_config).__name__}."
        )
    if not isinstance(gamma_config, GammaSweepConfig):
        raise TypeError(
            f"gamma_config must be a GammaSweepConfig instance, got {type(gamma_config).__name__}."
        )
    if not isinstance(grid, GridSpec):
        raise TypeError(f"grid must be a GridSpec instance, got {type(grid).__name__}.")

    # 1. Mode A: Analytical MDP with V1 and V2
    exact_model = ExactMDPModel.from_env_config(base_config.env, grid=grid)
    exact_vi = run_value_iteration(
        model=exact_model,
        gamma=base_config.env.gamma,
        abs_tol=base_config.solver.abs_tol,
        rel_tol_pct=base_config.solver.rel_tol_pct,
        max_iterations=base_config.solver.max_iterations,
    )
    exact_qvi = run_q_value_iteration(
        model=exact_model,
        gamma=base_config.env.gamma,
        abs_tol=base_config.solver.abs_tol,
        rel_tol_pct=base_config.solver.rel_tol_pct,
        max_iterations=base_config.solver.max_iterations,
    )
    exact_mcr_check = verify_mcr_equivalence(
        grid=grid,
        vi_result=exact_vi,
        qvi_result=exact_qvi,
        tol=base_config.solver.abs_tol,
    )

    # 2. Mode B: Primary uniform Model-Based RL estimator at empirical_samples_per_sa
    empirical_model = EmpiricalMDPModel(
        exact_model,
        samples_per_sa=base_config.empirical.samples_per_sa,
        sampling_mode="uniform",
        seed=base_config.seed,
        max_episode_steps=base_config.monte_carlo.max_steps,
    )
    empirical_vi = run_value_iteration(
        model=empirical_model,
        gamma=base_config.env.gamma,
        abs_tol=base_config.solver.abs_tol,
        rel_tol_pct=base_config.solver.rel_tol_pct,
        max_iterations=base_config.solver.max_iterations,
    )
    empirical_qvi = run_q_value_iteration(
        model=empirical_model,
        gamma=base_config.env.gamma,
        abs_tol=base_config.solver.abs_tol,
        rel_tol_pct=base_config.solver.rel_tol_pct,
        max_iterations=base_config.solver.max_iterations,
    )
    empirical_mcr_check = verify_mcr_equivalence(
        grid=grid,
        vi_result=empirical_vi,
        qvi_result=empirical_qvi,
        tol=base_config.solver.abs_tol,
    )

    # 3. Mode B: Uniform sample-size sweep & optional random-trajectory comparison mode
    empirical_sweep = run_empirical_sample_sweep(
        exact_model=exact_model,
        exact_vi=exact_vi,
        base_config=base_config,
        primary_uniform_model=empirical_model,
        primary_uniform_vi=empirical_vi,
    )
    random_traj_model = EmpiricalMDPModel(
        exact_model,
        samples_per_sa=base_config.empirical.samples_per_sa,
        sampling_mode="random_trajectory",
        seed=base_config.seed,
        max_episode_steps=base_config.monte_carlo.max_steps,
    )
    random_traj_max_tp_error = random_traj_model.max_tp_error(exact_model)

    # 4. Monte Carlo empirical rollout verification of optimal Mode A policy
    mc_eval = evaluate_policy_monte_carlo(
        exact_model=exact_model,
        policy=exact_vi.final_policy,
        gamma=base_config.env.gamma,
        theoretical_v_start=exact_vi.final_values[grid.start],
        episodes=base_config.monte_carlo.episodes,
        max_steps=base_config.monte_carlo.max_steps,
        seed=base_config.seed,
    )

    # 5. Discount factor (gamma) sensitivity sweep
    gamma_sweep = run_gamma_sweep(gamma_config, grid=grid)

    # 6. Living-reward penalty comparison experiment (e.g., living_reward = -0.03)
    penalty_model = ExactMDPModel.from_env_config(penalty_config.env, grid=grid)
    living_penalty_vi = run_value_iteration(
        model=penalty_model,
        gamma=penalty_config.env.gamma,
        abs_tol=penalty_config.solver.abs_tol,
        rel_tol_pct=penalty_config.solver.rel_tol_pct,
        max_iterations=penalty_config.solver.max_iterations,
    )
    living_penalty_qvi = run_q_value_iteration(
        model=penalty_model,
        gamma=penalty_config.env.gamma,
        abs_tol=penalty_config.solver.abs_tol,
        rel_tol_pct=penalty_config.solver.rel_tol_pct,
        max_iterations=penalty_config.solver.max_iterations,
    )

    return FullExperimentBundle(
        base_config=base_config,
        exact_model=exact_model,
        exact_vi=exact_vi,
        exact_qvi=exact_qvi,
        exact_mcr_check=exact_mcr_check,
        empirical_model=empirical_model,
        empirical_vi=empirical_vi,
        empirical_qvi=empirical_qvi,
        empirical_mcr_check=empirical_mcr_check,
        empirical_sweep=empirical_sweep,
        random_traj_model=random_traj_model,
        random_traj_max_tp_error=random_traj_max_tp_error,
        mc_eval=mc_eval,
        gamma_sweep=gamma_sweep,
        living_penalty_vi=living_penalty_vi,
        living_penalty_qvi=living_penalty_qvi,
        living_penalty_config=penalty_config,
    )
