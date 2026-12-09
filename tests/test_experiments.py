"""Unit, statistical, sensitivity, and architectural tests for experiment orchestration."""

from __future__ import annotations

import ast
import itertools
from pathlib import Path

import pytest

from gridworld_mdp.algorithms import run_value_iteration
from gridworld_mdp.config import (
    EmpiricalConfig,
    EnvConfig,
    ExperimentConfig,
    GammaSweepConfig,
    MonteCarloConfig,
    ReportConfig,
    SolverConfig,
    load_gamma_sweep_config,
)
from gridworld_mdp.env import ExactMDPModel, GridSpec
from gridworld_mdp.experiments import (
    Z_99,
    FullExperimentBundle,
    GammaSweepResult,
    MonteCarloResult,
    evaluate_policy_monte_carlo,
    run_all_experiments,
    run_gamma_sweep,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
EXPERIMENTS_DIR = REPO_ROOT / "src" / "gridworld_mdp" / "experiments"


@pytest.fixture
def fast_experiment_configs(
    tmp_path: Path,
) -> tuple[ExperimentConfig, ExperimentConfig, GammaSweepConfig]:
    """Build fast deterministic configs for end-to-end experiment runner tests."""
    solver = SolverConfig(abs_tol=1e-8, rel_tol_pct=1e-6, max_iterations=10000)
    empirical = EmpiricalConfig(
        samples_per_sa=2000,
        sample_sweep=(50, 200, 1000, 2000),
        sampling_mode="uniform",
    )
    monte_carlo = MonteCarloConfig(episodes=2000, max_steps=200)
    report = ReportConfig(image_format="svg", output_dir=tmp_path / "outputs")

    base_cfg = ExperimentConfig(
        env=EnvConfig(gamma=0.9, noise=0.2, living_reward=0.0),
        solver=solver,
        empirical=empirical,
        monte_carlo=monte_carlo,
        report=report,
        seed=42,
    )
    penalty_cfg = ExperimentConfig(
        env=EnvConfig(gamma=0.9, noise=0.2, living_reward=-0.03),
        solver=solver,
        empirical=empirical,
        monte_carlo=monte_carlo,
        report=report,
        seed=42,
    )
    gamma_cfg = load_gamma_sweep_config(CONFIGS_DIR / "gamma_sweep.yaml")
    return base_cfg, penalty_cfg, gamma_cfg


def test_evaluate_policy_monte_carlo_cs188_verification() -> None:
    """Verify Monte Carlo discounted rollout return matches theoretical V*(1,1) on 10k episodes."""
    exact_model = ExactMDPModel(GridSpec(), noise=0.2, living_reward=0.0)
    gamma = 0.9
    vi = run_value_iteration(exact_model, gamma=gamma, abs_tol=1e-8, rel_tol_pct=1e-6)
    v_theory = vi.final_values[(1, 1)]

    mc: MonteCarloResult = evaluate_policy_monte_carlo(
        exact_model=exact_model,
        policy=vi.final_policy,
        gamma=gamma,
        theoretical_v_start=v_theory,
        episodes=10000,
        max_steps=200,
        seed=42,
    )

    assert mc.episodes == 10000
    assert mc.gamma == pytest.approx(0.9)
    assert mc.theoretical_v_start == pytest.approx(v_theory, abs=1e-12)
    assert mc.abs_error == pytest.approx(abs(mc.mean_return - v_theory), abs=1e-12)
    assert abs(mc.mean_return - v_theory) < 0.025
    assert mc.ci99_low == pytest.approx(mc.mean_return - Z_99 * mc.se_return, abs=1e-12)
    assert mc.ci99_high == pytest.approx(mc.mean_return + Z_99 * mc.se_return, abs=1e-12)
    assert mc.within_ci99 is True
    assert mc.ci99_low <= v_theory <= mc.ci99_high

    assert mc.positive_terminal_rate > 0.95
    assert mc.truncated_rate == 0.0
    assert (
        mc.positive_terminal_rate + mc.negative_terminal_rate + mc.truncated_rate
        == pytest.approx(1.0, abs=1e-12)
    )
    assert 5.0 <= mc.mean_steps < 20.0

    assert len(mc.episode_returns) == 10000
    assert len(mc.running_means) == 10000
    assert mc.running_means[0] == pytest.approx(mc.episode_returns[0], abs=1e-12)
    assert mc.running_means[-1] == pytest.approx(mc.mean_return, abs=1e-12)

    # Strict seed determinism
    mc_repeat = evaluate_policy_monte_carlo(
        exact_model=exact_model,
        policy=vi.final_policy,
        gamma=gamma,
        theoretical_v_start=v_theory,
        episodes=10000,
        max_steps=200,
        seed=42,
    )
    assert mc == mc_repeat


def test_evaluate_policy_monte_carlo_exit_action_discounting_and_truncation() -> None:
    """Verify exact Exit-Action step discounting under deterministic dynamics and step caps."""
    for living_reward in (0.0, -0.03):
        det_model = ExactMDPModel(GridSpec(), noise=0.0, living_reward=living_reward)
        vi = run_value_iteration(det_model, gamma=0.9)
        v_theory = vi.final_values[(1, 1)]

        mc = evaluate_policy_monte_carlo(
            exact_model=det_model,
            policy=vi.final_policy,
            gamma=0.9,
            theoretical_v_start=v_theory,
            episodes=50,
            max_steps=20,
            seed=7,
        )
        # Shortest path (1,1)->(1,2)->(1,3)->(2,3)->(3,3)->(4,3)->EXIT takes 5 moves + 1 EXIT = 6 steps
        assert mc.mean_steps == pytest.approx(6.0, abs=1e-12)
        assert mc.mean_return == pytest.approx(v_theory, abs=1e-12)
        assert mc.within_ci99 is True
        assert mc.positive_terminal_rate == 1.0
        assert mc.truncated_rate == 0.0

    # Truncation check when max_steps is insufficient to reach terminal and EXIT
    det_model_zero = ExactMDPModel(GridSpec(), noise=0.0, living_reward=0.0)
    vi_zero = run_value_iteration(det_model_zero, gamma=0.9)
    mc_trunc = evaluate_policy_monte_carlo(
        exact_model=det_model_zero,
        policy=vi_zero.final_policy,
        gamma=0.9,
        theoretical_v_start=vi_zero.final_values[(1, 1)],
        episodes=20,
        max_steps=3,
        seed=7,
    )
    assert mc_trunc.truncated_rate == 1.0
    assert mc_trunc.positive_terminal_rate == 0.0
    assert mc_trunc.mean_steps == pytest.approx(3.0, abs=1e-12)


def test_run_gamma_sweep_metrics_and_policy_comparison() -> None:
    """Verify 7-point gamma sweep convergence scaling, V1/V2 MCR parity, and reference diff."""
    sweep_cfg = load_gamma_sweep_config(CONFIGS_DIR / "gamma_sweep.yaml")
    result: GammaSweepResult = run_gamma_sweep(sweep_cfg)

    expected_gammas = (0.1, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99)
    assert result.reference_gamma == pytest.approx(0.9)
    assert len(result.entries) == 7
    assert tuple(entry.gamma for entry in result.entries) == pytest.approx(expected_gammas)

    entry_by_gamma = {round(entry.gamma, 2): entry for entry in result.entries}

    # Convergence iterations scale up substantially as gamma approaches 0.99
    assert entry_by_gamma[0.99].vi_iterations > 3 * entry_by_gamma[0.1].vi_iterations
    assert entry_by_gamma[0.99].vi_iterations > 3 * entry_by_gamma[0.9].vi_iterations
    assert entry_by_gamma[0.99].qvi_iterations > 3 * entry_by_gamma[0.9].qvi_iterations

    # Start-state MCR values and V(3,3) increase strictly with discount factor
    v_starts = [entry.v_start for entry in result.entries]
    v_3_3_vals = [entry.v_3_3 for entry in result.entries]
    assert all(curr > prev for prev, curr in itertools.pairwise(v_starts))
    assert all(curr > prev for prev, curr in itertools.pairwise(v_3_3_vals))

    # V1/V2 MCR gap <= 1e-8 for every gamma and exact zero policy diff at reference gamma = 0.9
    for entry in result.entries:
        assert entry.mcr_gap <= 1e-8
        assert entry.policy_diff_from_opt == len(entry.changed_cells)

    assert entry_by_gamma[0.9].policy_diff_from_opt == 0
    assert entry_by_gamma[0.9].changed_cells == ()

    # Custom sweep omitting 0.9 still computes reference policy against gamma = 0.9 cleanly
    custom_cfg = GammaSweepConfig(gammas=(0.2, 0.99), noise=0.2, living_reward=0.0)
    custom_res = run_gamma_sweep(custom_cfg)
    assert len(custom_res.entries) == 2
    assert all(entry.mcr_gap <= 1e-8 for entry in custom_res.entries)


def test_run_all_experiments_bundle_and_sample_complexity_trend(
    fast_experiment_configs: tuple[ExperimentConfig, ExperimentConfig, GammaSweepConfig],
) -> None:
    """Verify full Mode A & Mode B experiment orchestration and empirical error decay."""
    base_cfg, penalty_cfg, gamma_cfg = fast_experiment_configs
    bundle: FullExperimentBundle = run_all_experiments(
        base_config=base_cfg,
        penalty_config=penalty_cfg,
        gamma_config=gamma_cfg,
    )

    assert bundle.base_config == base_cfg
    assert bundle.living_penalty_config == penalty_cfg

    # Mode A and Mode B independent V1/V2 MCR equivalence checks
    assert bundle.exact_mcr_check.passed is True
    assert bundle.exact_mcr_check.policies_identical is True
    assert bundle.exact_mcr_check.start_abs_diff <= 1e-8
    assert bundle.exact_mcr_check.max_all_state_diff <= 1e-8

    assert bundle.empirical_mcr_check.passed is True
    assert bundle.empirical_mcr_check.policies_identical is True
    assert bundle.empirical_mcr_check.start_abs_diff <= 1e-8
    assert bundle.empirical_mcr_check.max_all_state_diff <= 1e-8

    # Empirical uniform sample sweep errors trend downward from smallest N to largest N
    sweep = bundle.empirical_sweep
    assert tuple(pt.samples_per_sa for pt in sweep) == (50, 200, 1000, 2000)
    assert sweep[-1].max_tp_error < sweep[0].max_tp_error
    assert sweep[-1].mean_abs_tp_error < sweep[0].mean_abs_tp_error
    assert sweep[-1].v_start_error < sweep[0].v_start_error
    assert sweep[-1].policy_match_count == len(bundle.exact_model.grid.non_terminal_coords())

    # Optional random trajectory comparison mode populated cleanly
    assert bundle.random_traj_model.sampling_mode == "random_trajectory"
    assert bundle.random_traj_max_tp_error > 0.0

    # Monte Carlo rollout evaluation and living-penalty comparison
    assert bundle.mc_eval.episodes == 2000
    assert bundle.mc_eval.within_ci99 is True
    assert bundle.mc_eval.truncated_rate == 0.0
    assert len(bundle.gamma_sweep.entries) == 7

    assert bundle.living_penalty_vi.final_values[(1, 1)] < bundle.exact_vi.final_values[(1, 1)]
    assert bundle.living_penalty_vi.final_policy == bundle.living_penalty_qvi.final_policy


def test_experiments_layer_unidirectional_dependencies_and_determinism() -> None:
    """Verify via AST that experiments never import visualization, reporting, cli, or random."""
    forbidden_modules = {
        "random",
        "gridworld_mdp.visualization",
        "gridworld_mdp.reporting",
        "gridworld_mdp.cli",
    }

    py_files = sorted(EXPERIMENTS_DIR.glob("*.py"))
    assert len(py_files) >= 4

    for py_file in py_files:
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))

        imported_modules: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_modules.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported_modules.add(node.module)

        for mod in imported_modules:
            assert not any(mod == bad or mod.startswith(f"{bad}.") for bad in forbidden_modules), (
                f"{py_file.name} violates DAG or determinism rules by importing {mod!r}"
            )
