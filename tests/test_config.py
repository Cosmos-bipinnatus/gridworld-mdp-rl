"""Unit tests for typed YAML configuration loading, validation, and persistence."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from gridworld_mdp.config import (
    EmpiricalConfig,
    EnvConfig,
    GammaSweepConfig,
    ReportConfig,
    SolverConfig,
    load_experiment_config,
    load_gamma_sweep_config,
    save_config_snapshot,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"


def test_load_base_cs188_config() -> None:
    """Verify configs/base_cs188.yaml loads with exact canonical CS188 defaults."""
    cfg = load_experiment_config(CONFIGS_DIR / "base_cs188.yaml")

    assert cfg.env.gamma == pytest.approx(0.9)
    assert cfg.env.noise == pytest.approx(0.2)
    assert cfg.env.living_reward == pytest.approx(0.0)
    assert cfg.solver.abs_tol == pytest.approx(1.0e-8)
    assert cfg.solver.rel_tol_pct == pytest.approx(1.0e-6)
    assert cfg.solver.max_iterations == 10000
    assert cfg.seed == 42
    assert cfg.empirical.samples_per_sa == 10000
    assert cfg.empirical.sample_sweep == (50, 100, 500, 1000, 5000, 10000)
    assert cfg.empirical.sampling_mode == "uniform"
    assert cfg.monte_carlo.episodes == 10000
    assert cfg.monte_carlo.max_steps == 200
    assert cfg.report.image_format == "svg"
    assert cfg.report.output_dir == Path("outputs/final_report")


def test_load_living_penalty_config() -> None:
    """Verify configs/living_penalty.yaml matches base except living_reward=-0.03."""
    base_cfg = load_experiment_config(CONFIGS_DIR / "base_cs188.yaml")
    penalty_cfg = load_experiment_config(CONFIGS_DIR / "living_penalty.yaml")

    assert penalty_cfg.env.living_reward == pytest.approx(-0.03)
    expected = replace(base_cfg, env=replace(base_cfg.env, living_reward=-0.03))
    assert penalty_cfg == expected


def test_load_gamma_sweep_config() -> None:
    """Verify configs/gamma_sweep.yaml loads all expected discount factors and parameters."""
    cfg = load_gamma_sweep_config(CONFIGS_DIR / "gamma_sweep.yaml")

    assert cfg.gammas == (0.1, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99)
    assert cfg.noise == pytest.approx(0.2)
    assert cfg.living_reward == pytest.approx(0.0)
    assert cfg.solver.abs_tol == pytest.approx(1.0e-8)
    assert cfg.solver.rel_tol_pct == pytest.approx(1.0e-6)
    assert cfg.solver.max_iterations == 10000
    assert cfg.seed == 42
    assert cfg.report.image_format == "svg"


@pytest.mark.parametrize("bad_gamma", [-0.5, 0.0, 1.0, 1.1, float("nan"), float("inf")])
def test_invalid_gamma_raises_value_error(bad_gamma: float) -> None:
    """Reject discount factors outside the open interval (0.0, 1.0)."""
    with pytest.raises(ValueError, match="gamma"):
        EnvConfig(gamma=bad_gamma)

    with pytest.raises(ValueError, match="gamma"):
        GammaSweepConfig(gammas=(0.5, bad_gamma))


@pytest.mark.parametrize("bad_noise", [-0.01, 1.01, float("nan"), float("inf")])
def test_invalid_noise_raises_value_error(bad_noise: float) -> None:
    """Reject transition noise outside the closed interval [0.0, 1.0]."""
    with pytest.raises(ValueError, match="noise"):
        EnvConfig(noise=bad_noise)


@pytest.mark.parametrize("bad_tol", [-1.0e-8, 0.0, float("nan")])
def test_invalid_solver_tolerances_raise_value_error(bad_tol: float) -> None:
    """Reject non-positive or non-finite solver convergence tolerances."""
    with pytest.raises(ValueError, match="abs_tol"):
        SolverConfig(abs_tol=bad_tol)

    with pytest.raises(ValueError, match="rel_tol_pct"):
        SolverConfig(rel_tol_pct=bad_tol)


def test_invalid_empirical_sampling_mode_raises_value_error() -> None:
    """Reject unsupported Mode B empirical sampling modes."""
    with pytest.raises(ValueError, match="empirical_sampling_mode"):
        EmpiricalConfig(sampling_mode="episodic")  # type: ignore[arg-type]


def test_invalid_report_image_format_raises_value_error() -> None:
    """Reject unsupported figure export formats."""
    with pytest.raises(ValueError, match="report_image_format"):
        ReportConfig(image_format="jpg")  # type: ignore[arg-type]


def test_missing_required_key_raises_value_error(tmp_path: Path) -> None:
    """Raise ValueError when a required key is missing from an experiment YAML."""
    incomplete = tmp_path / "incomplete.yaml"
    incomplete.write_text("gamma: 0.9\nnoise: 0.2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Missing required configuration key"):
        load_experiment_config(incomplete)


def test_save_and_reload_experiment_config_snapshot(tmp_path: Path) -> None:
    """Save an ExperimentConfig snapshot as UTF-8 YAML and reload it identically."""
    original = load_experiment_config(CONFIGS_DIR / "base_cs188.yaml")
    snapshot_path = tmp_path / "nested" / "config_snapshot.yaml"

    written = save_config_snapshot(original, snapshot_path)
    assert written == snapshot_path
    assert snapshot_path.is_file()

    raw_text = snapshot_path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw_text)
    assert isinstance(parsed, dict)
    assert parsed["output_dir"] == "outputs/final_report"

    reloaded = load_experiment_config(snapshot_path)
    assert reloaded == original


def test_save_and_reload_gamma_sweep_snapshot(tmp_path: Path) -> None:
    """Save a GammaSweepConfig snapshot as UTF-8 YAML and reload it identically."""
    original = load_gamma_sweep_config(CONFIGS_DIR / "gamma_sweep.yaml")
    snapshot_path = tmp_path / "gamma_snapshot.yaml"

    save_config_snapshot(original, snapshot_path)
    reloaded = load_gamma_sweep_config(snapshot_path)
    assert reloaded == original
