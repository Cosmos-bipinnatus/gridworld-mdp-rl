"""Unit and integration tests for publication-grade GridWorld and analytical visualizations."""

from __future__ import annotations

import ast
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from gridworld_mdp.config import (
    EmpiricalConfig,
    EnvConfig,
    ExperimentConfig,
    GammaSweepConfig,
    MonteCarloConfig,
    ReportConfig,
    SolverConfig,
)
from gridworld_mdp.env import DEFAULT_GRID
from gridworld_mdp.experiments import FullExperimentBundle, run_all_experiments
from gridworld_mdp.visualization import (
    contrast_text_color,
    plot_convergence_curves,
    plot_empirical_convergence,
    plot_gamma_sensitivity,
    plot_monte_carlo_validation,
    plot_policy_comparison,
    plot_q_grid_cs188,
    plot_qvi_last5,
    plot_value_grid,
    plot_vi_first5_and_final,
    save_figure_dual,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
VIS_DIR = REPO_ROOT / "src" / "gridworld_mdp" / "visualization"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _assert_valid_dual_export(
    paths: dict[str, Path],
    output_root: Path,
    stem: str,
) -> None:
    """Assert that both .svg and .png artifacts exist, are non-trivial, and have valid headers."""
    expected_svg = output_root / "figures" / "svg" / f"{stem}.svg"
    expected_png = output_root / "figures" / "png" / f"{stem}.png"

    assert set(paths.keys()) == {"svg", "png"}
    assert paths["svg"] == expected_svg
    assert paths["png"] == expected_png

    assert expected_svg.is_file(), f"Missing SVG output: {expected_svg}"
    assert expected_png.is_file(), f"Missing PNG output: {expected_png}"

    assert expected_svg.stat().st_size > 1024, f"SVG file too small: {expected_svg}"
    assert expected_png.stat().st_size > 1024, f"PNG file too small: {expected_png}"

    svg_text = expected_svg.read_text(encoding="utf-8")
    assert "<svg" in svg_text, f"Invalid SVG content in {expected_svg}"
    assert all(not ("\u4e00" <= ch <= "\u9fff") for ch in svg_text), (
        f"Unexpected CJK character found in {expected_svg}"
    )

    png_bytes = expected_png.read_bytes()
    assert png_bytes.startswith(PNG_MAGIC), f"Invalid PNG magic bytes in {expected_png}"


@pytest.fixture(scope="module")
def small_bundle(tmp_path_factory: pytest.TempPathFactory) -> FullExperimentBundle:
    """Run a fast deterministic experiment bundle for visualization tests."""
    out_dir = tmp_path_factory.mktemp("vis_exp_outputs")
    solver = SolverConfig(abs_tol=1e-8, rel_tol_pct=1e-6, max_iterations=10000)
    empirical = EmpiricalConfig(
        samples_per_sa=200,
        sample_sweep=(20, 50, 200),
        sampling_mode="uniform",
    )
    monte_carlo = MonteCarloConfig(episodes=250, max_steps=150)
    report = ReportConfig(image_format="svg", output_dir=out_dir)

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
    gamma_cfg = GammaSweepConfig(
        gammas=(0.5, 0.7, 0.9, 0.95),
        noise=0.2,
        living_reward=0.0,
        solver=solver,
    )
    return run_all_experiments(base_cfg, penalty_cfg, gamma_cfg, grid=DEFAULT_GRID)


def test_headless_backend_and_contrast_helper() -> None:
    """Verify headless Agg backend is active and text contrast responds to luminance."""
    assert matplotlib.get_backend().lower() == "agg"
    assert contrast_text_color((0.05, 0.1, 0.05, 1.0)) == "#FFFFFF"
    assert contrast_text_color((0.98, 0.98, 0.98, 1.0)) == "#111827"


def test_save_figure_dual_creates_files_and_closes_figure(tmp_path: Path) -> None:
    """Verify save_figure_dual writes both formats, closes the figure, and rejects blank stems."""
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    ax.plot([0, 1, 2], [0, 1, 0])
    ax.set_title("Unit Test Figure")

    paths = save_figure_dual(fig, tmp_path, "unit_test_dual")
    _assert_valid_dual_export(paths, tmp_path, "unit_test_dual")
    assert len(plt.get_fignums()) == 0

    fig_err, _ = plt.subplots()
    with pytest.raises(ValueError, match="non-empty"):
        save_figure_dual(fig_err, tmp_path, "   ")
    plt.close(fig_err)


def test_all_grid_visualizations(
    small_bundle: FullExperimentBundle,
    tmp_path: Path,
) -> None:
    """Invoke every GridWorld diagram function and verify all SVG and PNG outputs."""
    grid = DEFAULT_GRID

    # Direct single value grid
    single_val_paths = plot_value_grid(
        grid=grid,
        values=small_bundle.exact_vi.final_values,
        policy=small_bundle.exact_vi.final_policy,
        title="Mode A Exact Optimal State Values",
        output_root=tmp_path,
        stem="custom_value_grid",
    )
    _assert_valid_dual_export(single_val_paths, tmp_path, "custom_value_grid")

    # V1 first 5 iterations + converged + 2x3 panel
    vi_saved = plot_vi_first5_and_final(
        vi_result=small_bundle.exact_vi,
        grid=grid,
        output_root=tmp_path,
    )
    expected_vi_stems = [
        "v1_iter_01",
        "v1_iter_02",
        "v1_iter_03",
        "v1_iter_04",
        "v1_iter_05",
        "v1_converged",
        "v1_first5_and_final_panel",
    ]
    assert set(vi_saved.keys()) == set(expected_vi_stems)
    for stem in expected_vi_stems:
        _assert_valid_dual_export(vi_saved[stem], tmp_path, stem)

    # Direct single CS188 Q-value grid
    single_q_paths = plot_q_grid_cs188(
        grid=grid,
        q_values=small_bundle.exact_qvi.final_q_values,
        title="Mode A Exact Optimal Q-Values (CS188 Style)",
        output_root=tmp_path,
        stem="custom_q_grid",
    )
    _assert_valid_dual_export(single_q_paths, tmp_path, "custom_q_grid")

    # V2 last 5 iterations + composite panel
    qvi_saved = plot_qvi_last5(
        qvi_result=small_bundle.exact_qvi,
        grid=grid,
        output_root=tmp_path,
    )
    expected_qvi_stems = [
        "v2_q_last5_01",
        "v2_q_last5_02",
        "v2_q_last5_03",
        "v2_q_last5_04",
        "v2_q_last5_05",
        "v2_q_last5_panel",
    ]
    assert set(qvi_saved.keys()) == set(expected_qvi_stems)
    for stem in expected_qvi_stems:
        _assert_valid_dual_export(qvi_saved[stem], tmp_path, stem)

    # Policy comparison (living_reward = 0.0 vs -0.03)
    comp_paths = plot_policy_comparison(
        grid=grid,
        base_vi=small_bundle.exact_vi,
        penalty_vi=small_bundle.living_penalty_vi,
        output_root=tmp_path,
    )
    _assert_valid_dual_export(comp_paths, tmp_path, "policy_living_reward_comparison")

    assert len(plt.get_fignums()) == 0


def test_all_analytical_charts(
    small_bundle: FullExperimentBundle,
    tmp_path: Path,
) -> None:
    """Invoke every analytical chart function and verify all SVG and PNG outputs."""
    gamma_paths = plot_gamma_sensitivity(
        gamma_sweep=small_bundle.gamma_sweep,
        output_root=tmp_path,
    )
    _assert_valid_dual_export(gamma_paths, tmp_path, "gamma_sensitivity")

    emp_paths = plot_empirical_convergence(
        empirical_sweep=small_bundle.empirical_sweep,
        output_root=tmp_path,
    )
    _assert_valid_dual_export(emp_paths, tmp_path, "empirical_tp_convergence")

    mc_paths = plot_monte_carlo_validation(
        mc_eval=small_bundle.mc_eval,
        output_root=tmp_path,
    )
    _assert_valid_dual_export(mc_paths, tmp_path, "monte_carlo_mcr_validation")

    conv_paths = plot_convergence_curves(
        exact_vi=small_bundle.exact_vi,
        exact_qvi=small_bundle.exact_qvi,
        output_root=tmp_path,
    )
    _assert_valid_dual_export(conv_paths, tmp_path, "solver_convergence_curves")

    assert len(plt.get_fignums()) == 0


def test_visualization_layer_respects_dependency_boundaries() -> None:
    """Ensure visualization modules never import upward from reporting or cli."""
    forbidden = ("gridworld_mdp.reporting", "gridworld_mdp.cli")
    for py_file in sorted(VIS_DIR.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden), (
                        f"Forbidden upward import {alias.name!r} in {py_file.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert not node.module.startswith(forbidden), (
                    f"Forbidden upward import {node.module!r} in {py_file.name}"
                )
