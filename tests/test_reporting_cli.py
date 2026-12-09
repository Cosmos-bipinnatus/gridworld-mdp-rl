"""Unit and end-to-end tests for reporting exporters, logger, report builder, and CLI."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest
import yaml

from gridworld_mdp.cli import main
from gridworld_mdp.env.grid_spec import ACTIONS, DEFAULT_GRID

CJK_PATTERN = re.compile(r"[\u4e00-\u9fff]")
MARKDOWN_IMAGE_PATTERN = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")


def _write_lightweight_configs(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create fast YAML configs in tmp_path for end-to-end CLI testing."""
    base_cfg = {
        "gamma": 0.9,
        "noise": 0.2,
        "living_reward": 0.0,
        "abs_tol": 1.0e-8,
        "rel_tol_pct": 1.0e-6,
        "max_iterations": 10000,
        "seed": 42,
        "empirical_samples_per_sa": 100,
        "empirical_sample_sweep": [25, 50, 100],
        "empirical_sampling_mode": "uniform",
        "mc_episodes": 400,
        "mc_max_steps": 200,
        "report_image_format": "svg",
        "output_dir": str((tmp_path / "default_out").as_posix()),
    }
    penalty_cfg = dict(base_cfg)
    penalty_cfg["living_reward"] = -0.03

    gamma_cfg = {
        "gammas": [0.5, 0.9, 0.95],
        "noise": 0.2,
        "living_reward": 0.0,
        "abs_tol": 1.0e-8,
        "rel_tol_pct": 1.0e-6,
        "max_iterations": 10000,
        "seed": 42,
        "report_image_format": "svg",
        "output_dir": str((tmp_path / "gamma_out").as_posix()),
    }

    base_path = tmp_path / "base.yaml"
    penalty_path = tmp_path / "penalty.yaml"
    gamma_path = tmp_path / "gamma.yaml"

    for path, payload in (
        (base_path, base_cfg),
        (penalty_path, penalty_cfg),
        (gamma_path, gamma_cfg),
    ):
        with path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(payload, handle, sort_keys=False)

    return base_path, penalty_path, gamma_path


def test_cli_verify_passes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI verify subcommand validates Mode A exact V1/V2 equivalence and CS188 trace."""
    base_path, _, _ = _write_lightweight_configs(tmp_path)
    exit_code = main(["verify", "--base-config", str(base_path)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Verification Status : PASS" in captured.out
    assert "CS188 k=1,2,3 Check : PASS" in captured.out
    assert not CJK_PATTERN.search(captured.out)


def test_cli_all_end_to_end_svg(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """End-to-end CLI 'all' pipeline creates all expected tables, logs, JSON, figures, and report."""
    base_path, penalty_path, gamma_path = _write_lightweight_configs(tmp_path)
    output_dir = tmp_path / "run_svg"

    exit_code = main(
        [
            "all",
            "--base-config",
            str(base_path),
            "--penalty-config",
            str(penalty_path),
            "--gamma-config",
            str(gamma_path),
            "--output-dir",
            str(output_dir),
            "--image-format",
            "svg",
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "GridWorld MDP & Model-Based RL Pipeline Complete" in captured.out
    assert not CJK_PATTERN.search(captured.out)

    tables_dir = output_dir / "tables"
    data_dir = output_dir / "data"
    logs_dir = output_dir / "logs"

    # 1. All 12x12 matrix CSVs & Markdowns (Exact TP, Empirical TC, Empirical TP)
    expected_labels = [DEFAULT_GRID.coord_label(c) for c in DEFAULT_GRID.all_coords()]
    for action in ACTIONS:
        for prefix in ("exact_tp", "empirical_tc", "empirical_tp"):
            csv_file = tables_dir / f"{prefix}_{action}.csv"
            md_file = tables_dir / f"{prefix}_{action}.md"
            assert csv_file.is_file(), f"Missing {csv_file}"
            assert md_file.is_file(), f"Missing {md_file}"

            df = pd.read_csv(csv_file, index_col=0, encoding="utf-8")
            assert list(df.index) == expected_labels
            assert list(df.columns) == expected_labels
            assert df.shape == (12, 12)

            md_text = md_file.read_text(encoding="utf-8")
            assert "[WALL]" in md_text
            assert "[TERMINAL (EXIT-ONLY)]" in md_text
            assert "EXIT" in md_text
            assert not CJK_PATTERN.search(md_text)

    # 2. All summary CSVs & Markdowns
    expected_tables = [
        "v1_first5_and_final",
        "v2_final_q_table",
        "gamma_sweep",
        "empirical_sweep",
        "mcr_verification_summary",
        "living_reward_comparison",
    ]
    for stem in expected_tables:
        csv_file = tables_dir / f"{stem}.csv"
        md_file = tables_dir / f"{stem}.md"
        assert csv_file.is_file(), f"Missing {csv_file}"
        assert md_file.is_file(), f"Missing {md_file}"
        assert not CJK_PATTERN.search(md_file.read_text(encoding="utf-8"))

    # 3. JSON summary & YAML config snapshot
    summary_json = data_dir / "experiment_summary.json"
    config_yaml = data_dir / "config_used.yaml"
    assert summary_json.is_file()
    assert config_yaml.is_file()

    summary_data = json.loads(summary_json.read_text(encoding="utf-8"))
    for key in (
        "config",
        "mode_a_exact",
        "mode_b_empirical",
        "monte_carlo_eval",
        "gamma_sweep",
        "living_penalty",
    ):
        assert key in summary_data
    assert summary_data["mode_a_exact"]["mcr_check"]["passed"] is True

    saved_cfg = yaml.safe_load(config_yaml.read_text(encoding="utf-8"))
    assert saved_cfg["report_image_format"] == "svg"
    assert saved_cfg["seed"] == 42

    # 4. Structured execution summary log
    log_file = logs_dir / "execution_summary.log"
    assert log_file.is_file()
    log_text = log_file.read_text(encoding="utf-8")
    assert "EXECUTION SUMMARY LOG" in log_text
    assert "VERSION 1 (STATE-VALUE ITERATION" in log_text
    assert "VERSION 2 (Q-VALUE ITERATION" in log_text
    assert "MODE B (MODEL-BASED RL: TC -> TP ESTIMATION SUMMARY)" in log_text
    assert "EXACT & MONTE CARLO MCR VERIFICATION VERDICT" in log_text
    assert not CJK_PATTERN.search(log_text)

    # 5. Automated 8-section report.md
    report_file = output_dir / "report.md"
    assert report_file.is_file()
    report_text = report_file.read_text(encoding="utf-8")

    required_headings = [
        "## 1. Cover",
        "## 2. Outline",
        "## 3. Assignment Description",
        "## 4. Algorithm Step-by-Step",
        "## 5. Coding Step-by-Step",
        "## 6. Verifying & Testing",
        "## 7. Conclusions",
        "## 8. Personal Comments",
    ]
    for heading in required_headings:
        assert heading in report_text, f"Missing heading {heading!r} in report.md"

    # Zero CJK characters anywhere in report.md
    assert not CJK_PATTERN.search(report_text)

    # Every referenced image path must exist relative to report.md and use .svg
    image_links = MARKDOWN_IMAGE_PATTERN.findall(report_text)
    assert len(image_links) >= 7
    for rel_link in image_links:
        assert rel_link.endswith(".svg"), f"Expected .svg link, got {rel_link!r}"
        resolved_img = report_file.parent / rel_link
        assert resolved_img.is_file(), f"Referenced image missing on disk: {resolved_img}"
        assert resolved_img.stat().st_size > 0


def test_cli_all_png_image_format_override(tmp_path: Path) -> None:
    """CLI --image-format png embeds valid .png relative links in report.md."""
    base_path, penalty_path, gamma_path = _write_lightweight_configs(tmp_path)
    output_dir = tmp_path / "run_png"

    exit_code = main(
        [
            "all",
            "--base-config",
            str(base_path),
            "--penalty-config",
            str(penalty_path),
            "--gamma-config",
            str(gamma_path),
            "--output-dir",
            str(output_dir),
            "--image-format",
            "png",
        ]
    )
    assert exit_code == 0

    report_file = output_dir / "report.md"
    report_text = report_file.read_text(encoding="utf-8")
    image_links = MARKDOWN_IMAGE_PATTERN.findall(report_text)
    assert len(image_links) >= 7
    for rel_link in image_links:
        assert rel_link.endswith(".png"), f"Expected .png link, got {rel_link!r}"
        resolved_img = report_file.parent / rel_link
        assert resolved_img.is_file(), f"Referenced PNG image missing: {resolved_img}"
        assert resolved_img.stat().st_size > 0
