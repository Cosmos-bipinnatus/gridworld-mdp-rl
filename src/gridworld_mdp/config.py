"""Typed YAML configuration loading, validation, and snapshot persistence."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

SamplingMode = Literal["uniform", "random_trajectory"]
ReportImageFormat = Literal["svg", "png"]

VALID_SAMPLING_MODES: frozenset[str] = frozenset({"uniform", "random_trajectory"})
VALID_REPORT_IMAGE_FORMATS: frozenset[str] = frozenset({"svg", "png"})


def _require_float(value: Any, name: str) -> float:
    """Validate and coerce a finite numeric value to float, rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite real number, got {value!r}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return result


def _require_int(value: Any, name: str, *, minimum: int = 1) -> int:
    """Validate an integer value against a lower bound, rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {value!r}.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}.")
    return value


def _validate_gamma(gamma: float, name: str = "gamma") -> float:
    """Validate that a discount factor strictly satisfies 0.0 < gamma < 1.0."""
    val = _require_float(gamma, name)
    if not (0.0 < val < 1.0):
        raise ValueError(f"{name} must satisfy 0.0 < {name} < 1.0, got {val!r}.")
    return val


def _validate_noise(noise: float) -> float:
    """Validate that transition noise satisfies 0.0 <= noise <= 1.0."""
    val = _require_float(noise, "noise")
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"noise must satisfy 0.0 <= noise <= 1.0, got {val!r}.")
    return val


@dataclass(frozen=True)
class EnvConfig:
    """Analytical GridWorld environment parameters."""

    gamma: float = 0.9
    noise: float = 0.2
    living_reward: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "gamma", _validate_gamma(self.gamma, "gamma"))
        object.__setattr__(self, "noise", _validate_noise(self.noise))
        object.__setattr__(
            self,
            "living_reward",
            _require_float(self.living_reward, "living_reward"),
        )


@dataclass(frozen=True)
class SolverConfig:
    """Bellman solver dual convergence criterion and iteration budget."""

    abs_tol: float = 1.0e-8
    rel_tol_pct: float = 1.0e-6
    max_iterations: int = 10000

    def __post_init__(self) -> None:
        abs_tol = _require_float(self.abs_tol, "abs_tol")
        if abs_tol <= 0.0:
            raise ValueError(f"abs_tol must be > 0.0, got {abs_tol!r}.")
        rel_tol_pct = _require_float(self.rel_tol_pct, "rel_tol_pct")
        if rel_tol_pct <= 0.0:
            raise ValueError(f"rel_tol_pct must be > 0.0, got {rel_tol_pct!r}.")
        max_iterations = _require_int(self.max_iterations, "max_iterations", minimum=1)

        object.__setattr__(self, "abs_tol", abs_tol)
        object.__setattr__(self, "rel_tol_pct", rel_tol_pct)
        object.__setattr__(self, "max_iterations", max_iterations)


@dataclass(frozen=True)
class EmpiricalConfig:
    """Mode B Model-Based RL empirical transition estimation parameters."""

    samples_per_sa: int = 10000
    sample_sweep: tuple[int, ...] = (50, 100, 500, 1000, 5000, 10000)
    sampling_mode: SamplingMode = "uniform"

    def __post_init__(self) -> None:
        samples_per_sa = _require_int(
            self.samples_per_sa,
            "empirical_samples_per_sa",
            minimum=1,
        )
        if isinstance(self.sample_sweep, (str, bytes)) or not isinstance(
            self.sample_sweep,
            Sequence,
        ):
            raise TypeError(
                f"empirical_sample_sweep must be a sequence of positive integers, "
                f"got {self.sample_sweep!r}."
            )
        sweep_tuple = tuple(
            _require_int(item, "empirical_sample_sweep element", minimum=1)
            for item in self.sample_sweep
        )
        if not sweep_tuple:
            raise ValueError("empirical_sample_sweep must be non-empty.")

        if self.sampling_mode not in VALID_SAMPLING_MODES:
            raise ValueError(
                f"empirical_sampling_mode must be one of {sorted(VALID_SAMPLING_MODES)}, "
                f"got {self.sampling_mode!r}."
            )

        object.__setattr__(self, "samples_per_sa", samples_per_sa)
        object.__setattr__(self, "sample_sweep", sweep_tuple)


@dataclass(frozen=True)
class MonteCarloConfig:
    """Monte Carlo empirical policy rollout evaluation parameters."""

    episodes: int = 10000
    max_steps: int = 200

    def __post_init__(self) -> None:
        episodes = _require_int(self.episodes, "mc_episodes", minimum=1)
        max_steps = _require_int(self.max_steps, "mc_max_steps", minimum=1)
        object.__setattr__(self, "episodes", episodes)
        object.__setattr__(self, "max_steps", max_steps)


@dataclass(frozen=True)
class ReportConfig:
    """Output directory and figure format settings for report generation."""

    image_format: ReportImageFormat = "svg"
    output_dir: Path = Path("outputs/final_report")

    def __post_init__(self) -> None:
        if self.image_format not in VALID_REPORT_IMAGE_FORMATS:
            raise ValueError(
                f"report_image_format must be one of {sorted(VALID_REPORT_IMAGE_FORMATS)}, "
                f"got {self.image_format!r}."
            )
        if isinstance(self.output_dir, str):
            if not self.output_dir.strip():
                raise ValueError("output_dir must be a non-empty path.")
            output_path = Path(self.output_dir)
        elif isinstance(self.output_dir, Path):
            if not str(self.output_dir).strip():
                raise ValueError("output_dir must be a non-empty path.")
            output_path = self.output_dir
        else:
            raise TypeError(f"output_dir must be a Path or string, got {self.output_dir!r}.")
        object.__setattr__(self, "output_dir", output_path)


@dataclass(frozen=True)
class ExperimentConfig:
    """Complete configuration for a Mode A / Mode B GridWorld experiment."""

    env: EnvConfig
    solver: SolverConfig
    empirical: EmpiricalConfig
    monte_carlo: MonteCarloConfig
    report: ReportConfig
    seed: int = 42

    def __post_init__(self) -> None:
        seed = _require_int(self.seed, "seed", minimum=0)
        object.__setattr__(self, "seed", seed)


@dataclass(frozen=True)
class GammaSweepConfig:
    """Configuration for a discount factor (gamma) sensitivity sweep."""

    gammas: tuple[float, ...]
    noise: float = 0.2
    living_reward: float = 0.0
    solver: SolverConfig = SolverConfig()
    seed: int = 42
    report: ReportConfig = ReportConfig(output_dir=Path("outputs/gamma_sweep"))

    def __post_init__(self) -> None:
        if isinstance(self.gammas, (str, bytes)) or not isinstance(self.gammas, Sequence):
            raise TypeError(
                f"gammas must be a sequence of discount factors in (0.0, 1.0), got {self.gammas!r}."
            )
        gammas_tuple = tuple(_validate_gamma(item, "gamma") for item in self.gammas)
        if not gammas_tuple:
            raise ValueError("gammas must be non-empty.")

        noise = _validate_noise(self.noise)
        living_reward = _require_float(self.living_reward, "living_reward")
        seed = _require_int(self.seed, "seed", minimum=0)

        object.__setattr__(self, "gammas", gammas_tuple)
        object.__setattr__(self, "noise", noise)
        object.__setattr__(self, "living_reward", living_reward)
        object.__setattr__(self, "seed", seed)


def _read_yaml_mapping(path: Path) -> dict[str, Any]:
    """Read a UTF-8 YAML file and ensure its root object is a mapping."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, Mapping):
        raise TypeError(
            f"Configuration file {config_path} must contain a YAML mapping, "
            f"got {type(raw).__name__}."
        )
    return dict(raw)


def _require_key(mapping: Mapping[str, Any], key: str, source: Path) -> Any:
    """Retrieve a required configuration key or raise a descriptive ValueError."""
    if key not in mapping:
        raise ValueError(f"Missing required configuration key {key!r} in {source}.")
    return mapping[key]


def load_experiment_config(path: Path) -> ExperimentConfig:
    """Load and validate an ExperimentConfig from a UTF-8 YAML file."""
    config_path = Path(path)
    data = _read_yaml_mapping(config_path)

    env = EnvConfig(
        gamma=_require_key(data, "gamma", config_path),
        noise=_require_key(data, "noise", config_path),
        living_reward=_require_key(data, "living_reward", config_path),
    )
    solver = SolverConfig(
        abs_tol=_require_key(data, "abs_tol", config_path),
        rel_tol_pct=_require_key(data, "rel_tol_pct", config_path),
        max_iterations=_require_key(data, "max_iterations", config_path),
    )
    empirical = EmpiricalConfig(
        samples_per_sa=_require_key(data, "empirical_samples_per_sa", config_path),
        sample_sweep=_require_key(data, "empirical_sample_sweep", config_path),
        sampling_mode=_require_key(data, "empirical_sampling_mode", config_path),
    )
    monte_carlo = MonteCarloConfig(
        episodes=_require_key(data, "mc_episodes", config_path),
        max_steps=_require_key(data, "mc_max_steps", config_path),
    )
    report = ReportConfig(
        image_format=_require_key(data, "report_image_format", config_path),
        output_dir=Path(_require_key(data, "output_dir", config_path)),
    )
    seed = _require_key(data, "seed", config_path)

    return ExperimentConfig(
        env=env,
        solver=solver,
        empirical=empirical,
        monte_carlo=monte_carlo,
        report=report,
        seed=seed,
    )


def load_gamma_sweep_config(path: Path) -> GammaSweepConfig:
    """Load and validate a GammaSweepConfig from a UTF-8 YAML file."""
    config_path = Path(path)
    data = _read_yaml_mapping(config_path)

    solver = SolverConfig(
        abs_tol=data.get("abs_tol", 1.0e-8),
        rel_tol_pct=data.get("rel_tol_pct", 1.0e-6),
        max_iterations=data.get("max_iterations", 10000),
    )
    report = ReportConfig(
        image_format=data.get("report_image_format", "svg"),
        output_dir=Path(data.get("output_dir", "outputs/gamma_sweep")),
    )

    return GammaSweepConfig(
        gammas=_require_key(data, "gammas", config_path),
        noise=_require_key(data, "noise", config_path),
        living_reward=_require_key(data, "living_reward", config_path),
        solver=solver,
        seed=data.get("seed", 42),
        report=report,
    )


def config_to_dict(config: ExperimentConfig | GammaSweepConfig) -> dict[str, Any]:
    """Serialize a typed configuration object into a plain YAML-safe dictionary."""
    if isinstance(config, ExperimentConfig):
        return {
            "gamma": config.env.gamma,
            "noise": config.env.noise,
            "living_reward": config.env.living_reward,
            "abs_tol": config.solver.abs_tol,
            "rel_tol_pct": config.solver.rel_tol_pct,
            "max_iterations": config.solver.max_iterations,
            "seed": config.seed,
            "empirical_samples_per_sa": config.empirical.samples_per_sa,
            "empirical_sample_sweep": list(config.empirical.sample_sweep),
            "empirical_sampling_mode": config.empirical.sampling_mode,
            "mc_episodes": config.monte_carlo.episodes,
            "mc_max_steps": config.monte_carlo.max_steps,
            "report_image_format": config.report.image_format,
            "output_dir": config.report.output_dir.as_posix(),
        }
    if isinstance(config, GammaSweepConfig):
        return {
            "gammas": list(config.gammas),
            "noise": config.noise,
            "living_reward": config.living_reward,
            "abs_tol": config.solver.abs_tol,
            "rel_tol_pct": config.solver.rel_tol_pct,
            "max_iterations": config.solver.max_iterations,
            "seed": config.seed,
            "report_image_format": config.report.image_format,
            "output_dir": config.report.output_dir.as_posix(),
        }
    raise TypeError(f"Unsupported configuration type: {type(config).__name__}.")


def save_config_snapshot(
    config: ExperimentConfig | GammaSweepConfig,
    output_path: Path,
) -> Path:
    """Persist a configuration snapshot to disk as UTF-8 YAML."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = config_to_dict(config)
    with destination.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False, allow_unicode=False)
    return destination
