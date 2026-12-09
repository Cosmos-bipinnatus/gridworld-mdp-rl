"""Shared solver protocols, convergence utilities, tie-breaking, and immutable result types."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from gridworld_mdp.env.exact_model import TransitionModel, TransitionOutcome
from gridworld_mdp.env.grid_spec import (
    TIE_BREAK_ACTIONS,
    Action,
    AnyAction,
    Coord,
)

__all__ = [
    "ConvergenceMetrics",
    "QVIResult",
    "QVISnapshot",
    "TransitionModel",
    "TransitionOutcome",
    "VIResult",
    "VISnapshot",
    "compute_convergence_metrics",
    "select_best_action",
    "validate_solver_args",
]


@dataclass(frozen=True)
class ConvergenceMetrics:
    """Iteration-level convergence diagnostics under the dual AND criterion."""

    iteration: int
    max_abs_diff: float
    max_rel_diff_pct: float
    converged: bool


@dataclass(frozen=True)
class VISnapshot:
    """Immutable state-value iteration snapshot at iteration k."""

    iteration: int
    values: dict[Coord, float]
    policy: dict[Coord, Action | None]
    metrics: ConvergenceMetrics


@dataclass(frozen=True)
class VIResult:
    """Complete Version 1 (State-Value Iteration) solution and iteration history."""

    snapshots: tuple[VISnapshot, ...]
    final_values: dict[Coord, float]
    final_policy: dict[Coord, Action | None]
    iterations: int
    converged: bool


@dataclass(frozen=True)
class QVISnapshot:
    """Immutable Q-value iteration snapshot at iteration k."""

    iteration: int
    q_values: dict[Coord, dict[AnyAction, float]]
    derived_values: dict[Coord, float]
    policy: dict[Coord, Action | None]
    metrics: ConvergenceMetrics


@dataclass(frozen=True)
class QVIResult:
    """Complete Version 2 (Q-Value Iteration) solution and iteration history."""

    snapshots: tuple[QVISnapshot, ...]
    final_q_values: dict[Coord, dict[AnyAction, float]]
    final_values: dict[Coord, float]
    final_policy: dict[Coord, Action | None]
    iterations: int
    converged: bool


def _require_positive_finite_float(value: object, name: str) -> float:
    """Validate that value is a strictly positive finite float (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite real number, got {value!r}.")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and > 0.0, got {value!r}.")
    return result


def compute_convergence_metrics(
    prev_values: Sequence[float],
    curr_values: Sequence[float],
    iteration: int,
    abs_tol: float,
    rel_tol_pct: float,
    eps: float = 1e-12,
) -> ConvergenceMetrics:
    """Compute max absolute and safe relative percentage changes for iteration k >= 0.

    Convergence requires ``iteration >= 1`` AND both ``max_abs_diff <= abs_tol``
    AND ``max_rel_diff_pct <= rel_tol_pct`` simultaneously.
    """
    if len(prev_values) != len(curr_values):
        raise ValueError(
            f"prev_values and curr_values must have equal length, "
            f"got {len(prev_values)} and {len(curr_values)}."
        )
    if len(curr_values) == 0:
        raise ValueError("prev_values and curr_values must be non-empty.")

    if isinstance(iteration, bool) or not isinstance(iteration, int) or iteration < 0:
        raise ValueError(f"iteration must be an integer >= 0, got {iteration!r}.")

    abs_tol_val = _require_positive_finite_float(abs_tol, "abs_tol")
    rel_tol_val = _require_positive_finite_float(rel_tol_pct, "rel_tol_pct")
    eps_val = _require_positive_finite_float(eps, "eps")

    max_abs = 0.0
    max_rel = 0.0
    for prev_raw, curr_raw in zip(prev_values, curr_values, strict=True):
        prev_val = float(prev_raw)
        curr_val = float(curr_raw)
        if not math.isfinite(prev_val) or not math.isfinite(curr_val):
            raise ValueError(
                f"Iterate values must be finite, got prev={prev_raw!r}, curr={curr_raw!r}."
            )
        diff = abs(curr_val - prev_val)
        rel_pct = (diff / max(abs(curr_val), eps_val)) * 100.0
        max_abs = max(max_abs, diff)
        max_rel = max(max_rel, rel_pct)

    converged = (iteration >= 1) and (max_abs <= abs_tol_val) and (max_rel <= rel_tol_val)
    return ConvergenceMetrics(
        iteration=iteration,
        max_abs_diff=float(max_abs),
        max_rel_diff_pct=float(max_rel),
        converged=converged,
    )


def select_best_action(action_values: Mapping[Action, float]) -> Action:
    """Select the optimal directional action using canonical tie-break order ('N','E','S','W')."""
    if not action_values:
        raise ValueError("action_values must be non-empty.")

    unknown_keys = [key for key in action_values if key not in TIE_BREAK_ACTIONS]
    if unknown_keys:
        raise ValueError(
            f"action_values contains unsupported actions {unknown_keys!r}; "
            f"expected subset of {TIE_BREAK_ACTIONS}."
        )

    best_action: Action | None = None
    best_value = -math.inf

    for action in TIE_BREAK_ACTIONS:
        if action not in action_values:
            continue
        raw_val = action_values[action]
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            raise TypeError(f"Action value for {action!r} must be numeric, got {raw_val!r}.")
        val = float(raw_val)
        if math.isnan(val):
            raise ValueError(f"Action value for {action!r} is NaN.")
        if best_action is None or val > best_value:
            best_value = val
            best_action = action

    if best_action is None:
        raise ValueError("action_values yielded no valid directional action.")
    return best_action


def validate_solver_args(
    model: TransitionModel,
    gamma: float,
    abs_tol: float,
    rel_tol_pct: float,
    max_iterations: int,
) -> tuple[float, float, float, int]:
    """Validate common MDP solver arguments and return normalized primitives."""
    if not isinstance(model, TransitionModel):
        raise TypeError(
            f"model must implement TransitionModel protocol, got {type(model).__name__}."
        )

    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)):
        raise TypeError(f"gamma must be a finite real number, got {gamma!r}.")
    gamma_val = float(gamma)
    if not math.isfinite(gamma_val) or not (0.0 < gamma_val < 1.0):
        raise ValueError(f"gamma must satisfy 0.0 < gamma < 1.0, got {gamma!r}.")

    abs_tol_val = _require_positive_finite_float(abs_tol, "abs_tol")
    rel_tol_val = _require_positive_finite_float(rel_tol_pct, "rel_tol_pct")

    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, int)
        or max_iterations < 1
    ):
        raise ValueError(f"max_iterations must be an integer >= 1, got {max_iterations!r}.")

    return gamma_val, abs_tol_val, rel_tol_val, max_iterations
