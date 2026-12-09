"""Empirical Monte Carlo policy rollout evaluator for CS188 Exit-Action GridWorld."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from gridworld_mdp.env.exact_model import ExactMDPModel
from gridworld_mdp.env.grid_spec import ACTIONS, EXIT_ACTION, Action, AnyAction, Coord
from gridworld_mdp.env.simulator import GridWorldSimulator

Z_99: float = 2.575829


@dataclass(frozen=True)
class MonteCarloResult:
    """Immutable statistical summary and trajectory traces of Monte Carlo policy evaluation."""

    episodes: int
    gamma: float
    mean_return: float
    std_return: float
    se_return: float
    ci99_low: float
    ci99_high: float
    theoretical_v_start: float
    abs_error: float
    within_ci99: bool
    positive_terminal_rate: float
    negative_terminal_rate: float
    truncated_rate: float
    mean_steps: float
    episode_returns: tuple[float, ...]
    running_means: tuple[float, ...]


def _validate_policy(
    exact_model: ExactMDPModel,
    policy: Mapping[Coord, Action | None],
) -> None:
    """Validate that policy assigns a legal directional action to every non-terminal state."""
    if not isinstance(policy, Mapping):
        raise TypeError(
            f"policy must be a mapping from Coord to Action, got {type(policy).__name__}."
        )

    grid = exact_model.grid
    for state in grid.non_terminal_coords():
        if state not in policy:
            raise ValueError(f"policy is missing required non-terminal state {state!r}.")
        action = policy[state]
        if action not in ACTIONS:
            raise ValueError(f"policy[{state!r}] must be one of {ACTIONS}, got {action!r}.")


def evaluate_policy_monte_carlo(
    exact_model: ExactMDPModel,
    policy: dict[Coord, Action | None],
    gamma: float,
    theoretical_v_start: float,
    episodes: int = 10000,
    max_steps: int = 200,
    seed: int = 42,
) -> MonteCarloResult:
    """Roll out a fixed stationary policy from start state (1, 1) and verify theoretical MCR.

    Follows ``a* = policy[s]`` at non-terminal states and executes ``EXIT`` once upon
    reaching a terminal state, accumulating ``G = sum_{t=0}^{T} gamma^t * R_t`` in exact
    correspondence with the CS188 exit-action MDP formulation.
    """
    if not isinstance(exact_model, ExactMDPModel):
        raise TypeError(
            f"exact_model must be an ExactMDPModel instance, got {type(exact_model).__name__}."
        )
    _validate_policy(exact_model, policy)

    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)):
        raise TypeError(f"gamma must be a finite real number, got {gamma!r}.")
    gamma_val = float(gamma)
    if not math.isfinite(gamma_val) or not (0.0 < gamma_val < 1.0):
        raise ValueError(f"gamma must satisfy 0.0 < gamma < 1.0, got {gamma!r}.")

    if isinstance(theoretical_v_start, bool) or not isinstance(theoretical_v_start, (int, float)):
        raise TypeError(
            f"theoretical_v_start must be a finite real number, got {theoretical_v_start!r}."
        )
    v_theory = float(theoretical_v_start)
    if not math.isfinite(v_theory):
        raise ValueError(f"theoretical_v_start must be finite, got {theoretical_v_start!r}.")

    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
        raise ValueError(f"episodes must be an integer >= 1, got {episodes!r}.")
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError(f"max_steps must be an integer >= 1, got {max_steps!r}.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}.")

    simulator = GridWorldSimulator(exact_model, seed=seed)
    grid = exact_model.grid

    returns_arr = np.empty(episodes, dtype=np.float64)
    steps_arr = np.empty(episodes, dtype=np.int64)
    pos_count = 0
    neg_count = 0
    trunc_count = 0

    for ep_idx in range(episodes):
        state = simulator.reset()
        ep_return = 0.0
        discount = 1.0
        ep_steps = 0
        finished = False

        for _ in range(max_steps):
            action: AnyAction
            if grid.is_terminal(state):
                action = EXIT_ACTION
            else:
                chosen_action = policy[state]
                assert chosen_action is not None
                action = chosen_action

            next_state, reward, done = simulator.step(state, action)
            ep_return += discount * reward
            discount *= gamma_val
            ep_steps += 1

            if done:
                if reward > 0.0:
                    pos_count += 1
                elif reward < 0.0:
                    neg_count += 1
                finished = True
                break

            assert next_state is not None
            state = next_state

        if not finished:
            trunc_count += 1

        returns_arr[ep_idx] = ep_return
        steps_arr[ep_idx] = ep_steps

    mean_return = float(np.mean(returns_arr))
    std_return = float(np.std(returns_arr, ddof=1)) if episodes > 1 else 0.0
    se_return = float(std_return / math.sqrt(float(episodes)))
    ci99_low = float(mean_return - Z_99 * se_return)
    ci99_high = float(mean_return + Z_99 * se_return)
    abs_error = float(abs(mean_return - v_theory))
    within_ci99 = bool((ci99_low - 1e-12) <= v_theory <= (ci99_high + 1e-12))

    running_arr = np.cumsum(returns_arr) / np.arange(1, episodes + 1, dtype=np.float64)

    return MonteCarloResult(
        episodes=episodes,
        gamma=gamma_val,
        mean_return=mean_return,
        std_return=std_return,
        se_return=se_return,
        ci99_low=ci99_low,
        ci99_high=ci99_high,
        theoretical_v_start=v_theory,
        abs_error=abs_error,
        within_ci99=within_ci99,
        positive_terminal_rate=float(pos_count / episodes),
        negative_terminal_rate=float(neg_count / episodes),
        truncated_rate=float(trunc_count / episodes),
        mean_steps=float(np.mean(steps_arr)),
        episode_returns=tuple(float(val) for val in returns_arr),
        running_means=tuple(float(val) for val in running_arr),
    )
