"""Shared TransitionModel protocol and Mode A analytical MDP model (ExactMDPModel)."""

from __future__ import annotations

import math
from typing import NamedTuple, Protocol, runtime_checkable

import numpy as np

from gridworld_mdp.config import EnvConfig
from gridworld_mdp.env.grid_spec import (
    ABSORBING_STATE,
    ACTIONS,
    DEFAULT_GRID,
    EXIT_ACTION,
    Action,
    AnyAction,
    Coord,
    GridSpec,
)


class TransitionOutcome(NamedTuple):
    """Single stochastic outcome (s', T(s, a, s'), R(s, a, s')) of taking action a in state s."""

    next_state: Coord | None
    prob: float
    reward: float


@runtime_checkable
class TransitionModel(Protocol):
    """Read-only MDP transition and reward interface shared by Mode A and Mode B solvers."""

    @property
    def grid(self) -> GridSpec:
        """Underlying GridSpec coordinate and topology specification."""
        ...

    @property
    def living_reward(self) -> float:
        """Step reward awarded on every non-terminal directional transition."""
        ...

    def transitions(self, state: Coord, action: AnyAction) -> tuple[TransitionOutcome, ...]:
        """Return all outcomes (next_state, prob, reward) for a legal (state, action) pair."""
        ...

    def tp_matrices(self) -> dict[Action, np.ndarray]:
        """Return four 12x12 float64 transition probability matrices keyed by ('N','S','W','E')."""
        ...


class ExactMDPModel:
    """Analytical CS188 GridWorld MDP model with perpendicular slip noise and EXIT actions."""

    def __init__(
        self,
        grid: GridSpec = DEFAULT_GRID,
        noise: float = 0.2,
        living_reward: float = 0.0,
    ) -> None:
        if not isinstance(grid, GridSpec):
            raise TypeError(f"grid must be a GridSpec instance, got {grid!r}.")
        if isinstance(noise, bool) or not isinstance(noise, (int, float)):
            raise TypeError(f"noise must be a finite real number, got {noise!r}.")
        noise_val = float(noise)
        if not math.isfinite(noise_val) or not (0.0 <= noise_val <= 1.0):
            raise ValueError(f"noise must satisfy 0.0 <= noise <= 1.0, got {noise!r}.")

        if isinstance(living_reward, bool) or not isinstance(living_reward, (int, float)):
            raise TypeError(f"living_reward must be a finite real number, got {living_reward!r}.")
        living_val = float(living_reward)
        if not math.isfinite(living_val):
            raise ValueError(f"living_reward must be finite, got {living_reward!r}.")

        self._grid: GridSpec = grid
        self._noise: float = noise_val
        self._living_reward: float = living_val

        self._transitions_cache: dict[tuple[Coord, AnyAction], tuple[TransitionOutcome, ...]] = {}
        self._tp_matrices: dict[Action, np.ndarray] = {
            action: np.zeros((grid.num_cells, grid.num_cells), dtype=np.float64)
            for action in ACTIONS
        }
        self._build_exact_dynamics()

    @classmethod
    def from_env_config(
        cls,
        env_config: EnvConfig,
        grid: GridSpec = DEFAULT_GRID,
    ) -> ExactMDPModel:
        """Construct an ExactMDPModel directly from a validated EnvConfig."""
        return cls(
            grid=grid,
            noise=env_config.noise,
            living_reward=env_config.living_reward,
        )

    @property
    def grid(self) -> GridSpec:
        """Underlying GridSpec coordinate and topology specification."""
        return self._grid

    @property
    def noise(self) -> float:
        """Total perpendicular slip probability mass (split equally left and right)."""
        return self._noise

    @property
    def living_reward(self) -> float:
        """Step reward awarded on every non-terminal directional transition."""
        return self._living_reward

    def _build_exact_dynamics(self) -> None:
        """Precompute exact transition outcomes and 12x12 TP matrices."""
        intended_prob = 1.0 - self._noise
        slip_prob = self._noise / 2.0

        for state in self._grid.non_terminal_coords():
            s_idx = self._grid.coord_to_index(state)
            for action in ACTIONS:
                left_act, right_act = self._grid.perpendicular_actions(action)
                branches: tuple[tuple[Coord, float], ...] = (
                    (self._grid.attempt_move(state, action), intended_prob),
                    (self._grid.attempt_move(state, left_act), slip_prob),
                    (self._grid.attempt_move(state, right_act), slip_prob),
                )

                aggregated: dict[Coord, float] = {}
                for next_coord, prob in branches:
                    if prob > 0.0:
                        aggregated[next_coord] = aggregated.get(next_coord, 0.0) + prob

                outcomes = tuple(
                    TransitionOutcome(
                        next_state=next_coord,
                        prob=prob,
                        reward=self._living_reward,
                    )
                    for next_coord, prob in aggregated.items()
                )
                self._transitions_cache[(state, action)] = outcomes

                tp_mat = self._tp_matrices[action]
                for next_coord, prob in aggregated.items():
                    sp_idx = self._grid.coord_to_index(next_coord)
                    tp_mat[s_idx, sp_idx] = prob

        for term_state in self._grid.terminal_coords():
            exit_reward = float(self._grid.terminals[term_state])
            self._transitions_cache[(term_state, EXIT_ACTION)] = (
                TransitionOutcome(
                    next_state=ABSORBING_STATE,
                    prob=1.0,
                    reward=exit_reward,
                ),
            )

    def transitions(self, state: Coord, action: AnyAction) -> tuple[TransitionOutcome, ...]:
        """Return exact (next_state, prob, reward) outcomes for a legal (state, action) pair."""
        cached = self._transitions_cache.get((state, action))
        if cached is not None:
            return cached
        if not self._grid.is_reachable(state):
            raise ValueError(
                f"State {state!r} is not a reachable GridWorld state (wall or out of bounds)."
            )
        legal = self._grid.legal_actions(state)
        raise ValueError(
            f"Illegal action {action!r} at state {state!r}; legal actions are {legal}."
        )

    def tp_matrices(self) -> dict[Action, np.ndarray]:
        """Return defensive copies of the four 12x12 float64 transition probability matrices."""
        return {action: matrix.copy() for action, matrix in self._tp_matrices.items()}
