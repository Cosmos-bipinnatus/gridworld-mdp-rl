"""Deterministic-seed stochastic step simulator for CS188 GridWorld."""

from __future__ import annotations

import numpy as np

from gridworld_mdp.env.exact_model import ExactMDPModel
from gridworld_mdp.env.grid_spec import AnyAction, Coord, GridSpec


class GridWorldSimulator:
    """Seeded environment simulator backed by an analytical ExactMDPModel."""

    def __init__(self, exact_model: ExactMDPModel, seed: int = 42) -> None:
        if not isinstance(exact_model, ExactMDPModel):
            raise TypeError(f"exact_model must be an ExactMDPModel instance, got {exact_model!r}.")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"seed must be a non-negative integer, got {seed!r}.")

        self._exact_model: ExactMDPModel = exact_model
        self._seed: int = seed
        self._rng: np.random.Generator = np.random.default_rng(seed)

    @property
    def exact_model(self) -> ExactMDPModel:
        """Underlying ExactMDPModel governing ground-truth transition probabilities."""
        return self._exact_model

    @property
    def grid(self) -> GridSpec:
        """GridSpec topology of the simulated environment."""
        return self._exact_model.grid

    @property
    def seed(self) -> int:
        """Initial integer seed used to construct the internal numpy Generator."""
        return self._seed

    def reset(self) -> Coord:
        """Return the canonical start coordinate (1, 1) without resetting the RNG stream."""
        return self._exact_model.grid.start

    def step(self, state: Coord, action: AnyAction) -> tuple[Coord | None, float, bool]:
        """Sample a single transition (next_state, reward, done) from (state, action).

        Entering a terminal cell such as (4, 3) or (4, 2) returns ``done=False`` and
        awards ``living_reward`` because the mandatory CS188 ``EXIT`` action has not
        yet been executed. Executing ``EXIT`` from a terminal cell transitions to
        ``None`` (the virtual post-exit absorbing state) with ``done=True`` and
        awards the terminal reward.
        """
        outcomes = self._exact_model.transitions(state, action)
        if len(outcomes) == 1 and outcomes[0].next_state is None:
            terminal_outcome = outcomes[0]
            return (None, terminal_outcome.reward, True)

        draw = float(self._rng.random())
        cumulative = 0.0
        chosen = outcomes[-1]
        for outcome in outcomes:
            cumulative += outcome.prob
            if draw < cumulative:
                chosen = outcome
                break

        done = chosen.next_state is None
        return (chosen.next_state, chosen.reward, done)
