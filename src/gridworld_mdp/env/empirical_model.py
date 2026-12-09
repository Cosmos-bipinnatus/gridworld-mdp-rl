"""Mode B Model-Based RL empirical transition counter and estimator (TC -> TP)."""

from __future__ import annotations

import logging
from collections.abc import Mapping

import numpy as np

from gridworld_mdp.config import VALID_SAMPLING_MODES, SamplingMode
from gridworld_mdp.env.exact_model import ExactMDPModel, TransitionOutcome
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
from gridworld_mdp.env.simulator import GridWorldSimulator

logger = logging.getLogger(__name__)


def _resolve_simulator(
    source: GridWorldSimulator | ExactMDPModel | None,
    simulator: GridWorldSimulator | None,
    exact_model: ExactMDPModel | None,
    seed: int | None,
) -> tuple[GridWorldSimulator, int]:
    """Resolve mutually exclusive simulator/model constructor inputs and action RNG seed."""
    provided = [item for item in (source, simulator, exact_model) if item is not None]
    if len(provided) != 1:
        raise ValueError(
            "Provide exactly one of positional 'source', keyword 'simulator', "
            "or keyword 'exact_model'."
        )

    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}.")

    target = provided[0]
    if isinstance(target, GridWorldSimulator):
        action_seed = target.seed if seed is None else seed
        return target, action_seed
    if isinstance(target, ExactMDPModel):
        sim_seed = 42 if seed is None else seed
        return GridWorldSimulator(target, seed=sim_seed), sim_seed

    raise TypeError(f"Expected GridWorldSimulator or ExactMDPModel, got {type(target).__name__}.")


class EmpiricalMDPModel:
    """Empirical MDP transition model estimated via simulated counts (TC -> TP).

    Conforms strictly to the ``TransitionModel`` protocol so Value Iteration (V1)
    and Q-Value Iteration (V2) operate identically across Mode A and Mode B.
    """

    def __init__(
        self,
        source: GridWorldSimulator | ExactMDPModel | None = None,
        samples_per_sa: int = 10000,
        sampling_mode: SamplingMode = "uniform",
        *,
        simulator: GridWorldSimulator | None = None,
        exact_model: ExactMDPModel | None = None,
        seed: int | None = None,
        max_episode_steps: int = 200,
    ) -> None:
        if isinstance(samples_per_sa, bool) or not isinstance(samples_per_sa, int):
            raise TypeError(f"samples_per_sa must be an integer, got {samples_per_sa!r}.")
        if samples_per_sa < 1:
            raise ValueError(f"samples_per_sa must be >= 1, got {samples_per_sa!r}.")

        if sampling_mode not in VALID_SAMPLING_MODES:
            raise ValueError(
                f"sampling_mode must be one of {sorted(VALID_SAMPLING_MODES)}, "
                f"got {sampling_mode!r}."
            )

        if (
            isinstance(max_episode_steps, bool)
            or not isinstance(max_episode_steps, int)
            or max_episode_steps < 1
        ):
            raise ValueError(
                f"max_episode_steps must be an integer >= 1, got {max_episode_steps!r}."
            )

        sim, action_seed = _resolve_simulator(source, simulator, exact_model, seed)

        self._grid: GridSpec = sim.grid
        self._living_reward: float = sim.exact_model.living_reward
        self._samples_per_sa: int = samples_per_sa
        self._sampling_mode: SamplingMode = sampling_mode
        self._max_episode_steps: int = max_episode_steps

        num_cells = self._grid.num_cells
        self._tc_matrices: dict[Action, np.ndarray] = {
            action: np.zeros((num_cells, num_cells), dtype=np.int64) for action in ACTIONS
        }
        self._tp_matrices: dict[Action, np.ndarray] = {
            action: np.zeros((num_cells, num_cells), dtype=np.float64) for action in ACTIONS
        }
        self._terminal_exit_counts: dict[Coord, int] = {
            term_coord: 0 for term_coord in self._grid.terminal_coords()
        }
        self._total_non_terminal_samples: int = 0
        self._unvisited_pairs: tuple[tuple[Coord, Action], ...] = ()
        self._transitions_cache: dict[tuple[Coord, AnyAction], tuple[TransitionOutcome, ...]] = {}

        if sampling_mode == "uniform":
            self._collect_uniform_samples(sim)
        else:
            action_rng = np.random.default_rng(np.random.SeedSequence([action_seed, 1]))
            self._collect_random_trajectory_samples(sim, action_rng)

        self._normalize_counts_and_build_cache()

    @classmethod
    def from_tc_matrices(
        cls,
        tc_matrices: Mapping[Action, np.ndarray],
        *,
        grid: GridSpec = DEFAULT_GRID,
        living_reward: float = 0.0,
        samples_per_sa: int = 1,
        sampling_mode: SamplingMode = "uniform",
    ) -> EmpiricalMDPModel:
        """Construct an EmpiricalMDPModel directly from pre-collected 12x12 int64 count matrices."""
        instance = object.__new__(cls)
        instance._grid = grid
        instance._living_reward = float(living_reward)
        instance._samples_per_sa = samples_per_sa
        instance._sampling_mode = sampling_mode
        instance._max_episode_steps = 200

        num_cells = grid.num_cells
        validated_tc: dict[Action, np.ndarray] = {}
        total_samples = 0
        for action in ACTIONS:
            if action not in tc_matrices:
                raise ValueError(f"Missing action {action!r} in tc_matrices.")
            arr = np.asarray(tc_matrices[action], dtype=np.int64).copy()
            if arr.shape != (num_cells, num_cells):
                raise ValueError(
                    f"tc_matrices[{action!r}] must have shape {(num_cells, num_cells)}, "
                    f"got {arr.shape}."
                )
            if np.any(arr < 0):
                raise ValueError(f"tc_matrices[{action!r}] contains negative counts.")
            for idx in range(num_cells):
                coord = grid.index_to_coord(idx)
                if grid.is_wall(coord) or grid.is_terminal(coord):
                    arr[idx, :] = 0
            validated_tc[action] = arr
            total_samples += int(np.sum(arr))

        instance._tc_matrices = validated_tc
        instance._tp_matrices = {
            action: np.zeros((num_cells, num_cells), dtype=np.float64) for action in ACTIONS
        }
        instance._terminal_exit_counts = {term_coord: 0 for term_coord in grid.terminal_coords()}
        instance._total_non_terminal_samples = total_samples
        instance._unvisited_pairs = ()
        instance._transitions_cache = {}
        instance._normalize_counts_and_build_cache()
        return instance

    @property
    def grid(self) -> GridSpec:
        """Underlying GridSpec coordinate and topology specification."""
        return self._grid

    @property
    def living_reward(self) -> float:
        """Step reward awarded on every non-terminal directional transition."""
        return self._living_reward

    @property
    def samples_per_sa(self) -> int:
        """Configured sample count per non-terminal (state, action) pair."""
        return self._samples_per_sa

    @property
    def sampling_mode(self) -> SamplingMode:
        """Empirical data collection strategy ('uniform' or 'random_trajectory')."""
        return self._sampling_mode

    @property
    def total_non_terminal_samples(self) -> int:
        """Total number of simulated directional transitions collected."""
        return self._total_non_terminal_samples

    @property
    def unvisited_pairs(self) -> tuple[tuple[Coord, Action], ...]:
        """Non-terminal reachable (state, action) pairs with zero observed transitions."""
        return self._unvisited_pairs

    @property
    def terminal_exit_counts(self) -> dict[Coord, int]:
        """Observed terminal EXIT execution counts keyed by terminal coordinate."""
        return dict(self._terminal_exit_counts)

    def _collect_uniform_samples(self, sim: GridWorldSimulator) -> None:
        """Collect exactly samples_per_sa simulated transitions for each non-terminal (s, a)."""
        for state in self._grid.non_terminal_coords():
            s_idx = self._grid.coord_to_index(state)
            for action in ACTIONS:
                tc_mat = self._tc_matrices[action]
                for _ in range(self._samples_per_sa):
                    next_state, _reward, _done = sim.step(state, action)
                    if next_state is None:
                        raise RuntimeError(
                            f"Non-terminal transition from {state!r} via {action!r} "
                            "unexpectedly produced absorbing state None."
                        )
                    sp_idx = self._grid.coord_to_index(next_state)
                    tc_mat[s_idx, sp_idx] += 1
                    self._total_non_terminal_samples += 1

        for term_state in self._grid.terminal_coords():
            next_state, _reward, done = sim.step(term_state, EXIT_ACTION)
            if next_state is not None or not done:
                raise RuntimeError(
                    f"Terminal EXIT from {term_state!r} failed to reach absorbing state."
                )
            self._terminal_exit_counts[term_state] += 1

    def _collect_random_trajectory_samples(
        self,
        sim: GridWorldSimulator,
        action_rng: np.random.Generator,
    ) -> None:
        """Collect episodic random trajectories from start up to 36 * samples_per_sa steps."""
        non_terminal_count = len(self._grid.non_terminal_coords())
        budget = non_terminal_count * len(ACTIONS) * self._samples_per_sa

        state = sim.reset()
        episode_steps = 0

        while self._total_non_terminal_samples < budget:
            if self._grid.is_terminal(state):
                _next, _reward, _done = sim.step(state, EXIT_ACTION)
                self._terminal_exit_counts[state] += 1
                state = sim.reset()
                episode_steps = 0
                continue

            action_idx = int(action_rng.integers(0, len(ACTIONS)))
            action = ACTIONS[action_idx]
            next_state, _reward, done = sim.step(state, action)
            if next_state is None:
                raise RuntimeError(
                    f"Non-terminal transition from {state!r} via {action!r} "
                    "unexpectedly produced absorbing state None."
                )

            s_idx = self._grid.coord_to_index(state)
            sp_idx = self._grid.coord_to_index(next_state)
            self._tc_matrices[action][s_idx, sp_idx] += 1
            self._total_non_terminal_samples += 1
            episode_steps += 1

            if done:
                state = sim.reset()
                episode_steps = 0
            elif self._grid.is_terminal(next_state):
                _exit_next, _exit_reward, _exit_done = sim.step(next_state, EXIT_ACTION)
                self._terminal_exit_counts[next_state] += 1
                state = sim.reset()
                episode_steps = 0
            elif episode_steps >= self._max_episode_steps:
                state = sim.reset()
                episode_steps = 0
            else:
                state = next_state

    def _normalize_counts_and_build_cache(self) -> None:
        """Normalize TC -> TP safely with a zero-count guard and build outcome tuples."""
        unvisited: list[tuple[Coord, Action]] = []
        all_coords = self._grid.all_coords()

        for state in self._grid.non_terminal_coords():
            s_idx = self._grid.coord_to_index(state)
            for action in ACTIONS:
                tc_row = self._tc_matrices[action][s_idx]
                row_sum = int(np.sum(tc_row))
                tp_row = self._tp_matrices[action][s_idx]

                if row_sum == 0:
                    tp_row[:] = 0.0
                    unvisited.append((state, action))
                    self._transitions_cache[(state, action)] = ()
                else:
                    tp_row[:] = tc_row.astype(np.float64) / float(row_sum)
                    outcomes = tuple(
                        TransitionOutcome(
                            next_state=all_coords[sp_idx],
                            prob=float(tp_row[sp_idx]),
                            reward=self._living_reward,
                        )
                        for sp_idx in range(self._grid.num_cells)
                        if tp_row[sp_idx] > 0.0
                    )
                    self._transitions_cache[(state, action)] = outcomes

        self._unvisited_pairs = tuple(unvisited)
        if self._unvisited_pairs:
            formatted = ", ".join(f"({s}, {a})" for s, a in self._unvisited_pairs)
            logger.warning(
                "EmpiricalMDPModel (%s mode) encountered %d unvisited non-terminal "
                "(state, action) pairs; TP rows kept at 0.0: %s",
                self._sampling_mode,
                len(self._unvisited_pairs),
                formatted,
            )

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
        """Return empirical (next_state, prob, reward) outcomes for a legal (state, action)."""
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

    def tc_matrices(self) -> dict[Action, np.ndarray]:
        """Return defensive copies of the four 12x12 int64 transition count matrices."""
        return {action: matrix.copy() for action, matrix in self._tc_matrices.items()}

    def tp_matrices(self) -> dict[Action, np.ndarray]:
        """Return defensive copies of the four 12x12 float64 transition probability matrices."""
        return {action: matrix.copy() for action, matrix in self._tp_matrices.items()}

    def max_tp_error(self, exact_model: ExactMDPModel) -> float:
        """Compute max_{a in {N,S,W,E}} ||TP_emp[a] - TP_exact[a]||_inf (entrywise supremum)."""
        if exact_model.grid != self._grid:
            raise ValueError("exact_model.grid does not match EmpiricalMDPModel.grid.")
        exact_tp = exact_model.tp_matrices()
        return float(
            max(np.max(np.abs(self._tp_matrices[action] - exact_tp[action])) for action in ACTIONS)
        )

    def mean_abs_tp_error(self, exact_model: ExactMDPModel) -> float:
        """Compute mean absolute TP error over the 9 non-terminal reachable states."""
        if exact_model.grid != self._grid:
            raise ValueError("exact_model.grid does not match EmpiricalMDPModel.grid.")
        exact_tp = exact_model.tp_matrices()
        non_term_indices = [
            self._grid.coord_to_index(coord) for coord in self._grid.non_terminal_coords()
        ]
        diffs = [
            np.abs(
                self._tp_matrices[action][non_term_indices, :]
                - exact_tp[action][non_term_indices, :]
            )
            for action in ACTIONS
        ]
        return float(np.mean(diffs))


EmpiricalTransitionModel = EmpiricalMDPModel
