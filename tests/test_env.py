"""Unit tests for GridSpec coordinate SSOT, ExactMDPModel, Simulator, and EmpiricalMDPModel."""

from __future__ import annotations

import itertools
import logging

import numpy as np
import pytest

from gridworld_mdp.env import (
    ABSORBING_STATE,
    ACTIONS,
    EXIT_ACTION,
    TIE_BREAK_ACTIONS,
    Action,
    AnyAction,
    Coord,
    EmpiricalMDPModel,
    ExactMDPModel,
    GridSpec,
    GridWorldSimulator,
    TransitionModel,
    TransitionOutcome,
)


def test_grid_spec_canonical_ordering_and_index_bijection() -> None:
    """Verify canonical 1-based (col, row) ordering and 0..11 index bijection."""
    grid = GridSpec()

    expected_all: tuple[Coord, ...] = (
        (1, 1),
        (2, 1),
        (3, 1),
        (4, 1),
        (1, 2),
        (2, 2),
        (3, 2),
        (4, 2),
        (1, 3),
        (2, 3),
        (3, 3),
        (4, 3),
    )
    assert grid.num_cells == 12
    assert grid.all_coords() == expected_all
    assert len(grid.reachable_coords()) == 11
    assert (2, 2) not in grid.reachable_coords()
    assert len(grid.non_terminal_coords()) == 9
    assert grid.terminal_coords() == ((4, 2), (4, 3))

    for expected_idx, coord in enumerate(expected_all):
        idx = grid.coord_to_index(coord)
        assert idx == expected_idx
        assert grid.index_to_coord(idx) == coord
        assert grid.coord_label(coord) == f"({coord[0]},{coord[1]})"

    assert grid.coord_to_index((2, 2)) == 5
    assert grid.coord_to_index((4, 2)) == 7
    assert grid.coord_to_index((4, 3)) == 11

    with pytest.raises(ValueError, match="out of bounds"):
        grid.coord_to_index((0, 1))
    with pytest.raises(ValueError, match="out of range"):
        grid.index_to_coord(12)


def test_grid_spec_roles_actions_and_geometry() -> None:
    """Verify cell role predicates, legal actions, tie-break constants, and move collisions."""
    grid = GridSpec()

    assert ACTIONS == ("N", "S", "W", "E")
    assert TIE_BREAK_ACTIONS == ("N", "E", "S", "W")
    assert EXIT_ACTION == "EXIT"
    assert ABSORBING_STATE is None

    assert grid.is_wall((2, 2))
    assert not grid.is_wall((1, 1))
    assert grid.is_terminal((4, 3))
    assert grid.is_terminal((4, 2))
    assert not grid.is_terminal((3, 3))

    assert grid.legal_actions((1, 1)) == ("N", "S", "W", "E")
    assert grid.legal_actions((4, 3)) == ("EXIT",)
    assert grid.legal_actions((4, 2)) == ("EXIT",)
    assert grid.legal_actions((2, 2)) == ()

    # Boundary and wall collisions stay in place
    assert grid.attempt_move((1, 1), "W") == (1, 1)
    assert grid.attempt_move((1, 1), "S") == (1, 1)
    assert grid.attempt_move((1, 1), "N") == (1, 2)
    assert grid.attempt_move((3, 2), "W") == (3, 2)  # Bumps into wall (2, 2)
    assert grid.attempt_move((2, 1), "N") == (2, 1)  # Bumps into wall (2, 2)
    assert grid.attempt_move((2, 3), "S") == (2, 3)  # Bumps into wall (2, 2)
    assert grid.attempt_move((1, 2), "E") == (1, 2)  # Bumps into wall (2, 2)

    # Perpendicular 90-degree orientation mapping (left, right)
    assert grid.perpendicular_actions("N") == ("W", "E")
    assert grid.perpendicular_actions("S") == ("E", "W")
    assert grid.perpendicular_actions("E") == ("N", "S")
    assert grid.perpendicular_actions("W") == ("S", "N")

    # Plotting coordinate SSOT
    assert grid.coord_to_cell_origin((1, 1)) == (0.0, 0.0)
    assert grid.coord_to_plot_xy((1, 1)) == (0.5, 0.5)
    assert grid.coord_to_plot_xy((4, 3)) == (3.5, 2.5)


def test_exact_model_stochastic_invariants_and_tp_matrices() -> None:
    """Verify exact probability normalization, zero wall occupancy, and zero wall/terminal rows."""
    grid = GridSpec()
    model = ExactMDPModel(grid=grid, noise=0.2, living_reward=-0.03)
    assert isinstance(model, TransitionModel)

    tp_dict = model.tp_matrices()
    assert set(tp_dict.keys()) == set(ACTIONS)

    wall_idx = grid.coord_to_index((2, 2))
    zero_row_indices = {
        wall_idx,
        grid.coord_to_index((4, 2)),
        grid.coord_to_index((4, 3)),
    }

    for action in ACTIONS:
        tp = tp_dict[action]
        assert tp.shape == (12, 12)
        assert tp.dtype == np.float64

        # Zero probability of transitioning into wall (2, 2) from any state
        assert np.all(tp[:, wall_idx] == 0.0)

        for idx in range(grid.num_cells):
            if idx in zero_row_indices:
                assert np.all(tp[idx, :] == 0.0)
            else:
                assert abs(float(np.sum(tp[idx, :])) - 1.0) <= 1.0e-12

    for state in grid.non_terminal_coords():
        for action in ACTIONS:
            outcomes = model.transitions(state, action)
            prob_sum = sum(item.prob for item in outcomes)
            assert abs(prob_sum - 1.0) <= 1.0e-12
            for item in outcomes:
                assert item.next_state is not None
                assert not grid.is_wall(item.next_state)
                # Moving into any cell (even a terminal cell) awards living_reward
                assert item.reward == pytest.approx(-0.03)


def test_exact_model_corner_and_wall_bounce_cases() -> None:
    """Verify analytical probabilities for corner double-bounces and wall slip-bounces."""
    model = ExactMDPModel(GridSpec(), noise=0.2, living_reward=0.0)

    # (1, 1) with W: 0.8 intended W bumps boundary -> (1, 1);
    # 0.1 left-slip S bumps boundary -> (1, 1); 0.1 right-slip N -> (1, 2).
    outcomes_11_w = {item.next_state: item.prob for item in model.transitions((1, 1), "W")}
    assert set(outcomes_11_w.keys()) == {(1, 1), (1, 2)}
    assert outcomes_11_w[(1, 1)] == pytest.approx(0.9, abs=1.0e-12)
    assert outcomes_11_w[(1, 2)] == pytest.approx(0.1, abs=1.0e-12)

    # (3, 2) with N: 0.8 intended N -> (3, 3);
    # 0.1 left-slip W bumps wall (2, 2) -> (3, 2); 0.1 right-slip E -> (4, 2).
    outcomes_32_n = {item.next_state: item.prob for item in model.transitions((3, 2), "N")}
    assert set(outcomes_32_n.keys()) == {(3, 3), (3, 2), (4, 2)}
    assert outcomes_32_n[(3, 3)] == pytest.approx(0.8, abs=1.0e-12)
    assert outcomes_32_n[(3, 2)] == pytest.approx(0.1, abs=1.0e-12)
    assert outcomes_32_n[(4, 2)] == pytest.approx(0.1, abs=1.0e-12)


def test_terminal_exit_semantics_in_exact_model_and_simulator() -> None:
    """Verify CS188 two-step terminal semantics: entering gives living_reward, EXIT gives +-1.0."""
    model = ExactMDPModel(GridSpec(), noise=0.0, living_reward=-0.03)
    sim = GridWorldSimulator(model, seed=42)

    assert model.transitions((4, 3), "EXIT") == (
        TransitionOutcome(next_state=None, prob=1.0, reward=1.0),
    )
    assert model.transitions((4, 2), "EXIT") == (
        TransitionOutcome(next_state=None, prob=1.0, reward=-1.0),
    )

    with pytest.raises(ValueError, match="Illegal action"):
        model.transitions((4, 3), "N")
    with pytest.raises(ValueError, match="Illegal action"):
        model.transitions((1, 1), "EXIT")

    # Entering (4, 3) from (3, 3) yields living_reward and done=False
    next_state, reward, done = sim.step((3, 3), "E")
    assert next_state == (4, 3)
    assert reward == pytest.approx(-0.03)
    assert done is False

    # Taking EXIT from (4, 3) and (4, 2) yields terminal reward and done=True
    assert sim.step((4, 3), "EXIT") == (None, 1.0, True)
    assert sim.step((4, 2), "EXIT") == (None, -1.0, True)


def test_simulator_seed_reproducibility() -> None:
    """Verify identical seeds yield bit-identical multi-episode trajectories."""
    model = ExactMDPModel(GridSpec(), noise=0.2, living_reward=0.0)
    sim_a = GridWorldSimulator(model, seed=2026)
    sim_b = GridWorldSimulator(model, seed=2026)

    action_cycle: tuple[Action, ...] = ("N", "N", "E", "E", "E", "S", "W")

    def rollout(sim: GridWorldSimulator, steps: int) -> list[tuple[Coord | None, float, bool]]:
        trace: list[tuple[Coord | None, float, bool]] = []
        state: Coord = sim.reset()
        for t in range(steps):
            act: AnyAction = (
                EXIT_ACTION if sim.grid.is_terminal(state) else action_cycle[t % len(action_cycle)]
            )
            next_state, reward, done = sim.step(state, act)
            trace.append((next_state, reward, done))
            state = sim.reset() if (done or next_state is None) else next_state
        return trace

    trace_a = rollout(sim_a, steps=120)
    trace_b = rollout(sim_b, steps=120)
    assert trace_a == trace_b


def test_empirical_model_uniform_sampling_invariants_and_convergence() -> None:
    """Verify uniform Mode B TC row sums, TP normalization, and decreasing TP error vs N."""
    grid = GridSpec()
    exact_model = ExactMDPModel(grid=grid, noise=0.2, living_reward=0.0)

    sample_sizes = (100, 500, 1000, 5000, 10000)
    max_errors: list[float] = []
    mean_errors: list[float] = []

    non_term_indices = {grid.coord_to_index(c) for c in grid.non_terminal_coords()}

    for n_samples in sample_sizes:
        emp = EmpiricalMDPModel(
            exact_model,
            samples_per_sa=n_samples,
            sampling_mode="uniform",
            seed=42,
        )
        assert isinstance(emp, TransitionModel)
        assert emp.unvisited_pairs == ()
        assert emp.total_non_terminal_samples == 36 * n_samples
        assert emp.terminal_exit_counts == {(4, 2): 1, (4, 3): 1}

        # Terminal EXIT parity
        assert emp.transitions((4, 3), "EXIT") == (
            TransitionOutcome(next_state=None, prob=1.0, reward=1.0),
        )
        assert emp.transitions((4, 2), "EXIT") == (
            TransitionOutcome(next_state=None, prob=1.0, reward=-1.0),
        )

        tc_dict = emp.tc_matrices()
        tp_dict = emp.tp_matrices()

        for action in ACTIONS:
            tc = tc_dict[action]
            tp = tp_dict[action]
            assert tc.shape == (12, 12)
            assert tc.dtype == np.int64
            assert tp.shape == (12, 12)
            assert tp.dtype == np.float64

            for idx in range(grid.num_cells):
                if idx in non_term_indices:
                    assert int(np.sum(tc[idx, :])) == n_samples
                    assert abs(float(np.sum(tp[idx, :])) - 1.0) <= 1.0e-12
                else:
                    assert np.all(tc[idx, :] == 0)
                    assert np.all(tp[idx, :] == 0.0)

        max_errors.append(emp.max_tp_error(exact_model))
        mean_errors.append(emp.mean_abs_tp_error(exact_model))

    # Monotonic decrease (with small finite-sample statistical tolerance) from N=100 to N=10000
    for earlier, later in itertools.pairwise(max_errors):
        assert later <= earlier + 0.015
    assert max_errors[-1] < max_errors[0]
    assert max_errors[-1] < 0.03
    assert mean_errors[-1] < mean_errors[0]


def test_empirical_model_random_trajectory_and_zero_count_guard(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify random_trajectory mode handles unvisited (s, a) pairs without ZeroDivisionError."""
    grid = GridSpec()
    exact_model = ExactMDPModel(grid=grid, noise=0.2, living_reward=0.0)

    # Small budget: 36 * 1 = 36 total non-terminal steps guarantees unvisited (s, a) pairs
    with caplog.at_level(logging.WARNING):
        emp_small = EmpiricalMDPModel(
            exact_model,
            samples_per_sa=1,
            sampling_mode="random_trajectory",
            seed=7,
        )

    assert emp_small.total_non_terminal_samples == 36
    tp_dict = emp_small.tp_matrices()
    tc_dict = emp_small.tc_matrices()

    unvisited_set = set(emp_small.unvisited_pairs)
    assert len(unvisited_set) > 0
    assert any("unvisited non-terminal" in rec.message for rec in caplog.records)

    for action in ACTIONS:
        tp = tp_dict[action]
        tc = tc_dict[action]
        assert not np.isnan(tp).any()
        for state in grid.non_terminal_coords():
            s_idx = grid.coord_to_index(state)
            if (state, action) in unvisited_set:
                assert int(np.sum(tc[s_idx, :])) == 0
                assert np.all(tp[s_idx, :] == 0.0)
                assert emp_small.transitions(state, action) == ()
            else:
                assert int(np.sum(tc[s_idx, :])) > 0
                assert abs(float(np.sum(tp[s_idx, :])) - 1.0) <= 1.0e-12

    # Larger trajectory budget also executes cleanly and records terminal exits
    emp_medium = EmpiricalMDPModel(
        exact_model,
        samples_per_sa=200,
        sampling_mode="random_trajectory",
        seed=42,
    )
    assert emp_medium.total_non_terminal_samples == 36 * 200
    assert sum(emp_medium.terminal_exit_counts.values()) > 0
