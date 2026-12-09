"""Unit, CS188 golden trace, convergence, and isolation tests for V1 and V2 solvers."""

from __future__ import annotations

import ast
import logging
import math
from pathlib import Path

import pytest

from gridworld_mdp.algorithms import (
    compute_convergence_metrics,
    run_q_value_iteration,
    run_value_iteration,
    select_best_action,
)
from gridworld_mdp.env import (
    ACTIONS,
    EXIT_ACTION,
    TIE_BREAK_ACTIONS,
    Action,
    Coord,
    EmpiricalMDPModel,
    ExactMDPModel,
    GridSpec,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ALGORITHMS_DIR = REPO_ROOT / "src" / "gridworld_mdp" / "algorithms"


def _follow_greedy_path(
    grid: GridSpec,
    policy: dict[Coord, Action | None],
    start: Coord = (1, 1),
    noise: float = 0.0,
) -> tuple[Coord, ...]:
    """Trace deterministic intended transitions under policy until terminal or loop."""
    del noise
    visited: list[Coord] = [start]
    curr = start
    while not grid.is_terminal(curr):
        action = policy[curr]
        assert action is not None
        nxt = grid.attempt_move(curr, action)
        visited.append(nxt)
        if nxt == curr or len(visited) > 25:
            break
        curr = nxt
    return tuple(visited)


def test_cs188_golden_reference_trace_v1_and_v2() -> None:
    """Verify exact CS188 k=0..3 trace values on both V1 and V2 (derived from Q_k)."""
    model = ExactMDPModel(GridSpec(), noise=0.2, living_reward=0.0)
    grid = model.grid
    gamma = 0.9

    vi = run_value_iteration(model, gamma=gamma, abs_tol=1e-8, rel_tol_pct=1e-6)
    qvi = run_q_value_iteration(model, gamma=gamma, abs_tol=1e-8, rel_tol_pct=1e-6)

    for solver_name, get_values in (
        ("V1", lambda k: vi.snapshots[k].values),
        ("V2_derived", lambda k: qvi.snapshots[k].derived_values),
        (
            "V2_max_q",
            lambda k: {
                state: max(qvi.snapshots[k].q_values[state].values())
                for state in grid.reachable_coords()
            },
        ),
    ):
        # k = 0: all 11 reachable states initialized to 0.0
        v0 = get_values(0)
        assert set(v0.keys()) == set(grid.reachable_coords()), solver_name
        assert (2, 2) not in v0
        for state in grid.reachable_coords():
            assert v0[state] == 0.0, f"{solver_name} k=0 state={state}"

        # k = 1: terminals take +/-1.0, all 9 non-terminals remain 0.0
        v1 = get_values(1)
        assert v1[(4, 3)] == pytest.approx(1.0, abs=1e-12), solver_name
        assert v1[(4, 2)] == pytest.approx(-1.0, abs=1e-12), solver_name
        for state in grid.non_terminal_coords():
            assert v1[state] == 0.0, f"{solver_name} k=1 state={state}"

        # k = 2: V_2(3,3) = 0.8 * 0.9 * 1.0 = 0.72, all other 8 non-terminals remain 0.0
        v2 = get_values(2)
        assert v2[(3, 3)] == pytest.approx(0.72, abs=1e-12), solver_name
        assert v2[(4, 3)] == pytest.approx(1.0, abs=1e-12), solver_name
        assert v2[(4, 2)] == pytest.approx(-1.0, abs=1e-12), solver_name
        for state in grid.non_terminal_coords():
            if state != (3, 3):
                assert v2[state] == 0.0, f"{solver_name} k=2 state={state}"

        # k = 3: V_3(3,3)=0.7848, V_3(2,3)=0.5184, V_3(3,2)=0.4284, rest 0.0
        v3 = get_values(3)
        assert v3[(3, 3)] == pytest.approx(0.7848, abs=1e-12), solver_name
        assert v3[(2, 3)] == pytest.approx(0.5184, abs=1e-12), solver_name
        assert v3[(3, 2)] == pytest.approx(0.4284, abs=1e-12), solver_name
        assert v3[(4, 3)] == pytest.approx(1.0, abs=1e-12), solver_name
        assert v3[(4, 2)] == pytest.approx(-1.0, abs=1e-12), solver_name
        for state in grid.non_terminal_coords():
            if state not in {(3, 3), (2, 3), (3, 2)}:
                assert v3[state] == 0.0, f"{solver_name} k=3 state={state}"

    # Verify Q_0(s, a) = 0.0 across all 38 legal (s, a) entries including terminal EXIT
    q0 = qvi.snapshots[0].q_values
    total_q_entries = sum(len(action_map) for action_map in q0.values())
    assert total_q_entries == 38
    assert q0[(4, 3)][EXIT_ACTION] == 0.0
    assert q0[(4, 2)][EXIT_ACTION] == 0.0
    for action_map in q0.values():
        for q_val in action_map.values():
            assert q_val == 0.0


def test_per_iteration_v1_v2_identity() -> None:
    """Assert max_a Q_k(s, a) == V_k(s) for k in {0, 1, 2, 3, 4, 5} at every reachable state."""
    model = ExactMDPModel(GridSpec(), noise=0.2, living_reward=0.0)
    vi = run_value_iteration(model, gamma=0.9, abs_tol=1e-8, rel_tol_pct=1e-6)
    qvi = run_q_value_iteration(model, gamma=0.9, abs_tol=1e-8, rel_tol_pct=1e-6)

    for k in range(6):
        v_k = vi.snapshots[k].values
        q_k = qvi.snapshots[k].q_values
        d_k = qvi.snapshots[k].derived_values
        for state in model.grid.reachable_coords():
            max_q = max(q_k[state].values())
            assert max_q == pytest.approx(v_k[state], abs=1e-12)
            assert d_k[state] == pytest.approx(v_k[state], abs=1e-12)


def test_converged_equivalence_policy_and_bellman_residual() -> None:
    """Verify V1/V2 convergence, value equivalence, identical policies, and Bellman residuals."""
    model = ExactMDPModel(GridSpec(), noise=0.2, living_reward=0.0)
    grid = model.grid
    gamma = 0.9

    vi = run_value_iteration(
        model, gamma=gamma, abs_tol=1e-8, rel_tol_pct=1e-6, max_iterations=10000
    )
    qvi = run_q_value_iteration(
        model, gamma=gamma, abs_tol=1e-8, rel_tol_pct=1e-6, max_iterations=10000
    )

    assert vi.converged is True
    assert qvi.converged is True
    assert 5 <= vi.iterations < 200
    assert 5 <= qvi.iterations < 200
    assert len(vi.snapshots) == vi.iterations + 1
    assert len(qvi.snapshots) == qvi.iterations + 1

    # Last 5 iterations before convergence are consecutively indexed ending at K
    assert [snap.iteration for snap in vi.snapshots[-5:]] == list(
        range(vi.iterations - 4, vi.iterations + 1)
    )
    assert [snap.iteration for snap in qvi.snapshots[-5:]] == list(
        range(qvi.iterations - 4, qvi.iterations + 1)
    )

    # Non-terminal value equivalence and start state MCR equivalence
    max_non_term_diff = max(
        abs(vi.final_values[s] - max(qvi.final_q_values[s].values()))
        for s in grid.non_terminal_coords()
    )
    assert max_non_term_diff <= 1e-8
    assert abs(vi.final_values[(1, 1)] - max(qvi.final_q_values[(1, 1)].values())) <= 1e-8

    # 100% identical optimal policies across all 9 non-terminal states (and None at terminals)
    for state in grid.non_terminal_coords():
        assert vi.final_policy[state] is not None
        assert vi.final_policy[state] == qvi.final_policy[state]
    for term_state in grid.terminal_coords():
        assert vi.final_policy[term_state] is None
        assert qvi.final_policy[term_state] is None

    # Independent 1-step Bellman optimality residual check for V1 and V2
    v_star = vi.final_values
    v_residual = 0.0
    for state in grid.reachable_coords():
        if grid.is_terminal(state):
            target = sum(
                o.prob
                * (o.reward + gamma * (0.0 if o.next_state is None else v_star[o.next_state]))
                for o in model.transitions(state, EXIT_ACTION)
            )
        else:
            target = max(
                sum(
                    o.prob
                    * (o.reward + gamma * (0.0 if o.next_state is None else v_star[o.next_state]))
                    for o in model.transitions(state, action)
                )
                for action in ACTIONS
            )
        v_residual = max(v_residual, abs(target - v_star[state]))
    assert v_residual <= 1e-8

    q_star = qvi.final_q_values
    q_residual = 0.0
    for state in grid.reachable_coords():
        for action in grid.legal_actions(state):
            target_q = sum(
                o.prob
                * (
                    o.reward
                    + gamma * (0.0 if o.next_state is None else max(q_star[o.next_state].values()))
                )
                for o in model.transitions(state, action)
            )
            q_residual = max(q_residual, abs(target_q - q_star[state][action]))
    assert q_residual <= 1e-8


def test_safe_relative_error_and_dual_and_convergence_criterion() -> None:
    """Verify safe relative percentage calculation (no NaN/Inf/ZeroDivision) and strict AND."""
    model = ExactMDPModel(GridSpec(), noise=0.2, living_reward=0.0)
    vi = run_value_iteration(model, gamma=0.9, abs_tol=1e-8, rel_tol_pct=1e-6)
    qvi = run_q_value_iteration(model, gamma=0.9, abs_tol=1e-8, rel_tol_pct=1e-6)

    for snapshots in (vi.snapshots, qvi.snapshots):
        assert snapshots[0].metrics.converged is False
        for snap in snapshots:
            assert math.isfinite(snap.metrics.max_abs_diff)
            assert math.isfinite(snap.metrics.max_rel_diff_pct)
            assert snap.metrics.max_abs_diff >= 0.0
            assert snap.metrics.max_rel_diff_pct >= 0.0

        # Early iterations k=1..5 must have finite metrics despite zero entries
        for k in range(1, 6):
            assert math.isfinite(snapshots[k].metrics.max_rel_diff_pct)
            assert snapshots[k].metrics.converged is False

        final_metrics = snapshots[-1].metrics
        assert final_metrics.converged is True
        assert final_metrics.max_abs_diff <= 1e-8
        assert final_metrics.max_rel_diff_pct <= 1e-6

    # Direct unit test of strict AND criterion in compute_convergence_metrics
    # Case 1: abs_diff = 1e-9 <= 1e-8, but rel_diff_pct = 0.001% > 1e-6% -> NOT converged
    m_abs_only = compute_convergence_metrics(
        prev_values=[0.0],
        curr_values=[1e-9],
        iteration=5,
        abs_tol=1e-8,
        rel_tol_pct=1e-6,
    )
    assert m_abs_only.max_abs_diff <= 1e-8
    assert m_abs_only.max_rel_diff_pct > 1e-6
    assert m_abs_only.converged is False

    # Case 2: rel_diff_pct <= 1e-6%, but abs_diff = 1e-5 > 1e-8 -> NOT converged
    m_rel_only = compute_convergence_metrics(
        prev_values=[10000.0],
        curr_values=[10000.0 + 1e-5],
        iteration=5,
        abs_tol=1e-8,
        rel_tol_pct=1e-6,
    )
    assert m_rel_only.max_abs_diff > 1e-8
    assert m_rel_only.max_rel_diff_pct <= 1e-6
    assert m_rel_only.converged is False

    # Case 3: iteration=0 never converges even with zero diff
    m_iter_zero = compute_convergence_metrics(
        prev_values=[0.0, 0.0],
        curr_values=[0.0, 0.0],
        iteration=0,
        abs_tol=1e-8,
        rel_tol_pct=1e-6,
    )
    assert m_iter_zero.max_abs_diff == 0.0
    assert m_iter_zero.max_rel_diff_pct == 0.0
    assert m_iter_zero.converged is False

    # Case 4: iteration >= 1 and both conditions satisfied -> converged
    m_both = compute_convergence_metrics(
        prev_values=[1.0, 0.5],
        curr_values=[1.0 + 5e-10, 0.5],
        iteration=1,
        abs_tol=1e-8,
        rel_tol_pct=1e-6,
    )
    assert m_both.converged is True


def test_select_best_action_deterministic_tie_breaking() -> None:
    """Verify canonical tie-breaking priority ('N','E','S','W') regardless of dict order."""
    assert TIE_BREAK_ACTIONS == ("N", "E", "S", "W")

    # Four-way tie inserted in reverse order must still pick 'N'
    reversed_four_way: dict[Action, float] = {"W": 0.5, "S": 0.5, "E": 0.5, "N": 0.5}
    assert select_best_action(reversed_four_way) == "N"

    # Pairwise ties follow N -> E -> S -> W
    assert select_best_action({"W": 1.0, "S": 1.0, "E": 1.0, "N": 0.9}) == "E"
    assert select_best_action({"W": 1.0, "S": 1.0, "E": 0.9, "N": 0.9}) == "S"
    assert select_best_action({"W": 1.0, "S": 0.9, "E": 0.9, "N": 0.9}) == "W"

    # Tiny genuine gain (1e-15) is preserved over tie-break priority
    assert select_best_action({"N": 0.5, "W": 0.5 + 1e-15}) == "W"


def test_living_penalty_qualitative_behavior() -> None:
    """With living_reward=-0.03, V*(1,1) is strictly lower than 0.0 case yet still reaches +1.0."""
    model_zero = ExactMDPModel(GridSpec(), noise=0.2, living_reward=0.0)
    model_penalty = ExactMDPModel(GridSpec(), noise=0.2, living_reward=-0.03)

    vi_zero = run_value_iteration(model_zero, gamma=0.9)
    vi_penalty = run_value_iteration(model_penalty, gamma=0.9)
    qvi_penalty = run_q_value_iteration(model_penalty, gamma=0.9)

    assert vi_penalty.converged is True
    assert qvi_penalty.converged is True
    assert vi_penalty.final_values[(1, 1)] < vi_zero.final_values[(1, 1)]
    assert vi_penalty.final_values[(1, 1)] > 0.0
    assert vi_penalty.final_policy == qvi_penalty.final_policy

    for state in model_penalty.grid.reachable_coords():
        assert vi_penalty.final_values[state] == pytest.approx(
            qvi_penalty.final_values[state], abs=1e-8
        )

    path = _follow_greedy_path(model_penalty.grid, vi_penalty.final_policy, start=(1, 1))
    assert path[-1] == (4, 3)


def test_max_iterations_cap_and_warning_log(caplog: pytest.LogCaptureFixture) -> None:
    """Verify hitting max_iterations returns converged=False and logs an explicit warning."""
    model = ExactMDPModel(GridSpec(), noise=0.2, living_reward=0.0)

    with caplog.at_level(logging.WARNING):
        vi = run_value_iteration(model, gamma=0.9, max_iterations=3)
        qvi = run_q_value_iteration(model, gamma=0.9, max_iterations=3)

    assert vi.converged is False
    assert vi.iterations == 3
    assert len(vi.snapshots) == 4
    assert qvi.converged is False
    assert qvi.iterations == 3
    assert len(qvi.snapshots) == 4

    messages = [rec.message for rec in caplog.records if rec.levelno == logging.WARNING]
    assert any("Value Iteration (V1)" in msg and "max_iterations=3" in msg for msg in messages)
    assert any("Q-Value Iteration (V2)" in msg and "max_iterations=3" in msg for msg in messages)


def test_empirical_model_protocol_parity_with_v1_and_v2() -> None:
    """Verify V1 and V2 operate identically on Mode B EmpiricalMDPModel (uniform & trajectory)."""
    exact = ExactMDPModel(GridSpec(), noise=0.2, living_reward=0.0)

    emp_uniform = EmpiricalMDPModel(exact, samples_per_sa=500, sampling_mode="uniform", seed=42)
    vi_u = run_value_iteration(emp_uniform, gamma=0.9)
    qvi_u = run_q_value_iteration(emp_uniform, gamma=0.9)
    assert vi_u.converged is True
    assert qvi_u.converged is True
    assert vi_u.final_policy == qvi_u.final_policy
    for state in exact.grid.reachable_coords():
        assert vi_u.final_values[state] == pytest.approx(qvi_u.final_values[state], abs=1e-8)

    # Small random_trajectory produces unvisited (s, a) pairs; solvers must not crash
    emp_traj = EmpiricalMDPModel(exact, samples_per_sa=1, sampling_mode="random_trajectory", seed=7)
    vi_t = run_value_iteration(emp_traj, gamma=0.9)
    qvi_t = run_q_value_iteration(emp_traj, gamma=0.9)
    assert vi_t.converged is True
    assert qvi_t.converged is True
    assert vi_t.final_policy == qvi_t.final_policy


def test_solver_isolation_and_dependency_boundaries() -> None:
    """Verify via AST that V1 and V2 never import each other and obey DAG layer boundaries."""
    forbidden_upward = {
        "gridworld_mdp.experiments",
        "gridworld_mdp.visualization",
        "gridworld_mdp.reporting",
        "gridworld_mdp.cli",
    }

    for py_file in sorted(ALGORITHMS_DIR.glob("*.py")):
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))

        imported_modules: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_modules.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported_modules.add(node.module)

        for mod in imported_modules:
            assert not any(mod == bad or mod.startswith(f"{bad}.") for bad in forbidden_upward), (
                f"{py_file.name} violates DAG dependency boundary by importing {mod!r}"
            )

        if py_file.name == "value_iteration.py":
            assert not any("q_value_iteration" in mod for mod in imported_modules)
        elif py_file.name == "q_value_iteration.py":
            assert not any("value_iteration" in mod for mod in imported_modules)
