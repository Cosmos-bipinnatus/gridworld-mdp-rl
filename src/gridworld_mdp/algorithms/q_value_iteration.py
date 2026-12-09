"""Version 2 (V2): Independent synchronous Q-Value Iteration solver on Q_k(s, a)."""

from __future__ import annotations

import logging

from gridworld_mdp.algorithms.common import (
    QVIResult,
    QVISnapshot,
    TransitionModel,
    compute_convergence_metrics,
    select_best_action,
    validate_solver_args,
)
from gridworld_mdp.env.grid_spec import ACTIONS, EXIT_ACTION, Action, AnyAction, Coord

logger = logging.getLogger(__name__)


def _derive_values_and_policy(
    q_table: dict[Coord, dict[AnyAction, float]],
    reachable: tuple[Coord, ...],
    is_terminal_fn: object,
) -> tuple[dict[Coord, float], dict[Coord, Action | None]]:
    """Derive V_k(s) = max_a Q_k(s, a) and greedy policy directly from Q_k."""
    derived_values: dict[Coord, float] = {}
    policy: dict[Coord, Action | None] = {}

    for state in reachable:
        if is_terminal_fn(state):  # type: ignore[operator]
            derived_values[state] = q_table[state][EXIT_ACTION]
            policy[state] = None
        else:
            action_q: dict[Action, float] = {action: q_table[state][action] for action in ACTIONS}
            best_action = select_best_action(action_q)
            derived_values[state] = action_q[best_action]
            policy[state] = best_action

    return derived_values, policy


def run_q_value_iteration(
    model: TransitionModel,
    gamma: float,
    abs_tol: float = 1e-8,
    rel_tol_pct: float = 1e-6,
    max_iterations: int = 10000,
) -> QVIResult:
    """Solve an MDP via synchronous Q-Bellman optimality backups on Q_k(s, a).

    Initializes Q_0(s, a) = 0.0 across all legal (state, action) pairs (including
    terminal EXIT actions) and iterates directly on Q_k(s, a) without invoking
    state-value iteration. Derives V_k(s) and greedy policy pi_k(s) directly from Q_k.
    """
    gamma_val, abs_tol_val, rel_tol_val, max_iters = validate_solver_args(
        model=model,
        gamma=gamma,
        abs_tol=abs_tol,
        rel_tol_pct=rel_tol_pct,
        max_iterations=max_iterations,
    )

    grid = model.grid
    reachable: tuple[Coord, ...] = grid.reachable_coords()
    sa_pairs: tuple[tuple[Coord, AnyAction], ...] = tuple(
        (state, action) for state in reachable for action in grid.legal_actions(state)
    )

    q_curr: dict[Coord, dict[AnyAction, float]] = {
        state: {action: 0.0 for action in grid.legal_actions(state)} for state in reachable
    }
    derived_0, policy_0 = _derive_values_and_policy(
        q_table=q_curr,
        reachable=reachable,
        is_terminal_fn=grid.is_terminal,
    )

    q0_seq = [q_curr[state][action] for state, action in sa_pairs]
    metrics_0 = compute_convergence_metrics(
        prev_values=q0_seq,
        curr_values=q0_seq,
        iteration=0,
        abs_tol=abs_tol_val,
        rel_tol_pct=rel_tol_val,
    )
    snapshots: list[QVISnapshot] = [
        QVISnapshot(
            iteration=0,
            q_values={state: dict(action_map) for state, action_map in q_curr.items()},
            derived_values=dict(derived_0),
            policy=dict(policy_0),
            metrics=metrics_0,
        )
    ]

    for iteration in range(1, max_iters + 1):
        q_prev = q_curr
        q_next: dict[Coord, dict[AnyAction, float]] = {}
        derived_next: dict[Coord, float] = {}
        policy_next: dict[Coord, Action | None] = {}

        for state in reachable:
            q_next[state] = {}
            if grid.is_terminal(state):
                q_exit = sum(
                    outcome.prob
                    * (
                        outcome.reward
                        + gamma_val
                        * (
                            0.0
                            if outcome.next_state is None
                            else max(q_prev[outcome.next_state].values())
                        )
                    )
                    for outcome in model.transitions(state, EXIT_ACTION)
                )
                q_exit_val = float(q_exit)
                q_next[state][EXIT_ACTION] = q_exit_val
                derived_next[state] = q_exit_val
                policy_next[state] = None
            else:
                action_q: dict[Action, float] = {}
                for action in ACTIONS:
                    q_val = sum(
                        outcome.prob
                        * (
                            outcome.reward
                            + gamma_val
                            * (
                                0.0
                                if outcome.next_state is None
                                else max(q_prev[outcome.next_state].values())
                            )
                        )
                        for outcome in model.transitions(state, action)
                    )
                    q_val_f = float(q_val)
                    q_next[state][action] = q_val_f
                    action_q[action] = q_val_f

                best_action = select_best_action(action_q)
                derived_next[state] = action_q[best_action]
                policy_next[state] = best_action

        metrics = compute_convergence_metrics(
            prev_values=[q_prev[state][action] for state, action in sa_pairs],
            curr_values=[q_next[state][action] for state, action in sa_pairs],
            iteration=iteration,
            abs_tol=abs_tol_val,
            rel_tol_pct=rel_tol_val,
        )
        snapshots.append(
            QVISnapshot(
                iteration=iteration,
                q_values={state: dict(action_map) for state, action_map in q_next.items()},
                derived_values=dict(derived_next),
                policy=dict(policy_next),
                metrics=metrics,
            )
        )
        q_curr = q_next

        if metrics.converged:
            break

    last_snap = snapshots[-1]
    if not last_snap.metrics.converged:
        logger.warning(
            "Q-Value Iteration (V2) reached max_iterations=%d without satisfying dual "
            "convergence tolerances (max_abs_diff=%.3e > %.3e or "
            "max_rel_diff_pct=%.3e%% > %.3e%%).",
            max_iters,
            last_snap.metrics.max_abs_diff,
            abs_tol_val,
            last_snap.metrics.max_rel_diff_pct,
            rel_tol_val,
        )

    return QVIResult(
        snapshots=tuple(snapshots),
        final_q_values={
            state: dict(action_map) for state, action_map in last_snap.q_values.items()
        },
        final_values=dict(last_snap.derived_values),
        final_policy=dict(last_snap.policy),
        iterations=last_snap.iteration,
        converged=last_snap.metrics.converged,
    )
