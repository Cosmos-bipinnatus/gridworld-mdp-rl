"""Version 1 (V1): Independent synchronous State-Value Iteration solver on V_k(s)."""

from __future__ import annotations

import logging

from gridworld_mdp.algorithms.common import (
    TransitionModel,
    VIResult,
    VISnapshot,
    compute_convergence_metrics,
    select_best_action,
    validate_solver_args,
)
from gridworld_mdp.env.grid_spec import ACTIONS, EXIT_ACTION, Action, Coord

logger = logging.getLogger(__name__)


def run_value_iteration(
    model: TransitionModel,
    gamma: float,
    abs_tol: float = 1e-8,
    rel_tol_pct: float = 1e-6,
    max_iterations: int = 10000,
) -> VIResult:
    """Solve an MDP via synchronous Bellman optimality backups on state values V_k(s).

    Initializes V_0(s) = 0.0 across all reachable states (excluding walls) and records
    every iteration snapshot k = 0..K until both absolute and safe relative percentage
    tolerances are satisfied simultaneously, or until max_iterations is reached.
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

    v_curr: dict[Coord, float] = {state: 0.0 for state in reachable}
    zero_action_values: dict[Action, float] = {action: 0.0 for action in ACTIONS}
    policy_0: dict[Coord, Action | None] = {
        state: None if grid.is_terminal(state) else select_best_action(zero_action_values)
        for state in reachable
    }

    v0_seq = [v_curr[state] for state in reachable]
    metrics_0 = compute_convergence_metrics(
        prev_values=v0_seq,
        curr_values=v0_seq,
        iteration=0,
        abs_tol=abs_tol_val,
        rel_tol_pct=rel_tol_val,
    )
    snapshots: list[VISnapshot] = [
        VISnapshot(
            iteration=0,
            values=dict(v_curr),
            policy=dict(policy_0),
            metrics=metrics_0,
        )
    ]

    for iteration in range(1, max_iters + 1):
        v_prev = v_curr
        v_next: dict[Coord, float] = {}
        policy_next: dict[Coord, Action | None] = {}

        for state in reachable:
            if grid.is_terminal(state):
                exit_val = sum(
                    outcome.prob
                    * (
                        outcome.reward
                        + gamma_val
                        * (0.0 if outcome.next_state is None else v_prev[outcome.next_state])
                    )
                    for outcome in model.transitions(state, EXIT_ACTION)
                )
                v_next[state] = float(exit_val)
                policy_next[state] = None
            else:
                action_values: dict[Action, float] = {}
                for action in ACTIONS:
                    q_sa = sum(
                        outcome.prob
                        * (
                            outcome.reward
                            + gamma_val
                            * (0.0 if outcome.next_state is None else v_prev[outcome.next_state])
                        )
                        for outcome in model.transitions(state, action)
                    )
                    action_values[action] = float(q_sa)

                best_action = select_best_action(action_values)
                v_next[state] = action_values[best_action]
                policy_next[state] = best_action

        metrics = compute_convergence_metrics(
            prev_values=[v_prev[state] for state in reachable],
            curr_values=[v_next[state] for state in reachable],
            iteration=iteration,
            abs_tol=abs_tol_val,
            rel_tol_pct=rel_tol_val,
        )
        snapshots.append(
            VISnapshot(
                iteration=iteration,
                values=dict(v_next),
                policy=dict(policy_next),
                metrics=metrics,
            )
        )
        v_curr = v_next

        if metrics.converged:
            break

    last_snap = snapshots[-1]
    if not last_snap.metrics.converged:
        logger.warning(
            "Value Iteration (V1) reached max_iterations=%d without satisfying dual "
            "convergence tolerances (max_abs_diff=%.3e > %.3e or "
            "max_rel_diff_pct=%.3e%% > %.3e%%).",
            max_iters,
            last_snap.metrics.max_abs_diff,
            abs_tol_val,
            last_snap.metrics.max_rel_diff_pct,
            rel_tol_val,
        )

    return VIResult(
        snapshots=tuple(snapshots),
        final_values=dict(last_snap.values),
        final_policy=dict(last_snap.policy),
        iterations=last_snap.iteration,
        converged=last_snap.metrics.converged,
    )
