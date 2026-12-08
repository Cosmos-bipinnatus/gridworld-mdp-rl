"""Command-line interface entry point for gridworld-mdp-rl."""

from __future__ import annotations

import argparse
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    return argparse.ArgumentParser(
        prog="gridworld",
        description="Run GridWorld MDP and Model-Based RL experiments.",
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the GridWorld CLI entry point."""
    parser = build_parser()
    parser.parse_args(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
