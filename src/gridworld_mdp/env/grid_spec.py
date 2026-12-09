"""Single Source of Truth (SSOT) for GridWorld coordinates, indexing, and geometry."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

Coord = tuple[int, int]
Action = Literal["N", "S", "W", "E"]
TerminalAction = Literal["EXIT"]
AnyAction = Literal["N", "S", "W", "E", "EXIT"]

ACTIONS: tuple[Action, ...] = ("N", "S", "W", "E")
TIE_BREAK_ACTIONS: tuple[Action, ...] = ("N", "E", "S", "W")
EXIT_ACTION: TerminalAction = "EXIT"
ABSORBING_STATE: None = None

_ACTION_DELTAS: dict[Action, tuple[int, int]] = {
    "N": (0, 1),
    "S": (0, -1),
    "W": (-1, 0),
    "E": (1, 0),
}

_PERPENDICULAR_MAP: dict[Action, tuple[Action, Action]] = {
    "N": ("W", "E"),
    "S": ("E", "W"),
    "E": ("N", "S"),
    "W": ("S", "N"),
}


def _default_terminals() -> Mapping[Coord, float]:
    """Return canonical CS188 terminal states and exit rewards."""
    return {(4, 3): 1.0, (4, 2): -1.0}


def _is_valid_coord_tuple(coord: object) -> bool:
    """Return True if coord is a 2-tuple of plain integers (excluding booleans)."""
    if not isinstance(coord, tuple) or len(coord) != 2:
        return False
    col, row = coord
    return (
        isinstance(col, int)
        and not isinstance(col, bool)
        and isinstance(row, int)
        and not isinstance(row, bool)
    )


@dataclass(frozen=True)
class GridSpec:
    """Immutable 1-based (col, row) GridWorld topology and coordinate converter.

    Domain coordinates use 1-based ``(col, row)`` tuples where ``col`` runs
    West-to-East (``1..cols``) and ``row`` runs South-to-North (``1..rows``).
    Flat matrix indices ``0..(cols * rows - 1)`` follow row-major order over
    ``(row, col)`` from ``(1, 1)`` to ``(cols, rows)``.
    """

    cols: int = 4
    rows: int = 3
    start: Coord = (1, 1)
    walls: tuple[Coord, ...] = ((2, 2),)
    terminals: Mapping[Coord, float] = field(default_factory=_default_terminals)

    def __post_init__(self) -> None:
        if isinstance(self.cols, bool) or not isinstance(self.cols, int) or self.cols < 1:
            raise ValueError(f"cols must be an integer >= 1, got {self.cols!r}.")
        if isinstance(self.rows, bool) or not isinstance(self.rows, int) or self.rows < 1:
            raise ValueError(f"rows must be an integer >= 1, got {self.rows!r}.")

        walls_tuple = tuple(self.walls)
        for wall in walls_tuple:
            if not self.is_in_bounds(wall):
                raise ValueError(f"Wall coordinate {wall!r} is out of grid bounds.")

        terminals_dict: dict[Coord, float] = {}
        for coord, reward in dict(self.terminals).items():
            if not self.is_in_bounds(coord):
                raise ValueError(f"Terminal coordinate {coord!r} is out of grid bounds.")
            if coord in walls_tuple:
                raise ValueError(f"Coordinate {coord!r} cannot be both a wall and a terminal.")
            if isinstance(reward, bool) or not isinstance(reward, (int, float)):
                raise TypeError(f"Terminal reward for {coord!r} must be numeric, got {reward!r}.")
            terminals_dict[coord] = float(reward)

        if not self.is_in_bounds(self.start):
            raise ValueError(f"Start coordinate {self.start!r} is out of grid bounds.")
        if self.start in walls_tuple:
            raise ValueError(f"Start coordinate {self.start!r} cannot be a wall.")

        object.__setattr__(self, "walls", walls_tuple)
        object.__setattr__(self, "terminals", MappingProxyType(terminals_dict))

    @property
    def num_cells(self) -> int:
        """Total number of cells in the bounding grid (including walls)."""
        return self.cols * self.rows

    def all_coords(self) -> tuple[Coord, ...]:
        """Return all grid coordinates ordered row-by-row from (1, 1) to (cols, rows)."""
        return tuple(
            (col, row) for row in range(1, self.rows + 1) for col in range(1, self.cols + 1)
        )

    def reachable_coords(self) -> tuple[Coord, ...]:
        """Return all non-wall coordinates in canonical row-major order."""
        return tuple(coord for coord in self.all_coords() if not self.is_wall(coord))

    def non_terminal_coords(self) -> tuple[Coord, ...]:
        """Return all reachable non-terminal coordinates in canonical row-major order."""
        return tuple(
            coord
            for coord in self.all_coords()
            if not self.is_wall(coord) and not self.is_terminal(coord)
        )

    def terminal_coords(self) -> tuple[Coord, ...]:
        """Return all terminal coordinates in canonical row-major order."""
        return tuple(coord for coord in self.all_coords() if self.is_terminal(coord))

    def is_in_bounds(self, coord: Coord) -> bool:
        """Return True if coord is a valid 1-based integer coordinate inside the grid."""
        if not _is_valid_coord_tuple(coord):
            return False
        col, row = coord
        return 1 <= col <= self.cols and 1 <= row <= self.rows

    def is_wall(self, coord: Coord) -> bool:
        """Return True if coord is an impassable wall cell."""
        return self.is_in_bounds(coord) and coord in self.walls

    def is_terminal(self, coord: Coord) -> bool:
        """Return True if coord is a terminal state requiring the EXIT action."""
        return self.is_in_bounds(coord) and coord in self.terminals

    def is_reachable(self, coord: Coord) -> bool:
        """Return True if coord is within bounds and not a wall."""
        return self.is_in_bounds(coord) and not self.is_wall(coord)

    def coord_to_index(self, coord: Coord) -> int:
        """Map a 1-based (col, row) coordinate to its flat row-major index 0..num_cells-1."""
        if not self.is_in_bounds(coord):
            raise ValueError(f"Coordinate {coord!r} is out of bounds for {self.cols}x{self.rows}.")
        col, row = coord
        return (row - 1) * self.cols + (col - 1)

    def index_to_coord(self, idx: int) -> Coord:
        """Map a flat row-major index 0..num_cells-1 back to its 1-based (col, row) coordinate."""
        if isinstance(idx, bool) or not isinstance(idx, int) or not (0 <= idx < self.num_cells):
            raise ValueError(f"Index {idx!r} is out of range [0, {self.num_cells - 1}].")
        col = (idx % self.cols) + 1
        row = (idx // self.cols) + 1
        return (col, row)

    def coord_label(self, coord: Coord) -> str:
        """Format a grid coordinate as a compact matrix header label such as '(1,1)'."""
        if not self.is_in_bounds(coord):
            raise ValueError(f"Coordinate {coord!r} is out of bounds for {self.cols}x{self.rows}.")
        return f"({coord[0]},{coord[1]})"

    def coord_to_cell_origin(self, coord: Coord) -> tuple[float, float]:
        """Return the bottom-left Matplotlib (x, y) origin for a 1x1 cell patch."""
        if not self.is_in_bounds(coord):
            raise ValueError(f"Coordinate {coord!r} is out of bounds for {self.cols}x{self.rows}.")
        col, row = coord
        return (float(col - 1), float(row - 1))

    def coord_to_plot_xy(self, coord: Coord) -> tuple[float, float]:
        """Return the Matplotlib (x, y) center point for rendering text or policy arrows."""
        origin_x, origin_y = self.coord_to_cell_origin(coord)
        return (origin_x + 0.5, origin_y + 0.5)

    def legal_actions(self, coord: Coord) -> tuple[AnyAction, ...]:
        """Return legal actions at coord: ('EXIT',) at terminals, ACTIONS at non-terminals, () at walls."""
        if not self.is_in_bounds(coord):
            raise ValueError(f"Coordinate {coord!r} is out of bounds for {self.cols}x{self.rows}.")
        if self.is_wall(coord):
            return ()
        if self.is_terminal(coord):
            return (EXIT_ACTION,)
        return ACTIONS

    def attempt_move(self, coord: Coord, action: Action) -> Coord:
        """Execute a deterministic directional displacement, bouncing in place on walls or boundaries."""
        if not self.is_reachable(coord):
            raise ValueError(f"Cannot move from unreachable or out-of-bounds coordinate {coord!r}.")
        if action not in _ACTION_DELTAS:
            raise ValueError(
                f"Unsupported directional action {action!r}; expected one of {ACTIONS}."
            )
        d_col, d_row = _ACTION_DELTAS[action]
        candidate: Coord = (coord[0] + d_col, coord[1] + d_row)
        if not self.is_in_bounds(candidate) or self.is_wall(candidate):
            return coord
        return candidate

    @staticmethod
    def perpendicular_actions(action: Action) -> tuple[Action, Action]:
        """Return (left_90_deg, right_90_deg) slip actions relative to the intended direction."""
        if action not in _PERPENDICULAR_MAP:
            raise ValueError(
                f"Unsupported directional action {action!r}; expected one of {ACTIONS}."
            )
        return _PERPENDICULAR_MAP[action]


DEFAULT_GRID: GridSpec = GridSpec()
