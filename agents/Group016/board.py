"""Fast board representation for Group016's Hex agent.

The engine's Board stores Tile objects and has no undo, which is too slow for
an agent that tries many moves. HexBoard keeps its own copy of the position:

- cells: a flat list, one entry per cell, EMPTY (0), RED (1) or BLUE (2).
- A cell (x, y) is stored at index x * size + y, the same (x, y) as the
  engine's board.tiles[x][y] and Move(x, y).
- Red connects the top row (x == 0) to the bottom row (x == size - 1).
  Blue connects the left column (y == 0) to the right column (y == size - 1).

Everything that depends only on the board size (neighbours, edges, bridge
shapes) is worked out once per size and shared by every HexBoard, so the
methods used inside playouts do plain list lookups.

This module only answers questions about a position. It does not decide which
move to play; that belongs to the agent.
"""

import random
from collections import deque

from src.Board import Board
from src.Colour import Colour
from src.Tile import Tile

EMPTY, RED, BLUE = 0, 1, 2

# returned by stones_to_connect when the opponent has cut every route
UNREACHABLE = float("inf")


def colour_to_player(colour: Colour) -> int:
    """Engine Colour -> RED or BLUE."""
    return RED if colour == Colour.RED else BLUE


def opponent(player: int) -> int:
    """RED <-> BLUE."""
    return 3 - player


# ---- tables built once per board size ------------------------------------

class _Tables:
    """Precomputed facts about an empty board of one size.

    neighbours[c]   cells next to c (up to 6)
    start_cells[p]  cells on player p's first edge (Red: top row, Blue: left column)
    is_end[p][c]    True if c is on player p's second edge
    is_start[p][c]  True if c is on player p's first edge
    bridge_gaps[c]  (e, a, b) for each bridge between a and b whose two gap
                    cells are c and e (see HexBoard.bridge_response)
    """

    __slots__ = ("neighbours", "start_cells", "is_start", "is_end", "bridge_gaps")

    def __init__(self, size: int):
        n = size * size

        self.neighbours = []
        for x in range(size):
            for y in range(size):
                nb = []
                for k in range(Tile.NEIGHBOUR_COUNT):
                    nx = x + Tile.I_DISPLACEMENTS[k]
                    ny = y + Tile.J_DISPLACEMENTS[k]
                    if 0 <= nx < size and 0 <= ny < size:
                        nb.append(nx * size + ny)
                self.neighbours.append(tuple(nb))

        # index 0 unused so tables can be indexed by RED (1) / BLUE (2)
        self.start_cells = [
            (),
            tuple(range(size)),                       # Red: x == 0
            tuple(x * size for x in range(size)),     # Blue: y == 0
        ]
        self.is_start = [
            [],
            [c < size for c in range(n)],
            [c % size == 0 for c in range(n)],
        ]
        self.is_end = [
            [],
            [c >= size * (size - 1) for c in range(n)],      # Red: x == size - 1
            [c % size == size - 1 for c in range(n)],        # Blue: y == size - 1
        ]

        # Two adjacent cells c and e share two neighbours a and b, except at
        # an edge where they share one. When they share two, a and b form a
        # bridge with c and e as its gaps.
        self.bridge_gaps = []
        for c in range(n):
            entries = []
            for e in self.neighbours[c]:
                common = [m for m in self.neighbours[c] if m in self.neighbours[e]]
                if len(common) == 2:
                    entries.append((e, common[0], common[1]))
            self.bridge_gaps.append(tuple(entries))


_TABLES: dict[int, _Tables] = {}


def _tables(size: int) -> _Tables:
    if size not in _TABLES:
        _TABLES[size] = _Tables(size)
    return _TABLES[size]


# ---- the board -------------------------------------------------------------

class HexBoard:
    __slots__ = ("size", "cells", "neighbours", "bridge_gaps", "_t")

    def __init__(self, size: int = 11):
        self.size = size
        self.cells = [EMPTY] * (size * size)
        self._t = _tables(size)
        self.neighbours = self._t.neighbours
        self.bridge_gaps = self._t.bridge_gaps

    # ---- conversion ----------------------------------------------------

    @classmethod
    def from_engine(cls, board: Board) -> "HexBoard":
        """Build a HexBoard from the engine's Board."""
        hb = cls(board.size)
        size = board.size
        for x, row in enumerate(board.tiles):
            for y, tile in enumerate(row):
                if tile.colour == Colour.RED:
                    hb.cells[x * size + y] = RED
                elif tile.colour == Colour.BLUE:
                    hb.cells[x * size + y] = BLUE
        return hb

    def to_index(self, x: int, y: int) -> int:
        return x * self.size + y

    def to_xy(self, cell: int) -> tuple[int, int]:
        return divmod(cell, self.size)

    def copy(self) -> "HexBoard":
        hb = HexBoard.__new__(HexBoard)
        hb.size = self.size
        hb.cells = self.cells[:]
        hb._t = self._t
        hb.neighbours = self.neighbours
        hb.bridge_gaps = self.bridge_gaps
        return hb

    # ---- moves ---------------------------------------------------------

    def legal_moves(self) -> list[int]:
        """Indices of all empty cells (swap is not included)."""
        return [i for i, v in enumerate(self.cells) if v == EMPTY]

    def is_empty(self, cell: int) -> bool:
        return self.cells[cell] == EMPTY

    def play(self, cell: int, player: int) -> None:
        """Place a stone. The caller must make sure the cell is empty."""
        self.cells[cell] = player

    def undo(self, cell: int) -> None:
        """Remove the stone at cell."""
        self.cells[cell] = EMPTY

    # ---- win detection -------------------------------------------------

    def is_winning_move(self, cell: int, player: int) -> bool:
        """True if placing player's stone on the empty cell wins the game.

        Only searches the group the new stone would join, so it is much
        cheaper than a full-board winner() check.
        """
        cells = self.cells
        nbs = self.neighbours
        is_start = self._t.is_start[player]
        is_end = self._t.is_end[player]
        start = is_start[cell]
        end = is_end[cell]
        if start and end:  # only possible on a 1x1 board
            return True
        seen = {cell}
        stack = [cell]
        while stack:
            c = stack.pop()
            for n in nbs[c]:
                if cells[n] == player and n not in seen:
                    seen.add(n)
                    stack.append(n)
                    start = start or is_start[n]
                    end = end or is_end[n]
                    if start and end:
                        return True
        return False

    def has_won(self, player: int) -> bool:
        """True if player connects their two edges on the current board.

        Called once at the end of every playout, so it is kept lean: edge
        tests are list lookups.
        """
        return self._has_won_cells(self.cells, player)

    def _has_won_cells(self, cells: list[int], player: int) -> bool:
        """has_won for any cell list of this board's size (used by playouts,
        which work on a filled-in copy of the cells)."""
        nbs = self.neighbours
        is_end = self._t.is_end[player]
        stack = [c for c in self._t.start_cells[player] if cells[c] == player]
        seen = set(stack)
        while stack:
            c = stack.pop()
            if is_end[c]:
                return True
            for n in nbs[c]:
                if cells[n] == player and n not in seen:
                    seen.add(n)
                    stack.append(n)
        return False

    def winner(self) -> int:
        """RED, BLUE, or EMPTY if nobody has won yet."""
        if self.has_won(RED):
            return RED
        if self.has_won(BLUE):
            return BLUE
        return EMPTY

    # ---- playouts ------------------------------------------------------

    def random_fill(self, to_move: int) -> list[int]:
        """A copy of the cells with every empty cell filled, as if both
        players kept playing random moves, to_move first. The board itself
        is not changed.

        In a random game the players alternate, so to_move ends up with a
        random half of the empty cells (the extra one if the count is odd)
        and the opponent gets the rest. Choosing that half directly with
        random.sample gives every final board the same chance as shuffling
        and alternating, with about half the random numbers.
        """
        cells = self.cells
        other = 3 - to_move
        empty = [i for i, v in enumerate(cells) if v == EMPTY]
        filled = [other if v == EMPTY else v for v in cells]
        for c in random.sample(empty, (len(empty) + 1) // 2):
            filled[c] = to_move
        return filled

    def random_playout_winner(self, to_move: int) -> int:
        """Play the rest of the game randomly (to_move first) and return the
        winner, RED or BLUE. The board itself is not changed.

        A full Hex board always has exactly one winner, so only Red needs
        checking. Same results on average as filling cells one by one in a
        shuffled order, but faster.
        """
        return RED if self._has_won_cells(self.random_fill(to_move), RED) else BLUE

    # ---- patterns and evaluation ---------------------------------------

    def bridge_response(self, cell: int, owner: int) -> int | None:
        """If cell is one gap of a bridge belonging to owner, and the other
        gap is empty, return the other gap: the move that keeps the bridge
        connected. Otherwise None.

        A bridge is two stones of the same colour that are not adjacent but
        share two empty neighbours (its gaps). Gives the same answers as
        playouts.find_bridge, without building sets.
        """
        cells = self.cells
        for e, a, b in self.bridge_gaps[cell]:
            if cells[e] == EMPTY and cells[a] == owner and cells[b] == owner:
                return e
        return None

    def stones_to_connect(self, player: int) -> tuple[float, list[int]]:
        """Fewest extra stones player needs to connect their edges, and one
        route that achieves it.

        Returns (count, route):
        - count: number of empty cells player must still fill. 0 means player
          has already won; UNREACHABLE means the opponent has blocked every
          route.
        - route: the empty cells to fill, in order from player's first edge
          to their second. Their own stones on the route cost nothing and are
          not listed. If several routes are equally short, one is returned.

        This assumes the opponent does not respond, so it is an optimistic
        estimate ("shortest path" distance), not a guarantee.
        Runs a 0-1 breadth-first search: own stone = 0, empty = 1,
        opponent stone = wall.
        """
        cells = self.cells
        nbs = self.neighbours
        is_end = self._t.is_end[player]
        opp = 3 - player
        n = len(cells)
        dist = [n + 1] * n   # n + 1 is more than any real distance
        prev = [-1] * n
        queue = deque()

        for c in self._t.start_cells[player]:
            v = cells[c]
            if v == opp:
                continue
            if v == player:
                dist[c] = 0
                queue.appendleft(c)
            else:
                dist[c] = 1
                queue.append(c)

        while queue:
            c = queue.popleft()
            dc = dist[c]
            for m in nbs[c]:
                v = cells[m]
                if v == opp:
                    continue
                if v == player:
                    if dc < dist[m]:
                        dist[m] = dc
                        prev[m] = c
                        queue.appendleft(m)
                elif dc + 1 < dist[m]:
                    dist[m] = dc + 1
                    prev[m] = c
                    queue.append(m)

        best, best_d = -1, n + 1
        for c in range(n):
            if is_end[c] and dist[c] < best_d:
                best, best_d = c, dist[c]
        if best == -1:
            return UNREACHABLE, []

        route = []
        c = best
        while c != -1:
            if cells[c] == EMPTY:
                route.append(c)
            c = prev[c]
        route.reverse()
        return best_d, route

    # ---- debugging -----------------------------------------------------

    def __str__(self) -> str:
        chars = {EMPTY: ".", RED: "R", BLUE: "B"}
        lines = []
        for x in range(self.size):
            row = " ".join(chars[self.cells[x * self.size + y]] for y in range(self.size))
            lines.append(" " * x + row)
        return "\n".join(lines)
