"""Benchmark board.py: original code vs current, on the same positions.

Run from the repository root:
    python3 -m agents.Group016.tests.bench_board

Laptop CPU speed varies from second to second, so each function is timed
several times in the same run and the best time is kept.
"""

import random
import time

from agents.Group016.board import BLUE, RED, HexBoard
from agents.Group016.mcts import random_playout
from agents.Group016.playouts import bridge_playout, find_bridge

REPEATS = 5


def _position(seed: int, stones: int) -> HexBoard:
    rng = random.Random(seed)
    hb = HexBoard(11)
    for i, c in enumerate(rng.sample(range(121), stones)):
        hb.play(c, RED if i % 2 == 0 else BLUE)
    return hb


def _full_boards(count: int) -> list[HexBoard]:
    """Full boards, as at the end of a playout, where has_won is called."""
    rng = random.Random(1)
    boards = []
    for _ in range(count):
        hb = HexBoard(11)
        order = list(range(121))
        rng.shuffle(order)
        for i, c in enumerate(order):
            hb.cells[c] = RED if i % 2 == 0 else BLUE
        boards.append(hb)
    return boards


def _best(fn, reps: int) -> float:
    """Best time for one call, in microseconds."""
    best = float("inf")
    for _ in range(REPEATS):
        start = time.perf_counter()
        for _ in range(reps):
            fn()
        best = min(best, time.perf_counter() - start)
    return best / reps * 1e6


def _original_has_won(board: HexBoard, player: int) -> bool:
    """has_won as first written (edge test as a method call per stone)."""
    size, cells, nbs = board.size, board.cells, board.neighbours
    if player == RED:
        stack = [y for y in range(size) if cells[y] == RED]
    else:
        stack = [x * size for x in range(size) if cells[x * size] == BLUE]
    seen = set(stack)

    def on_end(c):
        return c >= size * (size - 1) if player == RED else c % size == size - 1

    while stack:
        c = stack.pop()
        if on_end(c):
            return True
        for n in nbs[c]:
            if n not in seen and cells[n] == player:
                seen.add(n)
                stack.append(n)
    return False


def main():
    random.seed(0)
    _best(lambda: random_playout(_position(0, 10), RED), 300)  # warm up the CPU

    rows = []

    full = _full_boards(200)

    def all_has_won(f):
        return lambda: [f(b) for b in full]

    old = _best(all_has_won(lambda b: _original_has_won(b, RED)), 5) / len(full)
    new = _best(all_has_won(lambda b: b.has_won(RED)), 5) / len(full)
    rows.append(("has_won (full board)", old, new))

    mid = _position(0, 40)
    cells = range(121)
    old = _best(lambda: [find_bridge(mid, c, RED) for c in cells], 50) / 121
    new = _best(lambda: [mid.bridge_response(c, RED) for c in cells], 50) / 121
    rows.append(("find_bridge -> bridge_response", old, new))

    print(f"{'microseconds per call':34s}{'original':>10s}{'current':>10s}{'speed-up':>10s}")
    for name, a, b in rows:
        print(f"{name:34s}{a:10.2f}{b:10.2f}{a / b:9.1f}x")

    print()
    for stones in (0, 20, 60):
        hb = _position(0, stones)
        t = _best(lambda: hb.stones_to_connect(RED), 200)
        print(f"stones_to_connect, {stones:2d} stones on board: {t:7.1f} us per call")

    print()
    hb = _position(0, 10)
    for name, fn in (("random_playout", random_playout), ("bridge_playout", bridge_playout)):
        t = _best(lambda: fn(hb, RED), 1000)
        print(f"{name} (unchanged code, current board): {1e6 / t:8.0f} playouts/s")


if __name__ == "__main__":
    main()
