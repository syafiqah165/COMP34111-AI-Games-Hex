"""Benchmark mcts_search: iterations per second, original vs current code.

Run from the repository root:
    python3 -m agents.Group016.tests.bench_mcts

"Original" swaps the reference copy of best_uct_child (from test_mcts.py)
back in, so both versions run in the same process on the same positions.
Each is run several times and the best is kept, as laptop CPU speed varies.
"""

import random

from agents.Group016.board import BLUE, RED, HexBoard
from agents.Group016.mcts import Node, mcts_search, random_playout
from agents.Group016.tests.test_board import _reference_random_playout
from agents.Group016.tests.test_mcts import _original_best_uct_child

SECONDS = 2.0
REPEATS = 3


def _position(stones: int) -> HexBoard:
    rng = random.Random(0)
    hb = HexBoard(11)
    for i, c in enumerate(rng.sample(range(121), stones)):
        hb.play(c, RED if i % 2 == 0 else BLUE)
    return hb


def _best_iterations(hb: HexBoard, playout=random_playout) -> float:
    best = 0
    for _ in range(REPEATS):
        stats = {}
        mcts_search(hb, RED, time_limit=SECONDS, playout=playout, stats=stats)
        best = max(best, stats["iterations"])
    return best / SECONDS




def main():
    current = Node.best_uct_child
    _best_iterations(_position(1))  # warm up the CPU
    print(f"{'iterations per second':30s}{'original':>10s}{'current':>10s}{'speed-up':>10s}")
    for stones in (1, 30):
        hb = _position(stones)
        Node.best_uct_child = _original_best_uct_child
        old = _best_iterations(hb)
        Node.best_uct_child = current
        new = _best_iterations(hb)
        print(f"mcts_search, {stones:2d} stones on board  {old:10.0f}{new:10.0f}{new / old:9.2f}x")

    print()
    print(f"{'iterations per second':30s}{'original':>10s}{'current':>10s}{'speed-up':>10s}")
    print("(original UCT selection and playout vs current; all optimisations)")
    for stones in (1, 30):
        hb = _position(stones)
        Node.best_uct_child = _original_best_uct_child
        old = _best_iterations(hb, _reference_random_playout)
        Node.best_uct_child = current
        new = _best_iterations(hb, random_playout)
        print(f"mcts_search, {stones:2d} stones on board  {old:10.0f}{new:10.0f}{new / old:9.2f}x")


if __name__ == "__main__":
    main()
