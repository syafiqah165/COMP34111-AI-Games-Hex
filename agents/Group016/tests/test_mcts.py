"""Correctness tests for speed changes in mcts.py.

Run from the repository root:
    python3 -m agents.Group016.tests.test_mcts

Speed changes must not change which move MCTS picks. Each test compares the
current code with a copy of the original version kept at the bottom.
"""

import math
import random

from agents.Group016.board import BLUE, RED, HexBoard
from agents.Group016.mcts import Node, mcts_search


def _random_parents(n, seed=0):
    """Parent nodes whose children have random win/visit counts. Some have
    every child identical, to check that ties are broken the same way."""
    rng = random.Random(seed)
    parents = []
    for i in range(n):
        p = Node(None, None, RED, [])
        for k in range(rng.choice([1, 2, 5, 30, 120])):
            ch = Node(k, p, BLUE, [])
            if i % 7 == 0:
                ch.visits, ch.wins = 10, 5          # exact ties
            else:
                ch.visits = rng.randint(1, 500)
                ch.wins = rng.randint(0, ch.visits)
            p.children.append(ch)
        p.visits = sum(ch.visits for ch in p.children) + rng.randint(0, 3)
        parents.append(p)
    return parents


def test_best_uct_child_matches_original():
    for p in _random_parents(5000):
        for c in (0.0, 0.7, 1.4):
            assert p.best_uct_child(c) is _original_best_uct_child(p, c)


def test_mcts_search_returns_legal_move():
    rng = random.Random(1)
    for _ in range(20):
        hb = HexBoard(11)
        for i, cell in enumerate(rng.sample(range(121), rng.randint(0, 30))):
            hb.play(cell, RED if i % 2 == 0 else BLUE)
        before = hb.cells[:]
        move = mcts_search(hb, RED, time_limit=0.02)
        assert hb.cells[move] == 0
        assert hb.cells == before  # search must not change the board


# ---- reference implementation (original code, kept for comparison) --------

def _original_best_uct_child(self, c):
    log_n = math.log(self.visits)
    return max(
        self.children,
        key=lambda ch: ch.wins / ch.visits + c * math.sqrt(log_n / ch.visits),
    )


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
