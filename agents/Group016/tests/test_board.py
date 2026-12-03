"""Correctness tests for Group016's board (board.py).

Run from the repository root:
    python3 -m pytest agents/Group016/tests -q
or without pytest:
    python3 -m agents.Group016.tests.test_board

Each fast function is checked against a slow, obviously correct answer:
the engine's own win check, playing the move and checking, Qistina's original
find_bridge, or brute force.
"""

import random
from itertools import combinations

from agents.Group016.board import BLUE, EMPTY, RED, UNREACHABLE, HexBoard
from agents.Group016.playouts import find_bridge
from src.Board import Board
from src.Colour import Colour

SIZES = (1, 2, 3, 5, 11)


def _random_boards(n, seed=1, sizes=SIZES):
    """Random positions, as (engine Board, HexBoard) pairs. Stones alternate
    Red/Blue, so they look like real games, though some may already be won."""
    rng = random.Random(seed)
    for _ in range(n):
        size = rng.choice(sizes)
        stones = rng.sample(range(size * size), rng.randint(0, size * size))
        engine = Board(size)
        for i, c in enumerate(stones):
            engine.tiles[c // size][c % size].colour = Colour.RED if i % 2 == 0 else Colour.BLUE
        yield engine, HexBoard.from_engine(engine)


# ---- win detection ----------------------------------------------------------

def test_has_won_matches_engine():
    for engine, hb in _random_boards(2000):
        assert hb.has_won(RED) == engine.has_ended(Colour.RED)
        assert hb.has_won(BLUE) == engine.has_ended(Colour.BLUE)


def test_is_winning_move_matches_play_then_check():
    for _, hb in _random_boards(500):
        for cell in hb.legal_moves():
            for p in (RED, BLUE):
                if hb.has_won(p):
                    continue
                hb.play(cell, p)
                expected = hb.has_won(p)
                hb.undo(cell)
                assert hb.is_winning_move(cell, p) == expected


def test_play_undo_copy():
    hb = HexBoard(5)
    hb.play(7, RED)
    clone = hb.copy()
    hb.undo(7)
    assert hb.cells[7] == EMPTY and clone.cells[7] == RED
    assert hb.legal_moves() == list(range(25))
    clone.play(8, BLUE)
    assert clone.has_won(BLUE) is False and clone.bridge_response(0, RED) is None


# ---- bridges ----------------------------------------------------------------

def test_bridge_response_matches_find_bridge():
    for _, hb in _random_boards(1000, seed=2):
        for c in range(hb.size * hb.size):
            for owner in (RED, BLUE):
                assert hb.bridge_response(c, owner) == find_bridge(hb, c, owner)


def test_bridge_table_entries_are_real_bridges():
    for size in SIZES:
        hb = HexBoard(size)
        for c in range(size * size):
            for e, a, b in hb.bridge_gaps[c]:
                assert e in hb.neighbours[c]
                for x in (a, b):
                    assert x in hb.neighbours[c] and x in hb.neighbours[e]
                assert a not in hb.neighbours[b]  # a and b don't touch


def test_bridge_response_example():
    # take one bridge from the table around the centre cell, give its two
    # stones to Red, then check the response from either gap
    hb = HexBoard(5)
    c = hb.to_index(2, 2)
    e, a, b = hb.bridge_gaps[c][0]
    hb.play(a, RED)
    hb.play(b, RED)
    assert hb.bridge_response(c, RED) == e
    assert hb.bridge_response(e, RED) == c
    assert hb.bridge_response(c, BLUE) is None  # not Blue's bridge
    hb.play(e, BLUE)
    assert hb.bridge_response(c, RED) is None   # other gap already taken


# ---- stones_to_connect --------------------------------------------------------

def _brute_force_stones(hb, player):
    """Smallest number of empty cells that, filled by player, make them win."""
    empty = hb.legal_moves()
    for k in range(len(empty) + 1):
        for combo in combinations(empty, k):
            for c in combo:
                hb.play(c, player)
            won = hb.has_won(player)
            for c in combo:
                hb.undo(c)
            if won:
                return k
    return UNREACHABLE


def test_stones_to_connect_matches_brute_force():
    for _, hb in _random_boards(400, seed=5, sizes=(1, 2, 3, 4)):
        for player in (RED, BLUE):
            count, _ = hb.stones_to_connect(player)
            assert count == _brute_force_stones(hb, player)


def test_stones_to_connect_route_is_valid():
    for _, hb in _random_boards(1000, seed=6):
        for player in (RED, BLUE):
            count, route = hb.stones_to_connect(player)
            if count == UNREACHABLE:
                assert route == []
                continue
            assert len(route) == count
            assert all(hb.cells[c] == EMPTY for c in route)
            sim = hb.copy()
            for c in route:
                sim.play(c, player)
            assert sim.has_won(player)


def test_stones_to_connect_examples():
    hb = HexBoard(11)
    assert hb.stones_to_connect(RED)[0] == 11    # empty board: a full line
    assert hb.stones_to_connect(BLUE)[0] == 11
    for x in range(11):
        hb.play(hb.to_index(x, 5), RED)          # Red column down the middle
    assert hb.stones_to_connect(RED) == (0, [])  # already won
    assert hb.stones_to_connect(BLUE) == (UNREACHABLE, [])  # completely cut off


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
