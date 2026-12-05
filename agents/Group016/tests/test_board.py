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
from agents.Group016.mcts import random_playout
from agents.Group016.playouts import bridge_playout, find_bridge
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
                want = _reference_find_bridge(hb, c, owner)
                assert hb.bridge_response(c, owner) == want
                assert find_bridge(hb, c, owner) == want


def test_bridge_playout_identical_to_original():
    # same random seed -> exactly the same game as Qistina's original code
    for _, hb in _random_boards(300, seed=10):
        if hb.winner() != EMPTY:
            continue
        for to_move in (RED, BLUE):
            before = hb.cells[:]
            random.seed(42)
            got = bridge_playout(hb, to_move)
            random.seed(42)
            want = _reference_bridge_playout(hb, to_move)
            assert got == want
            assert hb.cells == before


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


# ---- fast playout -------------------------------------------------------------

def test_random_fill_shape():
    for _, hb in _random_boards(1000, seed=7):
        before = hb.cells[:]
        empty = hb.legal_moves()
        for to_move in (RED, BLUE):
            filled = hb.random_fill(to_move)
            assert hb.cells == before                        # board unchanged
            assert EMPTY not in filled                       # every cell filled
            assert all(filled[c] == v for c, v in enumerate(before) if v != EMPTY)
            mine = sum(filled[c] == to_move for c in empty)
            assert mine == (len(empty) + 1) // 2             # to_move moved first


def test_random_playout_winner_matches_filled_board():
    random.seed(0)
    for _, hb in _random_boards(500, seed=8):
        for to_move in (RED, BLUE):
            state = random.getstate()
            filled = hb.random_fill(to_move)
            random.setstate(state)                           # same random choices
            winner = hb.random_playout_winner(to_move)
            check = HexBoard(hb.size)
            check.cells = filled
            assert winner == (RED if check.has_won(RED) else BLUE)
            assert not (check.has_won(RED) and check.has_won(BLUE))


def test_playouts_return_red_or_blue():
    """MCTS compares the winner with RED / BLUE. True/False would slip past a
    plain `in (RED, BLUE)` check (True == 1 == RED), so check the type too:
    a Blue win returned as False is never counted for Blue."""
    for _, hb in _random_boards(300, seed=11, sizes=(3, 5, 11)):
        if hb.winner() != EMPTY:
            continue
        for playout in (random_playout, bridge_playout):
            for to_move in (RED, BLUE):
                winner, cells = playout(hb, to_move)
                assert type(winner) is int and winner in (RED, BLUE), (playout, winner)
                check = HexBoard(hb.size)
                check.cells = list(cells)
                assert EMPTY not in check.cells
                assert winner == (RED if check.has_won(RED) else BLUE)


def test_random_playout_same_odds_as_original():
    """The new playout picks cells differently from the original, so the
    individual games differ, but every final board should be equally likely.
    Check that the win rates mcts.random_playout reports, for Red AND Blue,
    match the original's."""
    original_playout = _reference_random_playout
    rng = random.Random(9)
    for stones in (0, 6, 14):
        hb = HexBoard(5)
        for i, c in enumerate(rng.sample(range(25), stones)):
            hb.play(c, RED if i % 2 == 0 else BLUE)
        if hb.winner() != EMPTY:
            continue
        n = 20000
        for player in (RED, BLUE):
            random.seed(1)
            old = sum(original_playout(hb, RED)[0] == player for _ in range(n)) / n
            random.seed(2)
            new = sum(random_playout(hb, RED)[0] == player for _ in range(n)) / n
            assert abs(old - new) < 0.03, (stones, player, old, new)  # ~8 std errors


def test_random_fill_every_split_equally_likely():
    # 4 empty cells, Red first: Red gets 2 of them; all 6 choices should
    # turn up about equally often (as with shuffle-and-alternate)
    hb = HexBoard(2)
    random.seed(3)
    counts = {}
    for _ in range(12000):
        key = tuple(hb.random_fill(RED))
        counts[key] = counts.get(key, 0) + 1
    assert len(counts) == 6
    assert all(1700 < v < 2300 for v in counts.values()), counts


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


# ---- reference implementation (original code, kept for comparison) ---------

def _reference_random_playout(board, to_move):
    """mcts.random_playout as Adam first wrote it: shuffle the empty cells
    and fill them alternately. Returns (winner, final cells), the format
    playouts now use (RAVE needs the final board)."""
    sim = board.copy()
    empty = sim.legal_moves()
    random.shuffle(empty)
    player = to_move
    for cell in empty:
        sim.play(cell, player)
        player = 3 - player
    return (RED if sim.has_won(RED) else BLUE), sim.cells


def _reference_find_bridge(board, c, me):
    """playouts.find_bridge as Qistina first wrote it."""
    for e in board.neighbours[c]:
        if not board.is_empty(e):
            continue
        common = set(board.neighbours[c]) & set(board.neighbours[e])
        occupied = 0
        for cell in common:
            if board.cells[cell] == me:
                occupied += 1
        if occupied >= 2:
            return e
    return None


def _reference_bridge_playout(board, to_move):
    """playouts.bridge_playout using the original find_bridge.
    Returns (winner, final cells)."""
    sim = board.copy()
    empty = sim.legal_moves()
    random.shuffle(empty)
    player = to_move
    for cell in empty:
        if not sim.is_empty(cell):
            continue
        sim.play(cell, player)
        bridge = _reference_find_bridge(sim, cell, 3 - player)
        if bridge is not None:
            sim.play(bridge, 3 - player)
            continue
        player = 3 - player
    return (RED if sim.has_won(RED) else BLUE), sim.cells


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
