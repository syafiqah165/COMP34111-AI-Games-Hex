import random

from agents.Group016.board import HexBoard, RED, BLUE, opponent

def find_bridge(board: HexBoard, c: int, me: int) -> int | None:
    """If c is one gap of a bridge belonging to me and the other gap is
    empty, return the other gap; otherwise None.

    Uses the board's precomputed bridge table: same answers as the original
    set-based version (tested in tests/test_board.py), about 10x faster.
    """
    return board.bridge_response(c, me)

def bridge_playout(board: HexBoard, to_move: int) -> tuple[int, HexBoard]:
    sim = board.copy()
    empty = sim.legal_moves()
    random.shuffle(empty)
    player = to_move

    for cell in empty:
        if not sim.is_empty(cell):
            continue

        sim.play(cell, player)
        bridge = find_bridge(sim, cell, opponent(player))
        if bridge is not None:
            sim.play(bridge, opponent(player))
            continue

        player = opponent(player)

    winner = RED if sim.has_won(RED) else BLUE
    return winner, sim.cells