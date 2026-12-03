import random
import time

from agents.Group016.board import HexBoard, RED, BLUE, opponent


def random_playout(board: HexBoard, to_move: int) -> int:
    """Fill the rest of the board randomly and return the winner (RED or BLUE).

    A full Hex board always has exactly one winner, so we fill every empty
    cell first and check for a winner once at the end.
    """
    sim = board.copy()
    empty = sim.legal_moves()
    random.shuffle(empty)
    player = to_move
    for cell in empty:
        sim.play(cell, player)
        player = opponent(player)
    return RED if sim.has_won(RED) else BLUE


def flat_monte_carlo(board: HexBoard, me: int, time_limit: float = 1.0, playout=random_playout) -> int:
    """Try every empty cell with random playouts and return the best one."""
    moves = board.legal_moves()
    wins = {m: 0 for m in moves}
    plays = {m: 0 for m in moves}
    deadline = time.time() + time_limit
    i = 0
    while time.time() < deadline:
        m = moves[i % len(moves)]
        board.play(m, me)
        if playout(board, opponent(me)) == me:
            wins[m] += 1
        board.undo(m)
        plays[m] += 1
        i += 1
    return max(moves, key=lambda m: wins[m] / plays[m] if plays[m] else 0)
