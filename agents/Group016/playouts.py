import random

from agents.Group016.board import HexBoard, RED, BLUE, opponent

def find_bridge(board: HexBoard, c: int, me: int) -> int | None:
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

def bridge_playout(board: HexBoard, to_move:  int) -> int:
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

    return RED if sim.has_won(RED) else BLUE