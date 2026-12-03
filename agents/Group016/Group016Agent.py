from random import choice

from agents.Group016.board import HexBoard, colour_to_player, opponent
from agents.Group016.mcts import flat_monte_carlo
from agents.Group016.swap_policy import should_swap, opening_move
from agents.Group016.playouts import bridge_playout
from src.AgentBase import AgentBase
from src.Board import Board
from src.Colour import Colour
from src.Move import Move

USE_SWAP_POLICY = True
USE_BRIDGE_PLAYOUT = True
class Group016Agent(AgentBase):
    """Week 1 baseline for Group016.

    Each turn:
    1. On turn 2 (only possible as player 2), decide whether to swap or not
    2. If a move wins immediately, play it.
    3. If the opponent could win with their next move, block that cell.
    4. Otherwise, uses Monte Carlo with an optional bridge playout

    The board logic (legal moves, win detection) lives in board.py so that the
    decision step can be replaced by the team's chosen algorithm later.
    """

    def __init__(self, colour: Colour):
        super().__init__(colour)

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        if USE_SWAP_POLICY:
            if turn == 1:
                return opening_move()

            if turn == 2 and should_swap(opp_move, board.size):
                return Move(-1, -1)

        else:
            if turn == 2 and choice([0, 1]) == 1:
                return Move(-1, -1)

        hb = HexBoard.from_engine(board)
        # read the colour every turn: a swap changes it
        me = colour_to_player(self.colour)
        opp = opponent(me)
        moves = hb.legal_moves()

        for player in (me, opp):
            for cell in moves:
                if hb.is_winning_move(cell, player):
                    return Move(*hb.to_xy(cell))

        if USE_BRIDGE_PLAYOUT:
            move = flat_monte_carlo(hb, me, playout=bridge_playout)
        else:
            move = flat_monte_carlo(hb, me)

        return Move(*hb.to_xy(move))
