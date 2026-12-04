import time
from random import choice

from agents.Group016.board import HexBoard, colour_to_player, opponent
from agents.Group016.mcts import flat_monte_carlo, mcts_search, random_playout
from agents.Group016.swap_policy import should_swap, opening_move
from agents.Group016.playouts import bridge_playout
from src.AgentBase import AgentBase
from src.Board import Board
from src.Colour import Colour
from src.Move import Move

USE_SWAP_POLICY = True
USE_BRIDGE_PLAYOUT = True
USE_MCTS = True  # False = fall back to flat Monte Carlo
USE_RAVE = True

# Time management: the whole game gets 5 minutes of our thinking time
TOTAL_TIME = 300.0
SAFETY_MARGIN = 20.0   # never plan to use the last 20s
MIN_MOVE_TIME = 0.05
MAX_MOVE_TIME = 8.0

class Group016Agent(AgentBase):
    """Week 1 baseline for Group016.

    Each turn:
    1. On turn 2 (only possible as player 2), decide whether to swap or not
    2. If a move wins immediately, play it.
    3. If the opponent could win with their next move, block that cell.
    4. Otherwise, run MCTS (UCT) with a per-move time budget, using
       bridge-saving playouts if USE_BRIDGE_PLAYOUT is on.

    The board logic (legal moves, win detection) lives in board.py so that the
    decision step can be replaced by the team's chosen algorithm later.
    """

    def __init__(self, colour: Colour):
        super().__init__(colour)
        self.time_used = 0.0

    def move_budget(self, empty_cells: int) -> float:
        """How long to think this move.

        Split the time we have left evenly over the moves we still expect to
        make (about half the empty cells, since we alternate with the opponent).
        """
        remaining = TOTAL_TIME - SAFETY_MARGIN - self.time_used
        moves_left = max(empty_cells / 2, 1)
        return max(MIN_MOVE_TIME, min(MAX_MOVE_TIME, remaining / moves_left))

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        start = time.time()
        try:
            return self._choose_move(turn, board, opp_move)
        finally:
            self.time_used += time.time() - start

    def _choose_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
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

        budget = self.move_budget(len(moves))
        playout = bridge_playout if USE_BRIDGE_PLAYOUT else random_playout
        if USE_MCTS:
            move = mcts_search(hb, me, time_limit=budget, playout=playout, use_rave=USE_RAVE, k=1000)
        else:
            move = flat_monte_carlo(hb, me, time_limit=budget, playout=playout)
        return Move(*hb.to_xy(move))
