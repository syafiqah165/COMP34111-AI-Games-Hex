import math
import random
import time

from agents.Group016.board import HexBoard, RED, BLUE, opponent


def random_playout(board: HexBoard, to_move: int) -> tuple[int, list[int]]:
    """Fill the rest of the board randomly and return (winner, final cells).

    winner is RED or BLUE. A full Hex board always has exactly one winner,
    so we fill every empty cell first and check for a winner once at the end.
    The board method does this faster, with the same odds (see board.py).
    """
    cells = board.random_fill(to_move)
    # _has_won_cells returns True/False: turn it into RED/BLUE, otherwise
    # a Blue win (False == 0) never matches BLUE (2) and is never counted
    winner = RED if board._has_won_cells(cells, RED) else BLUE
    return winner, cells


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
        winner, _ = playout(board, opponent(me))
        if winner == me:
            wins[m] += 1
        board.undo(m)
        plays[m] += 1
        i += 1
    return max(moves, key=lambda m: wins[m] / plays[m] if plays[m] else 0)


class Node:
    """One position in the search tree.

    move:   the cell played to reach this position (None for the root)
    player: who played that move, so wins are counted from their point of view
    """

    __slots__ = ("move", "parent", "player", "children", "untried", "wins", "visits", "amaf_wins", "amaf_visits")

    def __init__(self, move, parent, player, untried):
        self.move = move
        self.parent = parent
        self.player = player
        self.children = []
        self.untried = untried
        self.wins = 0
        self.visits = 0
        self.amaf_wins = 0
        self.amaf_visits = 0

    def best_uct_child(self, c: float) -> "Node":
        """Pick the child with the highest UCT score.

        UCT = win rate + c * sqrt(ln(parent visits) / child visits)
        The first part favours moves that have done well (exploitation),
        the second favours moves we haven't tried much (exploration).
        """
        # A plain loop instead of max(key=lambda): same arithmetic, so the
        # same child is chosen (ties go to the first, as with max), but about
        # 1.5x faster. This runs at every level of every iteration.
        log_n = math.log(self.visits)
        sqrt = math.sqrt
        best = None
        best_score = -1.0  # every score is >= 0, so the first child replaces this
        for ch in self.children:
            v = ch.visits
            score = ch.wins / v + c * sqrt(log_n / v)
            if score > best_score:
                best, best_score = ch, score
        return best

    def best_rave_child(self, c: float, k: float = 1000.0) -> "Node":
        """Pick the child with the highest UCT score.

        UCT = win rate + c * sqrt(ln(parent visits) / child visits)
        The first part favours moves that have done well (exploitation),
        the second favours moves we haven't tried much (exploration).
        """
        log_n = math.log(self.visits)

        def score(ch):
            # Normal win rate
            normal_rate = ch.wins / ch.visits if ch.visits else 0.5

            # AMAF win rate
            amaf_rate = (
                ch.amaf_wins / ch.amaf_visits
                if ch.amaf_visits
                else 0.5
            )

            # RAVE blending factor
            beta = (
                ch.amaf_visits
                / (
                    ch.visits
                    + ch.amaf_visits
                    + ch.visits * ch.amaf_visits / k
                )
                if ch.visits and ch.amaf_visits
                else 0.0
            )

            blended_rate = (
                (1.0 - beta) * normal_rate
                + beta * amaf_rate
            )

            # Keep the UCT exploration term
            exploration = (
                c * math.sqrt(log_n / ch.visits)
                if ch.visits
                else float("inf")
            )

            return blended_rate + exploration

        return max(self.children, key=score)


def mcts_search(board: HexBoard, me: int, time_limit: float = 1.0, c: float = 0.7,
                playout=random_playout, stats: dict | None = None, 
                use_rave: bool = False, k: float = 1000.0,) -> int:
    """Monte Carlo Tree Search with UCT (and optional RAVE). Returns the cell to play.

    Each iteration does the four phases from the lectures:
    selection, expansion, simulation and backpropagation.
    """
    # The root's "player" is whoever moved last (the opponent), so its
    # children are our moves.
    root = Node(None, None, opponent(me), board.legal_moves())
    deadline = time.time() + time_limit
    iterations = 0

    # Always run at least one iteration so root has a child to return
    while iterations == 0 or time.time() < deadline:
        node = root
        sim = board.copy()

        # 1. Selection: walk down fully expanded nodes using UCT
        while not node.untried and node.children:
            if use_rave:
                node = node.best_rave_child(c, k)
            else:
                node = node.best_uct_child(c)
            sim.play(node.move, node.player)

        # 2. Expansion: add one child for a move not tried yet
        if node.untried:
            move = node.untried.pop(random.randrange(len(node.untried)))
            player = opponent(node.player)
            sim.play(move, player)
            child = Node(move, node, player, sim.legal_moves())
            node.children.append(child)
            node = child

        # 3. Simulation: play the rest of the game randomly
        winner, final_board = playout(sim, opponent(node.player))

        # 4. Backpropagation: each node counts wins for the player who moved into it
        while node is not None:

            # Normal MCTS statistics
            node.visits += 1

            if winner == node.player:
                node.wins += 1

            # RAVE / AMAF statistics
            if use_rave:
                for child in node.children:
                    cell = child.move
                    player = child.player

                    if final_board[cell] == player:
                        child.amaf_visits += 1

                        if winner == player:
                            child.amaf_wins += 1

            node = node.parent

        iterations += 1

    if stats is not None:
        stats["iterations"] = iterations

    # The most visited move is the most reliable choice
    return max(root.children, key=lambda ch: ch.visits).move
