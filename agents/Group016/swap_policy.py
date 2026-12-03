from src.Move import Move

def should_swap(opp_move, size, threshold=2):
    if opp_move is None:
        return False

    row = opp_move.x
    col = opp_move.y

    d = min(row, col, size-1-row, size-1-col)
    if d >= threshold:
        return True

    return False

def opening_move():
    return Move(1, 5)