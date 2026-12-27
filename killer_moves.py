from history_moves import order_by_history
from move_ordering import order_moves


killer_moves = {}


def clear_killers():
    killer_moves.clear()


def record_killer(ply, move):

    killers = killer_moves.setdefault(ply, [])

    if move in killers:
        killers.remove(move)

    killers.insert(0, move)

    if len(killers) > 2:
        killers.pop()


def order_with_killers(board, ply):
    moves = order_moves(board)
    moves = order_by_history(board, moves)

    killers = killer_moves.get(ply, [])

    if not killers:
        return moves

    priority = [
        move for move in killers
        if move in moves
        and not board.is_capture(move)
        and move.promotion is None
    ]

    if not priority:
        return moves

    for move in priority:
        moves.remove(move)

    insert_at = 0

    for move in moves:

        if board.is_capture(move) or move.promotion:
            insert_at += 1
        else:
            break

    moves[insert_at:insert_at] = priority

    return moves
