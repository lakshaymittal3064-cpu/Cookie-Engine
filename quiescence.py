
import chess
from search_evaluation import evaluate_position
from move_ordering import order_moves
from search_timer import check_time
from search_stats import record_node


def quiescence(board, alpha, beta, ply=0, deadline=None):

    check_time(deadline)
    record_node()

    if board.is_checkmate():
        return -100000 + ply

    if board.is_game_over():
        return 0

    in_check = board.is_check()

    if not in_check:
        stand_pat = evaluate_position(board)

        if stand_pat >= beta:
            return beta

        alpha = max(alpha, stand_pat)

    for move in order_moves(board):

        if not in_check:
            if not board.is_capture(move) and not move.promotion:
                continue

        board.push(move)

        try:
            score = -quiescence(
                board, -beta, -alpha, ply + 1, deadline
            )
        finally:
            board.pop()

        if score >= beta:
            return beta

        alpha = max(alpha, score)

    return alpha
