from search_stats import record_node, record_tt_hit
from quiescence import quiescence
from move_ordering import order_moves
import chess
from search_evaluation import evaluate_position
from search_timer import check_time
from killer_moves import killer_moves
from killer_moves import (
    clear_killers,
    record_killer,
    order_with_killers
)

from transposition import (
    position_key,
    probe,
    store,
    clear_table,
    EXACT,
    LOWER_BOUND,
    UPPER_BOUND
)
from history_moves import clear_history, record_history
NULL_MOVE_ENABLED = True

LMR_ENABLED = True

lmr_stats = {
    "reductions": 0,
    "researches": 0
}


null_move_stats = {
    "attempts": 0,
    "cutoffs": 0
}





def negamax(board, depth, alpha, beta, deadline=None,
            ply=0, allow_null=True):

    
    check_time(deadline)

    if depth == 0:
        return quiescence(
            board, alpha, beta,
            ply=ply, deadline=deadline
        )

    record_node()

    if board.is_checkmate():
        return -100000 + ply

    if board.is_game_over():
        return 0 
    
    original_alpha = alpha
    key = position_key(board)

    
    entry = probe(key) if allow_null else None

    if entry is not None and entry.depth == depth:

        if entry.flag == EXACT:
            record_tt_hit()
            return entry.score

        if entry.flag == LOWER_BOUND and entry.score >= beta:
            record_tt_hit()
            return entry.score

        if entry.flag == UPPER_BOUND and entry.score <= alpha:
            record_tt_hit()
            return entry.score


    
    # Null Move Pruning
    if (
        NULL_MOVE_ENABLED
        and allow_null
        and depth >= 3
        and beta - alpha == 1
        and -90000 < beta < 90000
        and not board.is_check()
        and board.halfmove_clock < 80
    ):

        non_pawns = (
            board.knights
            | board.bishops
            | board.rooks
            | board.queens
        )

        white_material = (
            board.occupied_co[chess.WHITE] & non_pawns
        ).bit_count()

        black_material = (
            board.occupied_co[chess.BLACK] & non_pawns
        ).bit_count()

        if (
            white_material >= 2
            and black_material >= 2
            and evaluate_position(board) >= beta
        ):

            null_move_stats["attempts"] += 1

            null_board = board.copy(stack=False)
            null_board.push(chess.Move.null())

            null_score = -negamax(
                null_board,
                depth - 3,
                -beta,
                -beta + 1,
                deadline,
                ply=ply + 1,
                allow_null=False
            )

            if null_score >= beta and abs(null_score) < 90000:

                null_move_stats["cutoffs"] += 1
                return beta


    best_score = float("-inf")
    best_move = None

    
    moves = order_with_killers(board, ply)

    if entry is not None:
        tt_move = entry.best_move

        if tt_move in moves:
            moves.remove(tt_move)
            moves.insert(0, tt_move)

    
    can_reduce = (
        LMR_ENABLED
        and allow_null
        and depth >= 3
        and beta - alpha == 1
        and -90000 < alpha < 90000
        and -90000 < beta < 90000
        and not board.is_check()
        and bool(
            board.knights
            | board.bishops
            | board.rooks
            | board.queens
        )
    )

    for move_index, move in enumerate(moves):

        reduce_move = (
            can_reduce
            and move_index >= 3
            and not board.is_capture(move)
            and move.promotion is None
            and move not in killer_moves.get(ply, [])
        )

       
        
       
        board.push(move)

        try:

            if move_index == 0:

                score = -negamax(
                    board, depth - 1, -beta, -alpha,
                    deadline,
                    ply=ply + 1,
                    allow_null=allow_null
                )

            else:

                if reduce_move and not board.is_check():

                    lmr_stats["reductions"] += 1

                    score = -negamax(
                        board, depth - 2,
                        -alpha - 1, -alpha,
                        deadline,
                        ply=ply + 1,
                        allow_null=allow_null
                    )

                    if score > alpha:

                        lmr_stats["researches"] += 1

                        score = -negamax(
                            board, depth - 1,
                            -alpha - 1, -alpha,
                            deadline,
                            ply=ply + 1,
                            allow_null=allow_null
                        )

                else:

                    score = -negamax(
                        board, depth - 1,
                        -alpha - 1, -alpha,
                        deadline,
                        ply=ply + 1,
                        allow_null=allow_null
                    )

                if alpha < score < beta:

                    score = -negamax(
                        board, depth - 1,
                        -beta, -alpha,
                        deadline,
                        ply=ply + 1,
                        allow_null=allow_null
                    )

        finally:
            board.pop()




        if score > best_score:
            best_score = score
            best_move = move

        alpha = max(alpha, score)

        if alpha >= beta:

            if not board.is_capture(move) and move.promotion is None:
                record_killer(ply, move)
                record_history(board.turn, move, depth)

            break

    if best_score <= original_alpha:
        flag = UPPER_BOUND

    elif best_score >= beta:
        flag = LOWER_BOUND

    else:
        flag = EXACT

    if allow_null and abs(best_score) < 90000:
        store(key, depth, best_score, flag, best_move)

    return best_score


def find_best_move(board, depth=4, clear_memory=True,
                   preferred_move=None, deadline=None,
                   return_score=False,
                   alpha=float("-inf"), beta=float("inf")):

    check_time(deadline)
    record_node()

    if board.is_game_over():
        return (None, None) if return_score else None

    if clear_memory:
        clear_table()
        clear_killers()
        clear_history()

    best_move = None
    best_score = float("-inf")

    moves = order_moves(board)

    if preferred_move in moves:
        moves.remove(preferred_move)
        moves.insert(0, preferred_move)

    for move in moves:

        board.push(move)

        try:
            score = -negamax(
                board, depth - 1, -beta, -alpha,
                deadline, ply=1
            )

        finally:
            board.pop()

        if score > best_score:
            best_score = score
            best_move = move

        alpha = max(alpha, score)

        if alpha >= beta:
            break

    if return_score:
        return best_move, best_score

    return best_move
