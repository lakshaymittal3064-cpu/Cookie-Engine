
import chess
from evaluation import PIECE_VALUES


def score_move(board, move):
    score = 0

    if board.is_capture(move):

        attacker = board.piece_at(move.from_square)

        if board.is_en_passant(move):
            victim_value = PIECE_VALUES[chess.PAWN]
        else:
            victim = board.piece_at(move.to_square)
            victim_value = PIECE_VALUES[victim.piece_type]

        attacker_value = PIECE_VALUES[attacker.piece_type]

        if attacker.piece_type == chess.KING:
            attacker_value = 1000

        score += 10000 + (10 * victim_value) - attacker_value

    if move.promotion:
        score += 20000 + PIECE_VALUES[move.promotion]

    return score


def order_moves(board):
    return sorted(
        board.legal_moves,
        key=lambda move: score_move(board, move),
        reverse=True
    )
