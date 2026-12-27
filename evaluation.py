
import chess
from piece_tables import positional_bonus
from king_safety import king_safety_score
from mobility import total_mobility_score
from pawn_structure import pawn_structure_difference
from king_safety import king_safety_difference
from mobility import mobility_difference
from piece_map_optimization import fast_piece_map
KING_SAFETY_ENABLED = True
MOBILITY_ENABLED = True
PAWN_STRUCTURE_ENABLED = True
PIECE_MAP_OPTIMIZED = True

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0
}
from pawn_structure import total_pawn_structure_score


def evaluate_position(board):

    cached_eval_map = (
        fast_piece_map(board)
        if PIECE_MAP_OPTIMIZED
        else None
    )

    score = 0
    non_pawn_material = sum(
        PIECE_VALUES[piece.piece_type]
        for piece in (cached_eval_map if cached_eval_map is not None else board.piece_map()).values()
        if piece.piece_type not in (chess.PAWN, chess.KING)
    )

    endgame = non_pawn_material <= 2600

    for square, piece in (cached_eval_map if cached_eval_map is not None else board.piece_map()).items():
        value = PIECE_VALUES[piece.piece_type]
        value += positional_bonus(piece, square, endgame)

        if piece.color == chess.WHITE:
            score += value
        else:
            score -= value

    if KING_SAFETY_ENABLED:

        score += king_safety_difference(board)


    if MOBILITY_ENABLED:

        score += mobility_difference(board)


    
    if PAWN_STRUCTURE_ENABLED:

        score += pawn_structure_difference(board)
  


    return score if board.turn == chess.WHITE else -score

    if board.turn == chess.WHITE:
        return score
    else:
        return -score
