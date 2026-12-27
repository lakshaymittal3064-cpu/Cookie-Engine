
import chess


# Precompute all 12 possible piece objects
CACHED_PIECES = {
    (color, piece_type): chess.Piece(piece_type, color)

    for color in (chess.WHITE, chess.BLACK)

    for piece_type in chess.PIECE_TYPES
}


def fast_piece_map(board):

    result = {}

    white_pieces = board.occupied_co[chess.WHITE]

    piece_bitboards = (
        (chess.PAWN, board.pawns),
        (chess.KNIGHT, board.knights),
        (chess.BISHOP, board.bishops),
        (chess.ROOK, board.rooks),
        (chess.QUEEN, board.queens),
        (chess.KING, board.kings)
    )

    for piece_type, bitboard in piece_bitboards:

        for square in chess.scan_forward(bitboard):

            color = bool(
                white_pieces & chess.BB_SQUARES[square]
            )

            result[square] = CACHED_PIECES[
                (color, piece_type)
            ]

    return result
