import chess
import numpy as np


FAST_ENCODER_VERSION = 1

INPUT_SHAPE = (18, 8, 8)

INPUT_FEATURES = 1152


def encode_board_numpy(board):

    if board.chess960:
        raise ValueError("Chess960 is not supported")

    if not board.is_valid():
        raise ValueError("Cannot encode an invalid board")

    perspective = board.turn
    opponent = not perspective

    # White perspective reverses rank order.
    # Black perspective preserves rank order.

    orientation = 56 if perspective == chess.WHITE else 0

    encoded = np.zeros(
        (18, 64),
        dtype=np.float32
    )

    # Piece channels: own pieces, then opposing pieces.

    for color, offset in (
        (perspective, 0),
        (opponent, 6)
    ):

        for piece_type in chess.PIECE_TYPES:

            channel = offset + piece_type - 1

            mask = board.pieces_mask(
                piece_type, color
            )

            for square in chess.scan_forward(mask):

                encoded[
                    channel,
                    square ^ orientation
                ] = 1.0

    # Castling rights.

    if board.has_kingside_castling_rights(perspective):
        encoded[12].fill(1.0)

    if board.has_queenside_castling_rights(perspective):
        encoded[13].fill(1.0)

    if board.has_kingside_castling_rights(opponent):
        encoded[14].fill(1.0)

    if board.has_queenside_castling_rights(opponent):
        encoded[15].fill(1.0)

    # Legal en passant target.

    if (
        board.ep_square is not None
        and board.has_legal_en_passant()
    ):

        encoded[
            16,
            board.ep_square ^ orientation
        ] = 1.0

    # Normalized halfmove clock.

    encoded[17].fill(
        min(board.halfmove_clock, 100) / 100.0
    )

    return encoded.reshape(INPUT_SHAPE)


def encode_flat_numpy(board):

    return encode_board_numpy(board).reshape(
        INPUT_FEATURES
    )


def encode_fen_numpy(fen):

    return encode_board_numpy(chess.Board(fen))
