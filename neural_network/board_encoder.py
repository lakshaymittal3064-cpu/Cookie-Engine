
import chess
import torch


ENCODER_VERSION = 1

INPUT_CHANNELS = 18

BOARD_SIZE = 8

INPUT_FEATURES = (
    INPUT_CHANNELS
    * BOARD_SIZE
    * BOARD_SIZE
)


def square_coordinates(square, perspective):

    rank = chess.square_rank(square)

    file = chess.square_file(square)

    if perspective == chess.WHITE:

        row = 7 - rank

    else:

        row = rank

    return row, file


def encode_board(board):

    if board.chess960:

        raise ValueError(
            "Chess960 is not supported"
        )

    if not board.is_valid():

        raise ValueError(
            "Cannot encode an invalid board"
        )

    perspective = board.turn

    opponent = not perspective

    tensor = torch.zeros(
        (
            INPUT_CHANNELS,
            BOARD_SIZE,
            BOARD_SIZE
        ),
        dtype=torch.float32
    )

    # Channels 0-11: piece locations

    for square, piece in board.piece_map().items():

        channel = piece.piece_type - 1

        if piece.color != perspective:

            channel += 6

        row, file = square_coordinates(
            square,
            perspective
        )

        tensor[channel, row, file] = 1.0

    # Channel 12: own kingside castling

    if board.has_kingside_castling_rights(
        perspective
    ):

        tensor[12].fill_(1.0)

    # Channel 13: own queenside castling

    if board.has_queenside_castling_rights(
        perspective
    ):

        tensor[13].fill_(1.0)

    # Channel 14: opponent kingside castling

    if board.has_kingside_castling_rights(
        opponent
    ):

        tensor[14].fill_(1.0)

    # Channel 15: opponent queenside castling

    if board.has_queenside_castling_rights(
        opponent
    ):

        tensor[15].fill_(1.0)

    # Channel 16: legal en passant target

    if (
        board.ep_square is not None
        and board.has_legal_en_passant()
    ):

        row, file = square_coordinates(
            board.ep_square,
            perspective
        )

        tensor[16, row, file] = 1.0

    # Channel 17: normalized halfmove clock

    halfmove = min(
        board.halfmove_clock,
        100
    )

    tensor[17].fill_(
        halfmove / 100.0
    )

    return tensor


def encode_fen(fen):

    board = chess.Board(fen)

    return encode_board(board)


def encode_flat(board):

    return encode_board(board).reshape(
        INPUT_FEATURES
    )


if __name__ == "__main__":

    board = chess.Board()

    tensor = encode_board(board)

    print("=" * 60)

    print("COOKIE ENGINE BOARD ENCODER")

    print("=" * 60)

    print("Encoder version:", ENCODER_VERSION)

    print("Tensor shape:", tensor.shape)

    print("Tensor dtype:", tensor.dtype)

    print("Input channels:", INPUT_CHANNELS)

    print("Input features:", INPUT_FEATURES)

    print(
        "Pieces encoded:",
        int(tensor[:12].sum().item())
    )

    print(
        "Flattened shape:",
        encode_flat(board).shape
    )

    print("BOARD ENCODING COMPLETED")
