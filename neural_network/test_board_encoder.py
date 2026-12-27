
import chess
import torch

from neural_network.board_encoder import (
    INPUT_CHANNELS,
    INPUT_FEATURES,
    encode_board,
    encode_fen,
    encode_flat
)


def test_tensor_structure():

    board = chess.Board()

    tensor = encode_board(board)

    assert tensor.shape == (18, 8, 8)

    assert tensor.dtype == torch.float32

    assert tensor.device.type == "cpu"

    assert torch.isfinite(tensor).all()

    assert tensor.min().item() >= 0

    assert tensor.max().item() <= 1

    assert not tensor.requires_grad

    print("Tensor structure: PASSED")


def test_piece_encoding():

    board = chess.Board()

    tensor = encode_board(board)

    expected = [
        8, 2, 2, 2, 1, 1,
        8, 2, 2, 2, 1, 1
    ]

    actual = [
        int(tensor[channel].sum().item())
        for channel in range(12)
    ]

    assert actual == expected

    assert tensor[:12].sum().item() == 32

    assert tensor[0, 6, 4].item() == 1

    assert tensor[5, 7, 4].item() == 1

    assert tensor[6, 1, 4].item() == 1

    print("Piece encoding: PASSED")


def test_black_perspective():

    board = chess.Board()

    board.push_san("e4")

    tensor = encode_board(board)

    # Black's e7 pawn becomes an own pawn.

    assert tensor[0, 6, 4].item() == 1

    # White's e4 pawn is an opponent pawn.

    assert tensor[6, 3, 4].item() == 1

    assert tensor[5, 7, 4].item() == 1

    print("Black perspective: PASSED")


def test_perspective_symmetry():

    board = chess.Board()

    for move in [
        "e4", "c5",
        "Nf3", "d6",
        "d4"
    ]:

        board.push_san(move)

    original = encode_board(board)

    mirrored = encode_board(
        board.mirror()
    )

    assert torch.equal(
        original,
        mirrored
    )

    print("Perspective symmetry: PASSED")


def test_castling_rights():

    board = chess.Board(
        "r3k2r/8/8/8/8/8/8/R3K2R w Kq - 37 1"
    )

    tensor = encode_board(board)

    assert tensor[12].sum().item() == 64

    assert tensor[13].sum().item() == 0

    assert tensor[14].sum().item() == 0

    assert tensor[15].sum().item() == 64

    assert torch.equal(
        tensor,
        encode_board(board.mirror())
    )

    print("Castling rights: PASSED")


def test_en_passant():

    board = chess.Board()

    for move in [
        "e4", "a6",
        "e5", "d5"
    ]:

        board.push_san(move)

    assert board.has_legal_en_passant()

    tensor = encode_board(board)

    assert tensor[16].sum().item() == 1

    assert tensor[16, 2, 3].item() == 1

    assert torch.equal(
        tensor,
        encode_board(board.mirror())
    )

    board.push_san("Nf3")

    tensor = encode_board(board)

    assert tensor[16].sum().item() == 0

    print("En passant encoding: PASSED")


def test_halfmove_clock():

    board = chess.Board(
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 37 1"
    )

    tensor = encode_board(board)

    expected = torch.full(
        (8, 8),
        0.37,
        dtype=torch.float32
    )

    assert torch.allclose(
        tensor[17],
        expected
    )

    board.halfmove_clock = 150

    tensor = encode_board(board)

    assert tensor[17].min().item() == 1

    assert tensor[17].max().item() == 1

    print("Halfmove clock encoding: PASSED")


def test_fen_and_flat_encoding():

    board = chess.Board()

    direct = encode_board(board)

    from_fen = encode_fen(
        board.fen()
    )

    flat = encode_flat(board)

    assert torch.equal(
        direct,
        from_fen
    )

    assert flat.shape == (
        INPUT_FEATURES,
    )

    assert torch.equal(
        flat.reshape(
            INPUT_CHANNELS, 8, 8
        ),
        direct
    )

    print("FEN and flat encoding: PASSED")


def test_board_preservation():

    board = chess.Board()

    board.push_san("e4")

    board.push_san("e5")

    before = board.fen()

    moves_before = list(
        board.move_stack
    )

    encode_board(board)

    assert board.fen() == before

    assert board.move_stack == moves_before

    print("Board preservation: PASSED")


def test_invalid_board():

    board = chess.Board(None)

    try:

        encode_board(board)

    except ValueError:

        print("Invalid board rejection: PASSED")

        return

    raise AssertionError(
        "Invalid board was accepted"
    )


if __name__ == "__main__":

    print("=" * 60)

    print("COOKIE ENGINE BOARD ENCODER TESTS")

    print("=" * 60)

    test_tensor_structure()

    test_piece_encoding()

    test_black_perspective()

    test_perspective_symmetry()

    test_castling_rights()

    test_en_passant()

    test_halfmove_clock()

    test_fen_and_flat_encoding()

    test_board_preservation()

    test_invalid_board()

    print("\nALL BOARD ENCODER TESTS PASSED")
