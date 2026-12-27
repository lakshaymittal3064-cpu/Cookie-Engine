
import chess
import random

from collections import Counter
from dataclasses import dataclass


OPENINGS = {

    "Italian Game":
        "e4 e5 Nf3 Nc6 Bc4 Bc5",

    "Ruy Lopez":
        "e4 e5 Nf3 Nc6 Bb5 a6",

    "Sicilian Defence":
        "e4 c5 Nf3 d6",

    "French Defence":
        "e4 e6 d4 d5",

    "Caro-Kann Defence":
        "e4 c6 d4 d5",

    "Queen's Gambit":
        "d4 d5 c4 e6",

    "King's Indian Defence":
        "d4 Nf6 c4 g6",

    "London System":
        "d4 d5 Bf4 Nf6",

    "English Opening":
        "c4 e5 Nc3 Nf6",

    "Reti Opening":
        "Nf3 d5 c4 e6"

}


@dataclass
class OpeningSeed:

    opening: str

    board: chess.Board


def position_key(board):

    # Ignore move counters when detecting duplicates.

    return " ".join(
        board.fen().split()[:4]
    )


def build_opening(opening_name):

    if opening_name not in OPENINGS:

        raise ValueError(
            "Unknown opening"
        )

    board = chess.Board()

    moves = OPENINGS[opening_name].split()

    for san in moves:

        board.push_san(san)

    return board


def extend_opening(board, extra_plies, rng):

    board = board.copy()

    for _ in range(extra_plies):

        if board.is_game_over(claim_draw=True):

            break

        legal_moves = sorted(
            board.legal_moves,
            key=lambda move: move.uci()
        )

        if not legal_moves:

            break

        move = rng.choice(legal_moves)

        board.push(move)

    return board


def generate_opening_seeds(
    count,
    seed=42
):

    if type(count) is not int or count < 1:

        raise ValueError(
            "Count must be a positive integer"
        )

    rng = random.Random(seed)

    positions = []

    seen = set()

    opening_names = list(OPENINGS)

    attempts = 0

    max_attempts = count * 100

    while len(positions) < count:

        attempts += 1

        if attempts > max_attempts:

            raise RuntimeError(
                "Unable to generate enough unique positions"
            )

        # Cycle through all opening families.

        opening_name = opening_names[
            len(positions) % len(opening_names)
        ]

        board = build_opening(opening_name)

        # Alternate White and Black to move.

        if len(positions) % 2 == 0:

            extra_plies = rng.choice(
                [2, 4, 6]
            )

        else:

            extra_plies = rng.choice(
                [1, 3, 5]
            )

        board = extend_opening(
            board,
            extra_plies,
            rng
        )

        if not board.is_valid():

            continue

        if board.is_game_over(
            claim_draw=True
        ):

            continue

        key = position_key(board)

        if key in seen:

            continue

        seen.add(key)

        positions.append(
            OpeningSeed(
                opening=opening_name,
                board=board
            )
        )

    return positions


def main():

    print("=" * 60)

    print("COOKIE ENGINE POSITION GENERATOR")

    print("=" * 60)

    positions = generate_opening_seeds(
        count=100,
        seed=42
    )

    print(
        "\nGenerated positions:",
        len(positions)
    )

    # Test 1: Correct position count.

    assert len(positions) == 100

    # Test 2: Legal positions.

    assert all(
        sample.board.is_valid()
        for sample in positions
    )

    print("Legal position test: PASSED")

    # Test 3: Non-terminal positions.

    assert all(
        not sample.board.is_game_over(
            claim_draw=True
        )
        for sample in positions
    )

    print("Non-terminal position test: PASSED")

    # Test 4: Duplicate detection.

    keys = {
        position_key(sample.board)
        for sample in positions
    }

    assert len(keys) == len(positions)

    print("Duplicate position test: PASSED")

    # Test 5: Reproducibility.

    repeated = generate_opening_seeds(
        count=100,
        seed=42
    )

    assert [
        sample.board.fen()
        for sample in positions
    ] == [
        sample.board.fen()
        for sample in repeated
    ]

    print("Reproducibility test: PASSED")

    # Test 6: Different random seed.

    different = generate_opening_seeds(
        count=100,
        seed=99
    )

    assert [
        sample.board.fen()
        for sample in positions
    ] != [
        sample.board.fen()
        for sample in different
    ]

    print("Random diversity test: PASSED")

    # Test 7: Verify complete move history.

    for sample in positions:

        replay = chess.Board()

        for move in sample.board.move_stack:

            assert move in replay.legal_moves

            replay.push(move)

        assert replay.fen() == sample.board.fen()

    print("Move history test: PASSED")

    # Test 8: Side-to-move balance.

    white_count = sum(
        sample.board.turn == chess.WHITE
        for sample in positions
    )

    black_count = len(positions) - white_count

    assert white_count == 50

    assert black_count == 50

    print("Colour balance test: PASSED")

    print("\nOPENING DISTRIBUTION")

    distribution = Counter(
        sample.opening
        for sample in positions
    )

    for opening, count in distribution.items():

        print(f"{opening}: {count}")

    print("\nPOSITION STATISTICS")

    print("Total positions:", len(positions))

    print("Unique positions:", len(keys))

    print("White to move:", white_count)

    print("Black to move:", black_count)

    print("\nFIRST 5 GENERATED POSITIONS")

    for index, sample in enumerate(
        positions[:5],
        start=1
    ):

        print(f"\nPosition {index}")

        print("Opening:", sample.opening)

        print("FEN:", sample.board.fen())

        print(sample.board)

    print("\nALL POSITION GENERATOR TESTS PASSED")


if __name__ == "__main__":

    main()
