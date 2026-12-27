
import chess
import chess.pgn

import sqlite3
import argparse
import time

from pathlib import Path
from datetime import datetime
from collections import Counter, defaultdict
from contextlib import closing

from training_data.schema import (
    create_training_sample,
    sample_to_json,
    TEACHER_VERSION
)

from training_data.position_generator import (
    position_key
)

from training_data.dataset_storage import (
    DEFAULT_DATABASE,
    FIELDS
)


ENGINE_DIRECTORY = Path(
    __file__
).resolve().parents[1]


from training_data.storage_config import RESULTS_ROOT


RESULTS_DIRECTORY = RESULTS_ROOT


DEFAULT_PGN = (
    RESULTS_DIRECTORY
    / "self_play"
    / "self_play_20261226_222411_594601.pgn"
)


VALIDATED_DIRECTORY = (
    RESULTS_DIRECTORY
    / "validated_data"
)


MIN_DEPTH = 2

OUTLIER_THRESHOLD = 1000

CONFLICT_THRESHOLD = 100


# Held-out positions from Phase 3.
# These positions must not enter training.


HELD_OUT_FENS = [

    # Original Ng5 regression

    "r2qkbnr/ppp2ppp/2n1b3/1N6/3p4/5N2/PPPPQPPP/R1B1KB1R w KQkq - 2 7",

    # Stockfish benchmark: Game 3

    "r1b2rk1/pppp1ppp/3n4/P3Pq2/2P5/2N1bN1P/6P1/R1nQ1R1K b - - 2 20",

    "r1b2rk1/pppp1ppp/8/P2NPq2/2n5/4bN1P/6P1/R1nQ1R1K b - - 1 21",

    # Stockfish benchmark: Game 10

    "1k3b1r/ppp2ppp/6q1/3n4/1PQ1p3/P3P2P/1B1N1Pr1/R2K3R b - - 1 23",

    "1k3b1r/ppp2ppp/6q1/3n4/1PQ1p3/P3P2P/1B1NKP2/R5rR b - - 3 24",

    # Stockfish benchmark: Game 15

    "1k1r2r1/pp2bpp1/3p1n1p/2pPqb2/8/2N2B1P/PPPB1PP1/1R1QR1K1 b - - 4 16",

    "1k1r2r1/pp2bpp1/3p1n1p/2pPq3/8/2N2B1P/PPQB1PP1/1R2R1K1 b - - 0 17",

    "1k1r2r1/p3Rp2/1p1p1B1p/2p3p1/4Q3/5BPP/qP3P2/3R2K1 b - - 1 26"

]


def load_held_out_keys():

    keys = set()

    for fen in HELD_OUT_FENS:

        board = chess.Board(fen)

        if not board.is_valid():

            raise RuntimeError(
                "Invalid held-out position"
            )

        keys.add(
            position_key(board)
        )

    return keys


def load_source_positions(pgn_paths):

    positions = {}

    game_ids = set()

    for pgn_path in pgn_paths:

        with pgn_path.open(
            encoding="utf-8"
        ) as pgn_file:

            while True:

                game = chess.pgn.read_game(
                    pgn_file
                )

                if game is None:

                    break

                if game.errors:

                    raise RuntimeError(
                        f"PGN errors: {game.errors}"
                    )

                if game.headers.get(
                    "TeacherVersion"
                ) != TEACHER_VERSION:

                    raise RuntimeError(
                        "Unexpected teacher version"
                    )

                game_id = game.headers["GameId"]

                if game_id in game_ids:

                    raise RuntimeError(
                        "Duplicate source game ID"
                    )

                game_ids.add(game_id)

                opening_plies = int(
                    game.headers["OpeningPlies"]
                )

                self_play_plies = int(
                    game.headers["SelfPlayPlies"]
                )

                board = game.board()

                moves = list(
                    game.mainline_moves()
                )

                if board.fen() != chess.Board().fen():

                    raise RuntimeError(
                        "Unexpected starting position"
                    )

                if (
                    opening_plies < 0
                    or self_play_plies < 1
                    or len(moves) !=
                    opening_plies + self_play_plies
                ):

                    raise RuntimeError(
                        "Incorrect PGN move count"
                    )

                for index, move in enumerate(moves):

                    if index >= opening_plies:

                        positions[
                            (game_id, board.ply())
                        ] = board.copy(stack=True)

                    if move not in board.legal_moves:

                        raise RuntimeError(
                            "Illegal source game move"
                        )

                    board.push(move)

                outcome = board.outcome(
                    claim_draw=True
                )

                expected_result = (
                    outcome.result()
                    if outcome is not None
                    else "*"
                )

                if game.headers["Result"] != expected_result:

                    raise RuntimeError(
                        "Incorrect source game result"
                    )

    return positions, len(game_ids)


def validate_sample(row, source_positions):

    sample = {
        field: row[field]
        for field in FIELDS
    }

    source_key = (
        sample["game_id"],
        sample["ply"]
    )

    if source_key not in source_positions:

        raise ValueError(
            "Source position not found"
        )

    board = source_positions[source_key]

    if sample["fen"] != board.fen():

        raise ValueError(
            "FEN mismatch with source game"
        )

    if sample["depth"] < MIN_DEPTH:

        raise ValueError(
            "Insufficient search depth"
        )

    move = chess.Move.from_uci(
        sample["best_move"]
    )

    # Reuse our original schema validation.

    expected_sample = create_training_sample(
        board=board,
        score_cp=sample["score_cp"],
        depth=sample["depth"],
        best_move=move,
        game_id=sample["game_id"]
    )

    if sample != expected_sample:

        raise ValueError(
            "Sample metadata mismatch"
        )

    key = position_key(board)

    if row["position_key"] != key:

        raise ValueError(
            "Stored position key mismatch"
        )

    return sample, key


def run_validation(database_path, pgn_paths):

    start_time = time.perf_counter()

    if not database_path.is_file():

        raise FileNotFoundError(
            f"Database not found: {database_path}"
        )

    print("=" * 60)

    print("COOKIE ENGINE DATASET VALIDATOR")

    print("=" * 60)

    held_out_keys = load_held_out_keys()

    source_positions, source_games = (
        load_source_positions(pgn_paths)
    )

    print("Source games:", source_games)

    print(
        "Source candidate positions:",
        len(source_positions)
    )

    print(
        "Protected held-out positions:",
        len(held_out_keys)
    )

    groups = defaultdict(list)

    errors = []

    processed = 0

    held_out_count = 0

    shallow_count = 0

    outlier_count = 0

    valid_count = 0

    # Open database in read-only mode.

    database_uri = (
        database_path.resolve().as_uri()
        + "?mode=ro"
    )

    with closing(
        sqlite3.connect(
            database_uri,
            uri=True
        )
    ) as connection:

        connection.row_factory = sqlite3.Row

        integrity = connection.execute(
            "PRAGMA quick_check"
        ).fetchone()[0]

        if integrity != "ok":

            raise RuntimeError(
                "Database integrity check failed"
            )

        rows = connection.execute(
            """
            SELECT *
            FROM samples
            ORDER BY game_id, ply
            """
        )

        for row in rows:

            processed += 1

            try:

                sample, key = validate_sample(
                    row,
                    source_positions
                )

            except (
                ValueError,
                TypeError,
                KeyError
            ) as error:

                errors.append(
                    (
                        row["game_id"],
                        row["ply"],
                        str(error)
                    )
                )

                continue

            valid_count += 1

            if key in held_out_keys:

                held_out_count += 1

                continue

            if sample["depth"] == 2:

                shallow_count += 1

            if abs(
                sample["score_cp"]
            ) > OUTLIER_THRESHOLD:

                outlier_count += 1

            groups[key].append(sample)

    print("\nVALIDATION STATISTICS")

    print("Processed samples:", processed)

    print("Valid samples:", valid_count)

    print("Invalid samples:", len(errors))

    print(
        "Held-out samples excluded:",
        held_out_count
    )

    print(
        "Depth-2 samples flagged:",
        shallow_count
    )

    print(
        "Evaluation outliers flagged:",
        outlier_count
    )

    if errors:

        print("\nFIRST VALIDATION ERRORS")

        for error in errors[:10]:

            print(error)

        raise RuntimeError(
            "Dataset validation failed. "
            "No validated dataset exported."
        )

    validated_samples = []

    duplicates_removed = 0

    duplicate_groups = 0

    conflicting_groups = 0

    maximum_score_difference = 0

    for key, samples in groups.items():

        if len(samples) > 1:

            duplicate_groups += 1

            duplicates_removed += (
                len(samples) - 1
            )

            scores = [
                sample["score_cp"]
                for sample in samples
            ]

            difference = (
                max(scores) - min(scores)
            )

            maximum_score_difference = max(
                maximum_score_difference,
                difference
            )

            if difference > CONFLICT_THRESHOLD:

                conflicting_groups += 1

        # Prefer the deepest available search.
        # Resolve equal-depth ties deterministically.

        selected = min(
            samples,
            key=lambda sample: (
                -sample["depth"],
                sample["game_id"],
                sample["ply"]
            )
        )

        validated_samples.append(selected)

    if not validated_samples:

        raise RuntimeError(
            "No validated samples available"
        )

    validated_samples.sort(
        key=lambda sample: (
            sample["game_id"],
            sample["ply"]
        )
    )

    assert len(validated_samples) == (
        valid_count
        - held_out_count
        - duplicates_removed
    )

    output_keys = {
        position_key(
            chess.Board(sample["fen"])
        )
        for sample in validated_samples
    }

    assert len(output_keys) == len(
        validated_samples
    )

    assert not (
        output_keys & held_out_keys
    )

    VALIDATED_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_path = (
        VALIDATED_DIRECTORY
        / f"validated_{timestamp}.jsonl"
    )

    with output_path.open(
        "x",
        encoding="utf-8"
    ) as output_file:

        for sample in validated_samples:

            output_file.write(
                sample_to_json(sample)
                + "\n"
            )

    depths = Counter(
        sample["depth"]
        for sample in validated_samples
    )

    colours = Counter(
        sample["side_to_move"]
        for sample in validated_samples
    )

    final_games = {
        sample["game_id"]
        for sample in validated_samples
    }

    print("\nDUPLICATE ANALYSIS")

    print(
        "Duplicate groups:",
        duplicate_groups
    )

    print(
        "Repeated records removed:",
        duplicates_removed
    )

    print(
        "Conflicting evaluation groups:",
        conflicting_groups
    )

    print(
        "Maximum duplicate score difference:",
        maximum_score_difference,
        "cp"
    )

    print("\nFINAL DATASET STATISTICS")

    print(
        "Validated samples:",
        len(validated_samples)
    )

    print(
        "Unique position keys:",
        len(output_keys)
    )

    print(
        "Source games represented:",
        len(final_games)
    )

    print(
        "Retention rate:",
        round(
            len(validated_samples)
            / processed * 100,
            2
        ),
        "%"
    )

    print("\nSEARCH DEPTH DISTRIBUTION")

    for depth, count in sorted(
        depths.items()
    ):

        print(f"Depth {depth}: {count}")

    print("\nCOLOUR DISTRIBUTION")

    for colour, count in sorted(
        colours.items()
    ):

        print(f"{colour}: {count}")

    average_depth = sum(
        sample["depth"]
        for sample in validated_samples
    ) / len(validated_samples)

    print(
        "\nAverage depth:",
        round(average_depth, 2)
    )

    print("Source game verification: PASSED")

    print("Duplicate protection: PASSED")

    print("Held-out protection: PASSED")

    print("Original database: UNCHANGED")

    print(
        "Total time:",
        round(
            time.perf_counter() - start_time,
            3
        ),
        "seconds"
    )

    print(
        "Validated dataset saved to:",
        output_path
    )

    print("\nDATASET VALIDATION COMPLETED")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DATABASE
    )

    parser.add_argument(
        "--pgn",
        type=Path,
        nargs="+",
        default=[DEFAULT_PGN]
    )

    args = parser.parse_args()

    run_validation(
        database_path=args.db,
        pgn_paths=args.pgn
    )
