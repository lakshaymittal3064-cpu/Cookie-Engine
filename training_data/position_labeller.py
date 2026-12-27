
import chess
import chess.engine
import chess.pgn

import sys
import argparse
import time

from pathlib import Path
from datetime import datetime
from collections import Counter

from training_data.schema import (
    create_training_sample,
    sample_to_json,
    TEACHER_VERSION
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


LABEL_DIRECTORY = (
    RESULTS_DIRECTORY
    / "labelled_data"
)


LABEL_TIME = 1.0

MIN_DEPTH = 2


def extract_positions(pgn_path, smoke_test):

    seen_game_ids = set()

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
                    f"Invalid PGN: {game.errors}"
                )

            if game.headers.get(
                "TeacherVersion"
            ) != TEACHER_VERSION:

                raise RuntimeError(
                    "Unexpected teacher version"
                )

            game_id = game.headers["GameId"]

            if game_id in seen_game_ids:

                raise RuntimeError(
                    "Duplicate game ID"
                )

            seen_game_ids.add(game_id)

            opening_plies = int(
                game.headers["OpeningPlies"]
            )

            self_play_plies = int(
                game.headers["SelfPlayPlies"]
            )

            moves = list(
                game.mainline_moves()
            )

            if len(moves) != (
                opening_plies + self_play_plies
            ):

                raise RuntimeError(
                    "PGN move count mismatch"
                )

            board = game.board()

            for index, move in enumerate(moves):

                # Exclude randomized opening moves.

                if index >= opening_plies:

                    offset = index - opening_plies

                    selected = (
                        not smoke_test
                        or offset == self_play_plies // 2
                    )

                    if selected:

                        yield (
                            board.copy(stack=True),
                            game_id
                        )

                if move not in board.legal_moves:

                    raise RuntimeError(
                        "Illegal recorded move"
                    )

                board.push(move)


def label_position(engine, board, game_id):

    if not board.is_valid():

        return None, "Invalid position"

    if board.is_game_over(
        claim_draw=True
    ):

        return None, "Terminal position"

    # Reanalyse using Cookie's own search.

    result = engine.play(
        board,
        chess.engine.Limit(
            time=LABEL_TIME
        ),
        game=object(),
        info=chess.engine.INFO_ALL
    )

    if result.move is None:

        return None, "Missing best move"

    if result.move not in board.legal_moves:

        raise RuntimeError(
            "Illegal teacher move"
        )

    info = result.info

    depth = info.get(
        "depth", 0
    )

    if depth < MIN_DEPTH:

        return None, "Insufficient depth"

    score = info.get("score")

    if score is None:

        return None, "Missing evaluation"

    # Ensure the evaluation and best move
    # belong to the same reported variation.

    pv = info.get("pv", [])

    if not pv:

        return None, "Missing principal variation"

    if pv[0] != result.move:

        return None, "Inconsistent best move"

    # Convert to side-to-move perspective.

    relative_score = score.pov(
        board.turn
    )

    if relative_score.is_mate():

        return None, "Mate evaluation"

    score_cp = relative_score.score()

    if score_cp is None:

        return None, "Missing centipawn score"

    # Cookie currently reports some mate
    # evaluations as large centipawn values.

    if abs(score_cp) >= 90000:

        return None, "Mate-like evaluation"

    sample = create_training_sample(
        board=board,
        score_cp=score_cp,
        depth=depth,
        best_move=result.move,
        game_id=game_id
    )

    return sample, None


def run_labelling(pgn_path, smoke_test):

    pgn_path = Path(pgn_path)

    if not pgn_path.is_file():

        raise FileNotFoundError(
            f"PGN file not found: {pgn_path}"
        )

    LABEL_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    prefix = (
        "labels_smoke"
        if smoke_test
        else "labels"
    )

    output_path = LABEL_DIRECTORY / (
        f"{prefix}_{timestamp}.jsonl"
    )

    attempted = 0

    accepted = 0

    score_sum = 0

    minimum_score = None

    maximum_score = None

    depths = Counter()

    skipped = Counter()

    colours = Counter()

    start_time = time.perf_counter()

    print("=" * 60)

    print("COOKIE ENGINE POSITION LABELLER")

    print("=" * 60)

    print("Teacher version:", TEACHER_VERSION)

    print("Source PGN:", pgn_path)

    print("Labelling time:", LABEL_TIME)

    print("Minimum depth:", MIN_DEPTH)

    print("Smoke test:", smoke_test)

    print("Output file:", output_path)

    with chess.engine.SimpleEngine.popen_uci(
        [sys.executable, "uci.py"],
        cwd=str(ENGINE_DIRECTORY),
        timeout=30
    ) as engine:

        engine.ping()

        with output_path.open(
            "x",
            encoding="utf-8"
        ) as output_file:

            for board, game_id in extract_positions(
                pgn_path,
                smoke_test
            ):

                attempted += 1

                sample, reason = label_position(
                    engine,
                    board,
                    game_id
                )

                if sample is None:

                    skipped[reason] += 1

                else:

                    output_file.write(
                        sample_to_json(sample)
                        + "\n"
                    )

                    output_file.flush()

                    accepted += 1

                    cp = sample["score_cp"]

                    score_sum += cp

                    depths[sample["depth"]] += 1

                    colours[
                        sample["side_to_move"]
                    ] += 1

                    if minimum_score is None:

                        minimum_score = cp

                        maximum_score = cp

                    else:

                        minimum_score = min(
                            minimum_score, cp
                        )

                        maximum_score = max(
                            maximum_score, cp
                        )

                if (
                    smoke_test
                    or attempted == 1
                    or attempted % 25 == 0
                ):

                    print(
                        f"Processed: {attempted} | "
                        f"Accepted: {accepted} | "
                        f"Skipped: {attempted - accepted}",
                        flush=True
                    )

                    if smoke_test:

                        if sample is not None:

                            print(
                                "  Score:",
                                sample["score_cp"],
                                "Depth:",
                                sample["depth"],
                                "Move:",
                                sample["best_move"]
                            )

                        else:

                            print(
                                "  Skipped:",
                                reason
                            )

        engine.quit()

    elapsed = (
        time.perf_counter()
        - start_time
    )

    print("\n" + "=" * 60)

    print("FINAL POSITION LABELLING STATISTICS")

    print("=" * 60)

    print("Positions processed:", attempted)

    print("Labelled samples:", accepted)

    print(
        "Skipped positions:",
        attempted - accepted
    )

    if attempted:

        print(
            "Acceptance rate:",
            round(
                accepted / attempted * 100,
                2
            ),
            "%"
        )

    print("\nSKIP REASONS")

    if not skipped:

        print("None")

    for reason, count in skipped.items():

        print(f"{reason}: {count}")

    print("\nSEARCH DEPTH DISTRIBUTION")

    for depth, count in sorted(
        depths.items()
    ):

        print(f"Depth {depth}: {count}")

    print("\nCOLOUR DISTRIBUTION")

    print("White:", colours["white"])

    print("Black:", colours["black"])

    if accepted:

        print("\nEVALUATION STATISTICS")

        print("Minimum score:", minimum_score)

        print("Maximum score:", maximum_score)

        print(
            "Average score:",
            round(score_sum / accepted, 2)
        )

        average_depth = (
            sum(
                depth * count
                for depth, count in depths.items()
            )
            / accepted
        )

        print(
            "Average depth:",
            round(average_depth, 2)
        )

    print(
        "\nTotal time:",
        round(elapsed, 2),
        "seconds"
    )

    print(
        "Labels per second:",
        round(accepted / elapsed, 2)
    )

    print("Dataset saved to:", output_path)

    if accepted == 0:

        raise RuntimeError(
            "No valid labels were generated"
        )

    print("\nPOSITION LABELLING COMPLETED")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pgn",
        type=Path,
        default=DEFAULT_PGN
    )

    parser.add_argument(
        "--smoke",
        action="store_true"
    )

    args = parser.parse_args()

    run_labelling(
        pgn_path=args.pgn,
        smoke_test=args.smoke
    )
