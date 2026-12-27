
import chess
import chess.engine
import chess.pgn
import sys

from pathlib import Path
from contextlib import ExitStack
from profile_engine import positions


from cookie_paths import configured_path, BENCHMARK_RESULTS, VERSIONS_ROOT

PGN_PATH = configured_path(
    "COOKIE_BENCHMARK_PGN",
    BENCHMARK_RESULTS / "stockfish_benchmark_20261226_004621_003537.pgn"
)


CRITICAL_POSITIONS = {
    "3": [20, 21],
    "10": [23, 24],
    "15": [16, 17, 26]
}


def load_critical_positions():

    cases = []

    with PGN_PATH.open(
        encoding="utf-8"
    ) as pgn_file:

        while True:

            game = chess.pgn.read_game(pgn_file)

            if game is None:
                break

            round_number = game.headers.get("Round")

            if round_number not in CRITICAL_POSITIONS:
                continue

            board = game.board()

            for move in game.mainline_moves():

                if (
                    board.turn == chess.BLACK
                    and board.fullmove_number
                    in CRITICAL_POSITIONS[round_number]
                ):

                    cases.append((
                        f"Game {round_number}, "
                        f"Move {board.fullmove_number}",
                        board.copy(),
                        move
                    ))

                board.push(move)

    # Include our original regression position

    board = positions["Regression position"].copy()

    cases.append((
        "Original Ng5 regression",
        board,
        board.parse_san("Ng5")
    ))

    return cases


def format_score(info, color):

    score = info.get("score")

    if score is None:
        return "Unavailable"

    return str(score.pov(color))


def analyse_position(
    cookie,
    stockfish,
    name,
    board,
    played_move
):

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print(board)

    print("\nFEN:", board.fen())

    color = board.turn

    print(
        "Side to move:",
        "White" if color else "Black"
    )

    print(
        "Original move:",
        board.san(played_move)
    )

    # Cookie analysis at depth 4

    cookie_result = cookie.play(
        board,
        chess.engine.Limit(depth=4),
        game=object(),
        info=chess.engine.INFO_ALL
    )

    print(
        "Cookie depth 4 move:",
        board.san(cookie_result.move)
    )

    print(
        "Cookie evaluation:",
        format_score(cookie_result.info, color)
    )

    # Full-strength Stockfish reference

    reference = stockfish.analyse(
        board,
        chess.engine.Limit(depth=14),
        game=object()
    )

    best_move = reference["pv"][0]

    print(
        "Stockfish best move:",
        board.san(best_move)
    )

    print(
        "Stockfish best evaluation:",
        format_score(reference, color)
    )

    # Evaluate Cookie's original move

    forced = stockfish.analyse(
        board,
        chess.engine.Limit(depth=14),
        root_moves=[played_move],
        game=object()
    )

    print(
        "Stockfish evaluation of original move:",
        format_score(forced, color)
    )

    best_score = reference["score"].pov(color)
    played_score = forced["score"].pov(color)

    if (
        not best_score.is_mate()
        and not played_score.is_mate()
    ):

        difference = (
            best_score.score()
            - played_score.score()
        )

        print(
            "Estimated centipawn loss:",
            max(0, difference)
        )

    else:

        print("Mate score detected")

    # Check for immediate opponent checkmate

    board.push(played_move)

    try:

        mating_moves = []

        for reply in list(board.legal_moves):

            san = board.san(reply)

            board.push(reply)

            try:

                if board.is_checkmate():

                    mating_moves.append(san)

            finally:

                board.pop()

        if mating_moves:

            print(
                "Opponent mate in one:",
                ", ".join(mating_moves)
            )

    finally:

        board.pop()


def main():

    if len(sys.argv) != 2:

        print(
            'Usage: python analyse_weaknesses.py '
            '"STOCKFISH_PATH"'
        )

        return

    stockfish_path = Path(
        sys.argv[1]
    ).resolve()

    cases = load_critical_positions()

    print("Critical positions:", len(cases))

    with ExitStack() as stack:

        cookie = chess.engine.SimpleEngine.popen_uci(
            [sys.executable, "uci.py"],
            cwd=str(configured_path("COOKIE_ANALYSIS_ENGINE_DIR", VERSIONS_ROOT / "v0.11.0")),
            timeout=120
        )

        stack.callback(cookie.close)
        stack.callback(cookie.quit)

        stockfish = chess.engine.SimpleEngine.popen_uci(
            [str(stockfish_path)],
            cwd=str(stockfish_path.parent),
            timeout=120
        )

        stack.callback(stockfish.close)
        stack.callback(stockfish.quit)

        options = {
            "UCI_LimitStrength": False
        }

        if "Skill Level" in stockfish.options:

            options["Skill Level"] = 20

        if "Threads" in stockfish.options:

            options["Threads"] = 1

        if "Hash" in stockfish.options:

            options["Hash"] = 64

        stockfish.configure(options)

        for name, board, played_move in cases:

            analyse_position(
                cookie,
                stockfish,
                name,
                board,
                played_move
            )

    print("\nALL TACTICAL ANALYSIS COMPLETED")


if __name__ == "__main__":

    main()
