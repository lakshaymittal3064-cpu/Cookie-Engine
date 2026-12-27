
import chess
import chess.engine
import chess.pgn
import sys

from pathlib import Path
from datetime import datetime
from itertools import combinations
from contextlib import ExitStack


from cookie_paths import VERSIONS_ROOT, CHAMPIONSHIP_RESULTS

VERSIONS = {
    "v0.9.0": str(VERSIONS_ROOT / "v0.9.0"),
    "v0.10.0": str(VERSIONS_ROOT / "v0.10.0"),
    "v0.11.0": str(VERSIONS_ROOT / "v0.11.0")
}


MOVE_TIME = 0.5

MAX_PLIES = 200


OPENINGS = {
    "Starting position": [],

    "Italian Game": [
        "e4", "e5",
        "Nf3", "Nc6",
        "Bc4", "Bc5"
    ],

    "Queen's Gambit": [
        "d4", "d5",
        "c4", "e6"
    ],

    "Sicilian Defence": [
        "e4", "c5",
        "Nf3", "d6"
    ]
}


# ----------------------------------------
# PLAY A SINGLE GAME
# ----------------------------------------

def play_game(
    engines,
    white,
    black,
    opening,
    opening_moves,
    game_number,
    max_plies
):

    board = chess.Board()

    game = chess.pgn.Game()

    game.headers["Event"] = "Cookie Engine Championship"
    game.headers["Site"] = "Local Computer"
    game.headers["Date"] = datetime.now().strftime(
        "%Y.%m.%d"
    )
    game.headers["Round"] = str(game_number)
    game.headers["White"] = "Cookie " + white
    game.headers["Black"] = "Cookie " + black
    game.headers["Opening"] = opening

    node = game

    game_token = object()

    for san in opening_moves:

        move = board.parse_san(san)

        board.push(move)

        node = node.add_variation(move)

    played_plies = 0

    while played_plies < max_plies:

        if board.is_game_over(claim_draw=True):
            break

        version = white if board.turn else black

        engine = engines[version]

        result = engine.play(
            board,
            chess.engine.Limit(time=MOVE_TIME),
            game=game_token
        )

        move = result.move

        if move is None or move not in board.legal_moves:

            raise RuntimeError(
                f"Illegal move returned by {version}: {move}"
            )

        board.push(move)

        node = node.add_variation(move)

        played_plies += 1

    outcome = board.outcome(claim_draw=True)

    if outcome is not None:

        result_text = outcome.result()

        reason = outcome.termination.name

        game.headers["Termination"] = "normal"

    else:

        result_text = "*"

        reason = "MOVE LIMIT REACHED"

        game.headers["Termination"] = "unterminated"

    game.headers["Result"] = result_text

    return game, result_text, reason, played_plies


# ----------------------------------------
# TOURNAMENT STATISTICS
# ----------------------------------------

def get_statistics(records, version):

    wins = 0
    draws = 0
    losses = 0
    unfinished = 0

    for record in records:

        white = record["white"]
        black = record["black"]
        result = record["result"]

        if version not in (white, black):
            continue

        if result == "*":

            unfinished += 1

        elif result == "1/2-1/2":

            draws += 1

        elif (
            result == "1-0" and version == white
        ) or (
            result == "0-1" and version == black
        ):

            wins += 1

        else:

            losses += 1

    points = wins + draws * 0.5

    completed = wins + draws + losses

    percentage = (
        points / completed * 100
        if completed else 0
    )

    return {
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "unfinished": unfinished,
        "points": points,
        "completed": completed,
        "percentage": percentage
    }


# ----------------------------------------
# PRINT STANDINGS
# ----------------------------------------

def print_standings(records):

    print("\n" + "=" * 70)

    print("CHAMPIONSHIP STANDINGS")

    print("=" * 70)

    standings = []

    for version in VERSIONS:

        stats = get_statistics(records, version)

        standings.append((version, stats))

    standings.sort(
        key=lambda item: item[1]["points"],
        reverse=True
    )

    print(
        f"{'Engine':<12}"
        f"{'W':>5}"
        f"{'D':>5}"
        f"{'L':>5}"
        f"{'U':>5}"
        f"{'Points':>10}"
        f"{'Score %':>12}"
    )

    print("-" * 54)

    for version, stats in standings:

        print(
            f"{version:<12}"
            f"{stats['wins']:>5}"
            f"{stats['draws']:>5}"
            f"{stats['losses']:>5}"
            f"{stats['unfinished']:>5}"
            f"{stats['points']:>10.1f}"
            f"{stats['percentage']:>11.1f}%"
        )

    print("\nW = Wins")
    print("D = Draws")
    print("L = Losses")
    print("U = Unfinished")

    print("\nHEAD-TO-HEAD RESULTS")

    print("=" * 70)

    for first, second in combinations(VERSIONS, 2):

        pair_records = [
            record for record in records

            if {
                record["white"],
                record["black"]
            } == {first, second}
        ]

        stats = get_statistics(pair_records, first)

        print(f"\n{first} vs {second}")

        print("Wins:", stats["wins"])
        print("Draws:", stats["draws"])
        print("Losses:", stats["losses"])
        print("Unfinished:", stats["unfinished"])
        print("Points:", stats["points"])

    unfinished = sum(
        record["result"] == "*"
        for record in records
    )

    print("\nTotal games:", len(records))
    print("Unfinished games:", unfinished)

    leaders = [
        version for version, stats in standings

        if stats["points"] == standings[0][1]["points"]
    ]

    if unfinished:

        print(
            "Final champion not declared: "
            "some games are unfinished."
        )

    elif len(leaders) == 1:

        print("\nCHAMPION:", leaders[0])

    else:

        print("\nTIED LEADERS:", ", ".join(leaders))


# ----------------------------------------
# MAIN TOURNAMENT
# ----------------------------------------

def run_championship():

    smoke_test = "--smoke" in sys.argv

    max_plies = 4 if smoke_test else MAX_PLIES

    openings = (
        {"Starting position": []}
        if smoke_test else OPENINGS
    )

    pairs = list(combinations(VERSIONS, 2))

    total_games = len(pairs) * len(openings) * 2

    records = []

    game_number = 0

    results_folder = CHAMPIONSHIP_RESULTS

    results_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    prefix = "smoke" if smoke_test else "championship"

    pgn_path = results_folder / (
        f"{prefix}_{timestamp}.pgn"
    )

    print("COOKIE ENGINE CHAMPIONSHIP")

    print("=" * 70)

    print("Smoke test:", smoke_test)
    print("Scheduled games:", total_games)
    print("Time per move:", MOVE_TIME)
    print("PGN file:", pgn_path)

    with ExitStack() as stack:

        engines = {}

        for version, directory in VERSIONS.items():

            print("Launching:", version, flush=True)

            engine = chess.engine.SimpleEngine.popen_uci(
                [sys.executable, "uci.py"],
                cwd=directory,
                timeout=15
            )

            stack.callback(engine.close)
            stack.callback(engine.quit)

            engine.ping()

            engines[version] = engine

        with pgn_path.open(
            "x", encoding="utf-8"
        ) as pgn_file:

            for opening_index, (
                opening,
                opening_moves
            ) in enumerate(openings.items()):

                for first, second in pairs:

                    assignments = [
                        (first, second),
                        (second, first)
                    ]

                    if opening_index % 2:

                        assignments.reverse()

                    for white, black in assignments:

                        game_number += 1

                        print("\n" + "-" * 70)

                        print(
                            f"Game {game_number}/{total_games}",
                            flush=True
                        )

                        print("Opening:", opening)
                        print("White:", white)
                        print("Black:", black, flush=True)

                        game, result, reason, plies = play_game(
                            engines,
                            white,
                            black,
                            opening,
                            opening_moves,
                            game_number,
                            max_plies
                        )

                        print(game, file=pgn_file, end="\n\n")

                        pgn_file.flush()

                        records.append({
                            "white": white,
                            "black": black,
                            "result": result
                        })

                        print("Result:", result)
                        print("Engine-played plies:", plies)
                        print("Termination:", reason, flush=True)

    print_standings(records)

    print("\nPGN saved to:", pgn_path)

    print("\nALL SCHEDULED GAMES COMPLETED")


if __name__ == "__main__":

    run_championship()
