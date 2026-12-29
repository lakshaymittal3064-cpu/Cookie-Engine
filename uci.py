
import threading
import chess
from iterative import iterative_deepening
from time_management import allocate_time
from cookie_version import ENGINE_NAME, VERSION_TAG




def search_worker(board, max_depth, time_limit, stop_event):


    best_move = iterative_deepening(
        board,
        max_depth=max_depth,
        verbose=False,
        time_limit=time_limit,
                stop_event=stop_event,
        uci_info=True
    )

    if best_move is not None:
        print("bestmove", best_move.uci(), flush=True)
    else:
        print("bestmove 0000", flush=True)

def uci_loop():

    board = chess.Board()
    search_thread = None
    stop_event = None

    def stop_search():
        if search_thread is not None:
            if search_thread.is_alive():
                stop_event.set()
                search_thread.join()

    while True:

        try:
            command = input().strip()
        except EOFError:
            stop_search()
            break

        if command == "uci":
            print(f"id name {ENGINE_NAME} {VERSION_TAG}")
            print("id author Cookie Engine Contributors")
            print("uciok", flush=True)

        elif command == "isready":
            print("readyok", flush=True)

        elif command == "ucinewgame":
            stop_search()
            board.reset()

        elif command.startswith("position"):

            stop_search()

            parts = command.split()

            if parts[1] == "startpos":
                board.reset()

            elif parts[1] == "fen":
                fen = " ".join(parts[2:8])
                board.set_fen(fen)

            if "moves" in parts:
                moves_index = parts.index("moves") + 1

                for move in parts[moves_index:]:
                    board.push_uci(move)
        elif command == "d":
            print(board, flush=True)

        elif command == "go" or command.startswith("go "):

            parts = command.split()

            max_depth = 64
            time_limit = 5.0

            if "depth" in parts:
                index = parts.index("depth") + 1
                max_depth = int(parts[index])
                time_limit = None

            if "movetime" in parts:
                index = parts.index("movetime") + 1
                time_limit = int(parts[index]) / 1000

            elif "wtime" in parts or "btime" in parts:

                clock = "wtime" if board.turn == chess.WHITE else "btime"
                inc = "winc" if board.turn == chess.WHITE else "binc"

                remaining_ms = 0
                increment_ms = 0
                moves_to_go = 30

                if clock in parts:
                    remaining_ms = int(parts[parts.index(clock) + 1])

                if inc in parts:
                    increment_ms = int(parts[parts.index(inc) + 1])

                if "movestogo" in parts:
                    moves_to_go = int(parts[parts.index("movestogo") + 1])

                if clock in parts:
                    time_limit = allocate_time(
                        remaining_ms,
                        increment_ms,
                        moves_to_go
                    )

                    print(
                        f"info string Allocated time: {time_limit:.3f} seconds",
                        flush=True
                    )


            
            stop_search()

            stop_event = threading.Event()

            search_thread = threading.Thread(
                target=search_worker,
                args=(
                    board.copy(),
                    max_depth,
                    time_limit,
                    stop_event
                )
            )

            search_thread.start()




       
        elif command == "stop":
            stop_search()

        elif command == "quit":
            stop_search()
            break



if __name__ == "__main__":

    import os
    import sys

    if "COOKIE_MANAGED_INSTALLATION_ROOT" in os.environ:

        from cookie_activity import (
            hold_managed_engine_session
        )

        from cookie_installation import InstallationError
        from cookie_version import VERSION_TAG

        try:

            hold_managed_engine_session(VERSION_TAG)

        except (InstallationError, OSError) as exc:

            print(
                f"Cookie Engine: {exc}",
                file=sys.stderr,
                flush=True
            )

            raise SystemExit(1)

    uci_loop()
