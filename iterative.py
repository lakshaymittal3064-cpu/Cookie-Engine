
from search import find_best_move
from transposition import clear_table, get_pv
from search_timer import create_search_control, SearchTimeout
from search_stats import reset_stats, get_stats
from killer_moves import clear_killers
from history_moves import clear_history




def iterative_deepening(board, max_depth=4,
                        verbose=False, time_limit=None,
                        stop_event=None, uci_info=False):

    clear_table()
    clear_killers()
    clear_history()
    reset_stats()

    if board.is_game_over():
        return None
    deadline = create_search_control(time_limit, stop_event)

    best_move = None
    previous_score = None
    aspiration_margin = 50

    for depth in range(1, max_depth + 1):

        
        try:

            if (
                depth >= 3
                and previous_score is not None
                and abs(previous_score) < 90000
            ):

                alpha = previous_score - aspiration_margin
                beta = previous_score + aspiration_margin

                move, score = find_best_move(
                    board,
                    depth,
                    clear_memory=False,
                    preferred_move=best_move,
                    deadline=deadline,
                    return_score=True,
                    alpha=alpha,
                    beta=beta
                )

                if score <= alpha or score >= beta:

                    move, score = find_best_move(
                        board,
                        depth,
                        clear_memory=False,
                        preferred_move=move,
                        deadline=deadline,
                        return_score=True
                    )

            else:

                move, score = find_best_move(
                    board,
                    depth,
                    clear_memory=False,
                    preferred_move=best_move,
                    deadline=deadline,
                    return_score=True
                )



            

        except SearchTimeout:
            if verbose:
                print("Time limit reached.")
            break

        if move is None:
            break

        best_move = move
        previous_score = score

        if verbose:
            print(f"Depth {depth}: {best_move}")

        
       
        if uci_info:
            stats = get_stats()

            pv = " ".join(get_pv(board, best_move, depth))

            score_info = ""

            if score is not None and abs(score) < 90000:
                score_info = f"score cp {int(score)} "

            print(
                f"info depth {depth} "
                f"{score_info}"
                f"nodes {stats['nodes']} "
                f"nps {stats['nps']} "
                f"time {int(stats['time'] * 1000)} "
                f"pv {pv}",
                flush=True
            )




    if best_move is None:
        best_move = next(iter(board.legal_moves), None)

    return best_move
