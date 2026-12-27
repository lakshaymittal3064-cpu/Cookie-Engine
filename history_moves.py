
history_scores = {}


def clear_history():

    history_scores.clear()


def record_history(color, move, depth):

    key = (color, move)

    bonus = depth * depth

    history_scores[key] = (
        history_scores.get(key, 0) + bonus
    )


def get_history_score(color, move):

    return history_scores.get((color, move), 0)


def order_by_history(board, moves):

    tactical_moves = []
    quiet_moves = []

    for move in moves:

        if board.is_capture(move) or move.promotion:
            tactical_moves.append(move)

        else:
            quiet_moves.append(move)

    quiet_moves.sort(
        key=lambda move: get_history_score(
            board.turn, move
        ),
        reverse=True
    )

    return tactical_moves + quiet_moves
