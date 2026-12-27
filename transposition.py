
from dataclasses import dataclass

EXACT = 0
LOWER_BOUND = 1
UPPER_BOUND = 2

MAX_ENTRIES = 100000


@dataclass
class TTEntry:
    depth: int
    score: float
    flag: int
    best_move: object


transposition_table = {}


def probe(key):
    return transposition_table.get(key)


def store(key, depth, score, flag, best_move):

    existing = probe(key)

    if existing is not None:
        if existing.depth > depth:
            return

    if len(transposition_table) >= MAX_ENTRIES:
        if key not in transposition_table:
            transposition_table.clear()

    transposition_table[key] = TTEntry(
        depth, score, flag, best_move
    )


def clear_table():
    transposition_table.clear()

def position_key(board):
    return board.fen().rsplit(" ", 1)[0]

def get_pv(board, best_move, depth):

    temp_board = board.copy()
    pv = []

    if best_move not in temp_board.legal_moves:
        return pv

    pv.append(best_move.uci())
    temp_board.push(best_move)

    for remaining in range(depth - 1, 0, -1):

        if temp_board.is_game_over():
            break

        entry = probe(position_key(temp_board))

        if entry is None:
            break

        if entry.depth != remaining or entry.flag != EXACT:
            break

        move = entry.best_move

        if move not in temp_board.legal_moves:
            break

        pv.append(move.uci())
        temp_board.push(move)

    return pv

