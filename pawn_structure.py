
import chess


DOUBLED_PAWN_PENALTY = 10


def doubled_pawn_penalty(board, color):

    penalty = 0

    pawns = (
        board.pawns
        & board.occupied_co[color]
    )

    for file in range(8):

        file_pawns = pawns & chess.BB_FILES[file]

        pawn_count = file_pawns.bit_count()

        if pawn_count > 1:

            penalty += (
                pawn_count - 1
            ) * DOUBLED_PAWN_PENALTY

    return penalty


ISOLATED_PAWN_PENALTY = 15


def isolated_pawn_penalty(board, color):

    penalty = 0

    pawns = (
        board.pawns
        & board.occupied_co[color]
    )

    for file in range(8):

        file_pawns = pawns & chess.BB_FILES[file]

        if not file_pawns:
            continue

        adjacent_files = 0

        # Check the file to the left
        if file > 0:

            adjacent_files |= chess.BB_FILES[file - 1]

        # Check the file to the right
        if file < 7:

            adjacent_files |= chess.BB_FILES[file + 1]

        # Check whether friendly adjacent pawns exist
        if not (pawns & adjacent_files):

            pawn_count = file_pawns.bit_count()

            penalty += (
                pawn_count * ISOLATED_PAWN_PENALTY
            )

    return penalty


PASSED_PAWN_BONUSES = (
    0, 10, 15, 25, 40, 60, 80, 0
)


def build_passed_pawn_masks():

    masks = {
        chess.WHITE: [0] * 64,
        chess.BLACK: [0] * 64
    }

    for color in [chess.WHITE, chess.BLACK]:

        for square in chess.SQUARES:

            file = chess.square_file(square)
            rank = chess.square_rank(square)

            file_mask = chess.BB_FILES[file]

            if file > 0:
                file_mask |= chess.BB_FILES[file - 1]

            if file < 7:
                file_mask |= chess.BB_FILES[file + 1]

            if color == chess.WHITE:
                forward_ranks = range(rank + 1, 8)

            else:
                forward_ranks = range(0, rank)

            forward_mask = 0

            for r in forward_ranks:

                forward_mask |= chess.BB_RANKS[r]

            masks[color][square] = (
                file_mask & forward_mask
            )

    return masks


PASSED_PAWN_MASKS = build_passed_pawn_masks()

def passed_pawn_bonus(board, color):

    bonus = 0

    friendly_pawns = (
        board.pawns
        & board.occupied_co[color]
    )

    enemy_pawns = (
        board.pawns
        & board.occupied_co[not color]
    )

    for square in chess.scan_forward(friendly_pawns):

        passed_mask = PASSED_PAWN_MASKS[color][square]

        if not (enemy_pawns & passed_mask):

            rank = chess.square_rank(square)

            if color == chess.BLACK:

                rank = 7 - rank

            bonus += PASSED_PAWN_BONUSES[rank]

    return bonus


CONNECTED_PAWN_BONUS = 5


CONNECTED_PAWN_MASKS = [
    chess.BB_KING_ATTACKS[square]
    & ~chess.BB_FILES[chess.square_file(square)]

    for square in chess.SQUARES
]


def connected_pawn_bonus(board, color):

    bonus = 0

    friendly_pawns = (
        board.pawns
        & board.occupied_co[color]
    )

    for square in chess.scan_forward(friendly_pawns):

        connected_mask = CONNECTED_PAWN_MASKS[square]

        if friendly_pawns & connected_mask:

            bonus += CONNECTED_PAWN_BONUS

    return bonus


def total_pawn_structure_score(board, color):

    score = 0

    friendly_pawns = (
        board.pawns
        & board.occupied_co[color]
    )

    enemy_pawns = (
        board.pawns
        & board.occupied_co[not color]
    )

    if not friendly_pawns:
        return 0

    # Doubled and isolated pawns
    for file in range(8):

        file_pawns = friendly_pawns & chess.BB_FILES[file]

        if not file_pawns:
            continue

        pawn_count = file_pawns.bit_count()

        # Doubled pawn penalty
        if pawn_count > 1:

            score -= (
                pawn_count - 1
            ) * DOUBLED_PAWN_PENALTY

        # Isolated pawn penalty
        adjacent_files = 0

        if file > 0:
            adjacent_files |= chess.BB_FILES[file - 1]

        if file < 7:
            adjacent_files |= chess.BB_FILES[file + 1]

        if not (friendly_pawns & adjacent_files):

            score -= (
                pawn_count * ISOLATED_PAWN_PENALTY
            )

    # Passed and connected pawns
    for square in chess.scan_forward(friendly_pawns):

        # Passed pawn bonus
        if not (
            enemy_pawns & PASSED_PAWN_MASKS[color][square]
        ):

            rank = chess.square_rank(square)

            if color == chess.BLACK:
                rank = 7 - rank

            score += PASSED_PAWN_BONUSES[rank]

        # Connected pawn bonus
        if friendly_pawns & CONNECTED_PAWN_MASKS[square]:

            score += CONNECTED_PAWN_BONUS

    return score


PAWN_CACHE_ENABLED = True

PAWN_CACHE_MAX_ENTRIES = 32768

pawn_cache = {}

pawn_cache_hits = 0
pawn_cache_misses = 0


def clear_pawn_cache():

    global pawn_cache_hits
    global pawn_cache_misses

    pawn_cache.clear()

    pawn_cache_hits = 0
    pawn_cache_misses = 0


def get_pawn_cache_stats():

    total = pawn_cache_hits + pawn_cache_misses

    hit_rate = (
        pawn_cache_hits / total * 100
        if total else 0
    )

    return {
        "entries": len(pawn_cache),
        "hits": pawn_cache_hits,
        "misses": pawn_cache_misses,
        "hit_rate": round(hit_rate, 2)
    }

def pawn_structure_difference(board):

    global pawn_cache_hits
    global pawn_cache_misses

    if not PAWN_CACHE_ENABLED:

        return (
            total_pawn_structure_score(board, chess.WHITE)
            - total_pawn_structure_score(board, chess.BLACK)
        )

    white_pawns = (
        board.pawns
        & board.occupied_co[chess.WHITE]
    )

    black_pawns = (
        board.pawns
        & board.occupied_co[chess.BLACK]
    )

    key = (white_pawns, black_pawns)

    cached_score = pawn_cache.get(key)

    if cached_score is not None:

        pawn_cache_hits += 1

        return cached_score

    pawn_cache_misses += 1

    score = (
        total_pawn_structure_score(board, chess.WHITE)
        - total_pawn_structure_score(board, chess.BLACK)
    )

    if len(pawn_cache) >= PAWN_CACHE_MAX_ENTRIES:

        pawn_cache.clear()

    pawn_cache[key] = score

    return score
