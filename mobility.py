
import chess


MOBILITY_WEIGHTS = {
    chess.KNIGHT: 4,
    chess.BISHOP: 3,
    chess.ROOK: 2,
    chess.QUEEN: 1
}


def mobility_score(board, color):

    score = 0

    friendly_pieces = board.occupied_co[color]

    for piece_type, weight in MOBILITY_WEIGHTS.items():

        for square in board.pieces(piece_type, color):

            attacks = board.attacks_mask(square)

            available_squares = attacks & ~friendly_pieces

            mobility = available_squares.bit_count()

            score += mobility * weight

    return score


RESTRICTION_WEIGHTS = {
    chess.KNIGHT: 12,
    chess.BISHOP: 10,
    chess.ROOK: 8
}


STARTING_FILES = {
    chess.KNIGHT: (1, 6),
    chess.BISHOP: (2, 5),
    chess.ROOK: (0, 7)
}


def restricted_piece_penalty(board, color):

    penalty = 0

    friendly_pieces = board.occupied_co[color]

    home_rank = 0 if color == chess.WHITE else 7

    for piece_type, weight in RESTRICTION_WEIGHTS.items():

        for square in board.pieces(piece_type, color):

            # Avoid penalizing pieces on starting squares
            if (
                chess.square_rank(square) == home_rank
                and chess.square_file(square)
                in STARTING_FILES[piece_type]
            ):
                continue

            attacks = board.attacks_mask(square)

            available_squares = attacks & ~friendly_pieces

            mobility = available_squares.bit_count()

            if mobility == 0:

                penalty += weight

            elif mobility == 1:

                penalty += weight // 2

    return penalty


def enemy_pawn_attack_mask(board, color):

    enemy_color = not color

    attack_mask = 0

    for square in board.pieces(chess.PAWN, enemy_color):

        attack_mask |= chess.BB_PAWN_ATTACKS[
            enemy_color
        ][square]

    return attack_mask

def safe_mobility_score(board, color):

    score = 0

    friendly_pieces = board.occupied_co[color]

    pawn_attacks = enemy_pawn_attack_mask(board, color)

    for piece_type, weight in MOBILITY_WEIGHTS.items():

        for square in board.pieces(piece_type, color):

            attacks = board.attacks_mask(square)

            safe_squares = (
                attacks
                & ~friendly_pieces
                & ~pawn_attacks
            )

            mobility = safe_squares.bit_count()

            score += mobility * weight

    return score

def total_mobility_score(board, color):

    score = 0

    friendly_pieces = board.occupied_co[color]

    pawn_attacks = enemy_pawn_attack_mask(board, color)

    home_rank = 0 if color == chess.WHITE else 7

    for piece_type, weight in MOBILITY_WEIGHTS.items():

        for square in board.pieces(piece_type, color):

            attacks = board.attacks_mask(square)

            available_squares = attacks & ~friendly_pieces

            safe_squares = available_squares & ~pawn_attacks

            # Safe mobility bonus
            score += safe_squares.bit_count() * weight

            # Restricted piece penalty
            if piece_type in RESTRICTION_WEIGHTS:

                if (
                    chess.square_rank(square) == home_rank
                    and chess.square_file(square)
                    in STARTING_FILES[piece_type]
                ):
                    continue

                mobility = available_squares.bit_count()

                penalty = RESTRICTION_WEIGHTS[piece_type]

                if mobility == 0:

                    score -= penalty

                elif mobility == 1:

                    score -= penalty // 2

    return score


MOBILITY_OPTIMIZED = True


def fast_enemy_pawn_attack_mask(board, color):

    enemy_color = not color

    pawns = (
        board.pawns
        & board.occupied_co[enemy_color]
    )

    if enemy_color == chess.WHITE:

        attacks = (
            ((pawns & ~chess.BB_FILE_A) << 7)
            | ((pawns & ~chess.BB_FILE_H) << 9)
        )

    else:

        attacks = (
            ((pawns & ~chess.BB_FILE_A) >> 9)
            | ((pawns & ~chess.BB_FILE_H) >> 7)
        )

    return attacks & chess.BB_ALL

MOBILITY_START_MASKS = {
    color: {
        piece_type: sum(
            chess.BB_SQUARES[
                chess.square(
                    file,
                    0 if color == chess.WHITE else 7
                )
            ]
            for file in files
        )
        for piece_type, files in STARTING_FILES.items()
    }
    for color in (chess.WHITE, chess.BLACK)
}


def optimized_mobility_score(board, color):

    friendly = board.occupied_co[color]

    mobile_pieces = (
        board.knights
        | board.bishops
        | board.rooks
        | board.queens
    ) & friendly

    # No mobility evaluation needed
    if not mobile_pieces:
        return 0

    pawn_attacks = fast_enemy_pawn_attack_mask(
        board, color
    )

    safe_mask = (
        chess.BB_ALL
        & ~friendly
        & ~pawn_attacks
    )

    starting_masks = MOBILITY_START_MASKS[color]

    score = 0

    for piece_type, weight in MOBILITY_WEIGHTS.items():

        pieces = board.pieces_mask(piece_type, color)

        penalty = RESTRICTION_WEIGHTS.get(piece_type, 0)

        starting_mask = starting_masks.get(piece_type, 0)

        for square in chess.scan_forward(pieces):

            attacks = board.attacks_mask(square)

            # Safe mobility bonus
            score += (
                attacks & safe_mask
            ).bit_count() * weight

            # Restricted piece penalty
            if penalty and not (
                starting_mask & chess.BB_SQUARES[square]
            ):

                available = (
                    attacks & ~friendly
                ).bit_count()

                if available == 0:

                    score -= penalty

                elif available == 1:

                    score -= penalty // 2

    return score


def mobility_difference(board):

    if MOBILITY_OPTIMIZED:

        return (
            optimized_mobility_score(board, chess.WHITE)
            - optimized_mobility_score(board, chess.BLACK)
        )

    return (
        total_mobility_score(board, chess.WHITE)
        - total_mobility_score(board, chess.BLACK)
    )
