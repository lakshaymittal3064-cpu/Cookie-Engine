
import chess


def pawn_shield_score(board, color):

    king_square = board.king(color)

    if king_square is None:
        return 0

    king_file = chess.square_file(king_square)
    king_rank = chess.square_rank(king_square)

    direction = 1 if color == chess.WHITE else -1

    score = 0

    for file_offset in [-1, 0, 1]:

        file = king_file + file_offset

        if not 0 <= file <= 7:
            continue

        for distance in [1, 2]:

            rank = king_rank + direction * distance

            if not 0 <= rank <= 7:
                continue

            square = chess.square(file, rank)

            piece = board.piece_at(square)

            if piece == chess.Piece(chess.PAWN, color):

                if distance == 1:
                    score += 10
                else:
                    score += 5

                break

    return score

def exposed_king_penalty(board, color):

    king_square = board.king(color)

    if king_square is None:
        return 0

    if not board.pieces(chess.QUEEN, not color):
        return 0

    king_file = chess.square_file(king_square)
    king_rank = chess.square_rank(king_square)

    if color == chess.BLACK:
        king_rank = 7 - king_rank

    penalty = 0

    # Central king penalty
    if king_file in [3, 4]:
        penalty += 10

    # Advanced king penalty
    penalty += min(king_rank * 10, 30)

    return penalty

def king_open_file_penalty(board, color):

    king_square = board.king(color)

    if king_square is None:
        return 0

    enemy_color = not color

    enemy_heavy_pieces = (
        board.pieces(chess.ROOK, enemy_color)
        | board.pieces(chess.QUEEN, enemy_color)
    )

    if not enemy_heavy_pieces:
        return 0

    king_file = chess.square_file(king_square)

    friendly_pawns = board.pieces(chess.PAWN, color)
    enemy_pawns = board.pieces(chess.PAWN, enemy_color)

    penalty = 0

    for offset in [-1, 0, 1]:

        file = king_file + offset

        if not 0 <= file <= 7:
            continue

        file_mask = chess.BB_FILES[file]

        has_friendly_pawn = bool(
            friendly_pawns & file_mask
        )

        has_enemy_pawn = bool(
            enemy_pawns & file_mask
        )

        if not has_friendly_pawn:

            if has_enemy_pawn:
                penalty += 10

            else:
                penalty += 20

    return penalty

def king_attack_penalty(board, color):

    king_square = board.king(color)

    if king_square is None:
        return 0

    enemy_color = not color

    king_zone = (
        chess.BB_KING_ATTACKS[king_square]
        | chess.BB_SQUARES[king_square]
    )

    attack_weights = {
        chess.PAWN: 2,
        chess.KNIGHT: 4,
        chess.BISHOP: 4,
        chess.ROOK: 6,
        chess.QUEEN: 10
    }

    penalty = 0

    for piece_type, weight in attack_weights.items():

        for square in board.pieces(piece_type, enemy_color):

            attacked_squares = board.attacks_mask(square)

            zone_attacks = (
                attacked_squares & king_zone
            ).bit_count()

            penalty += zone_attacks * weight

    return penalty

def king_safety_phase(board, color):

    enemy_color = not color

    phase = (
        len(board.pieces(chess.KNIGHT, enemy_color))
        + len(board.pieces(chess.BISHOP, enemy_color))
        + 2 * len(board.pieces(chess.ROOK, enemy_color))
        + 4 * len(board.pieces(chess.QUEEN, enemy_color))
    )

    return min(phase, 8)

def king_safety_score(board, color):

    phase = king_safety_phase(board, color)

    if phase == 0:
        return 0

    shield = pawn_shield_score(board, color)

    exposure = exposed_king_penalty(board, color)

    open_files = king_open_file_penalty(board, color)

    attacks = king_attack_penalty(board, color)

    score = (
        shield
        - exposure
        - open_files
        - attacks
    )

    return round(score * phase / 8)


KING_SAFETY_OPTIMIZED = True


KING_FILE_MASKS = [
    tuple(
        chess.BB_FILES[f]
        for f in range(max(0, file - 1), min(8, file + 2))
    )
    for file in range(8)
]


def build_king_shield_masks():

    masks = {
        chess.WHITE: [],
        chess.BLACK: []
    }

    for color in [chess.WHITE, chess.BLACK]:

        direction = 1 if color == chess.WHITE else -1

        for square in chess.SQUARES:

            king_file = chess.square_file(square)
            king_rank = chess.square_rank(square)

            pairs = []

            for file in range(
                max(0, king_file - 1),
                min(8, king_file + 2)
            ):

                near_rank = king_rank + direction
                far_rank = king_rank + 2 * direction

                near_mask = 0
                far_mask = 0

                if 0 <= near_rank <= 7:

                    near_mask = chess.BB_SQUARES[
                        chess.square(file, near_rank)
                    ]

                if 0 <= far_rank <= 7:

                    far_mask = chess.BB_SQUARES[
                        chess.square(file, far_rank)
                    ]

                pairs.append((near_mask, far_mask))

            masks[color].append(tuple(pairs))

    return masks


KING_SHIELD_MASKS = build_king_shield_masks()

def optimized_king_safety_score(board, color):

    king_square = board.king(color)

    if king_square is None:
        return 0

    enemy = board.occupied_co[not color]

    friendly_pawns = (
        board.pawns & board.occupied_co[color]
    )

    enemy_pawns = board.pawns & enemy
    enemy_knights = board.knights & enemy
    enemy_bishops = board.bishops & enemy
    enemy_rooks = board.rooks & enemy
    enemy_queens = board.queens & enemy

    # Game phase
    phase = min(
        8,
        enemy_knights.bit_count()
        + enemy_bishops.bit_count()
        + 2 * enemy_rooks.bit_count()
        + 4 * enemy_queens.bit_count()
    )

    if phase == 0:
        return 0

    score = 0

    king_file = chess.square_file(king_square)
    king_rank = chess.square_rank(king_square)

    # Pawn shield bonus
    for near_mask, far_mask in KING_SHIELD_MASKS[color][king_square]:

        if friendly_pawns & near_mask:

            score += 10

        elif friendly_pawns & far_mask:

            score += 5

    # Exposed king penalty
    if enemy_queens:

        if king_file in (3, 4):
            score -= 10

        relative_rank = (
            king_rank if color == chess.WHITE
            else 7 - king_rank
        )

        score -= min(relative_rank * 10, 30)

    # Open and semi-open file penalties
    if enemy_rooks | enemy_queens:

        for file_mask in KING_FILE_MASKS[king_file]:

            if not (friendly_pawns & file_mask):

                if enemy_pawns & file_mask:

                    score -= 10

                else:

                    score -= 20

    # Enemy attacks around the king
    king_zone = (
        chess.BB_KING_ATTACKS[king_square]
        | chess.BB_SQUARES[king_square]
    )

    attacking_pieces = (
        (enemy_pawns, 2),
        (enemy_knights, 4),
        (enemy_bishops, 4),
        (enemy_rooks, 6),
        (enemy_queens, 10)
    )

    for pieces, weight in attacking_pieces:

        for square in chess.scan_forward(pieces):

            attacks = board.attacks_mask(square)

            score -= (
                attacks & king_zone
            ).bit_count() * weight

    # Apply existing game phase adjustment
    return round(score * phase / 8)


def king_safety_difference(board):

    if KING_SAFETY_OPTIMIZED:

        return (
            optimized_king_safety_score(board, chess.WHITE)
            - optimized_king_safety_score(board, chess.BLACK)
        )

    return (
        king_safety_score(board, chess.WHITE)
        - king_safety_score(board, chess.BLACK)
    )
