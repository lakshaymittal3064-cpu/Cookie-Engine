
import chess
import json


SCHEMA_VERSION = 1

TEACHER_VERSION = "v0.11.1"


def create_training_sample(
    board,
    score_cp,
    depth,
    best_move,
    game_id
):

    # Validate chess position

    if not board.is_valid():

        raise ValueError(
            "Invalid chess position"
        )

    if board.is_game_over(claim_draw=True):

        raise ValueError(
            "Terminal position is not supported"
        )

    # Validate evaluation

    if type(score_cp) is not int:

        raise ValueError(
            "Evaluation must be an integer"
        )

    # Reject mate-like scores

    if abs(score_cp) >= 90000:

        raise ValueError(
            "Mate score is not supported"
        )

    # Validate search depth

    if type(depth) is not int or depth < 1:

        raise ValueError(
            "Invalid search depth"
        )

    # Validate best move

    if best_move not in board.legal_moves:

        raise ValueError(
            "Illegal best move"
        )

    # Validate game identifier

    if not isinstance(game_id, str) or not game_id.strip():

        raise ValueError(
            "Invalid game ID"
        )

    # Construct training sample

    sample = {

        "schema_version": SCHEMA_VERSION,

        "teacher_version": TEACHER_VERSION,

        "fen": board.fen(),

        "side_to_move": (
            "white"
            if board.turn == chess.WHITE
            else "black"
        ),

        "score_cp": score_cp,

        "depth": depth,

        "best_move": best_move.uci(),

        "game_id": game_id,

        "ply": board.ply()

    }

    return sample


def sample_to_json(sample):

    return json.dumps(
        sample,
        separators=(",", ":"),
        allow_nan=False
    )


def main():

    board = chess.Board()

    # Synthetic values for testing only

    sample = create_training_sample(
        board=board,
        score_cp=25,
        depth=4,
        best_move=chess.Move.from_uci("g1f3"),
        game_id="test_game_001"
    )

    print("=" * 60)

    print("COOKIE ENGINE TRAINING SAMPLE")

    print("=" * 60)

    print(json.dumps(sample, indent=4))

    print("\nJSONL FORMAT:")

    print(sample_to_json(sample))

    print("\nDATASET SCHEMA TEST PASSED")


if __name__ == "__main__":

    main()
