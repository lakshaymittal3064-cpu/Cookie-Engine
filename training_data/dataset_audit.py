
import chess
import json
import hashlib
import sqlite3
import argparse
import statistics

from pathlib import Path
from collections import Counter
from contextlib import closing
from itertools import combinations

from training_data.storage_config import (
    RESULTS_ROOT
)

from training_data.schema import (
    SCHEMA_VERSION,
    TEACHER_VERSION
)

from training_data.position_generator import (
    position_key
)

from training_data.dataset_validator import (
    load_held_out_keys
)


DEFAULT_REPORT = (
    RESULTS_ROOT
    / "generation_runs"
    / "scale_10k"
    / "completed.json"
)


def checksum(path):

    with path.open("rb") as file:

        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def load_samples(path):

    records = {}

    with path.open(
        encoding="utf-8"
    ) as file:

        for line in file:

            if not line.strip():

                continue

            sample = json.loads(line)

            record = (
                sample["game_id"],
                sample["ply"]
            )

            if record in records:

                raise RuntimeError(
                    "Duplicate sample record"
                )

            records[record] = sample

    return records


def audit_samples(samples):

    keys = set()

    held_out = load_held_out_keys()

    for sample in samples.values():

        assert (
            sample["schema_version"]
            == SCHEMA_VERSION
        )

        assert (
            sample["teacher_version"]
            == TEACHER_VERSION
        )

        board = chess.Board(
            sample["fen"]
        )

        assert board.is_valid()

        move = chess.Move.from_uci(
            sample["best_move"]
        )

        assert move in board.legal_moves

        expected_colour = (
            "white"
            if board.turn
            else "black"
        )

        assert (
            sample["side_to_move"]
            == expected_colour
        )

        assert sample["ply"] == board.ply()

        assert sample["depth"] >= 2

        assert type(sample["score_cp"]) is int

        assert abs(sample["score_cp"]) < 90000

        key = position_key(board)

        assert key not in keys

        assert key not in held_out

        keys.add(key)

    return keys


def print_statistics(name, samples):

    records = list(samples.values())

    count = len(records)

    depths = Counter(
        s["depth"] for s in records
    )

    colours = Counter(
        s["side_to_move"] for s in records
    )

    scores = [
        s["score_cp"] for s in records
    ]

    games = {
        s["game_id"] for s in records
    }

    print("\n" + "=" * 60)

    print(name.upper())

    print("=" * 60)

    print("Samples:", count)

    print("Source games:", len(games))

    print("White:", colours["white"])

    print("Black:", colours["black"])

    print(
        "Average depth:",
        round(
            statistics.mean(
                s["depth"] for s in records
            ),
            2
        )
    )

    print(
        "Median depth:",
        statistics.median(
            s["depth"] for s in records
        )
    )

    print("\nDEPTH DISTRIBUTION")

    for depth, amount in sorted(depths.items()):

        percentage = (
            amount / count * 100
        )

        print(
            f"Depth {depth}: "
            f"{amount} ({percentage:.2f}%)"
        )

    print("\nQUALITY STATISTICS")

    for threshold in [3, 4, 5, 6]:

        amount = sum(

            value

            for depth, value in depths.items()

            if depth >= threshold

        )

        print(
            f"Depth {threshold}+: "
            f"{amount} "
            f"({amount / count * 100:.2f}%)"
        )

    print("\nEVALUATION STATISTICS")

    print("Minimum score:", min(scores))

    print("Maximum score:", max(scores))

    print(
        "Average score:",
        round(statistics.mean(scores), 2)
    )

    print(
        "Median score:",
        statistics.median(scores)
    )

    print(
        "Score standard deviation:",
        round(statistics.pstdev(scores), 2)
    )

    print("\nEVALUATION DISTRIBUTION")

    ranges = {

        "Strongly losing (below -500)": sum(
            s < -500 for s in scores
        ),

        "Losing (-500 to -101)": sum(
            -500 <= s <= -101 for s in scores
        ),

        "Balanced (-100 to +100)": sum(
            -100 <= s <= 100 for s in scores
        ),

        "Winning (+101 to +500)": sum(
            101 <= s <= 500 for s in scores
        ),

        "Strongly winning (above +500)": sum(
            s > 500 for s in scores
        )

    }

    for name, amount in ranges.items():

        print(
            f"{name}: "
            f"{amount} "
            f"({amount / count * 100:.2f}%)"
        )


def run_audit(report_path):

    print("=" * 60)

    print("COOKIE ENGINE FINAL DATASET AUDIT")

    print("=" * 60)

    report = load_json(report_path)

    manifest_path = Path(
        report["manifest"]
    )

    manifest = load_json(manifest_path)

    dataset_path = Path(
        report["validated_dataset"]
    )

    assert checksum(dataset_path) == (
        manifest["source_sha256"]
    )

    print("Source dataset checksum: PASSED")

    samples = load_samples(dataset_path)

    assert len(samples) == (
        report["validated_samples"]
    )

    assert len(samples) == (
        manifest["total_samples"]
    )

    all_keys = audit_samples(samples)

    print("Sample structure verification: PASSED")

    print("Legal move verification: PASSED")

    print("Unique position verification: PASSED")

    print("Held-out protection: PASSED")

    database_path = Path(
        report["database"]
    )

    database_uri = (
        database_path.resolve().as_uri()
        + "?mode=ro"
    )

    with closing(
        sqlite3.connect(
            database_uri,
            uri=True
        )
    ) as connection:

        integrity = connection.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0]

        assert integrity == "ok"

        raw_count = connection.execute(
            "SELECT COUNT(*) FROM samples"
        ).fetchone()[0]

        assert raw_count == (
            report["total_raw_labels"]
        )

    print("SQLite integrity: PASSED")

    print("Raw sample count:", raw_count)

    print_statistics(
        "Complete validated dataset",
        samples
    )

    split_records = {}

    split_games = {}

    split_keys = {}

    reconstructed = {}

    for name in [
        "train",
        "validation",
        "test"
    ]:

        details = manifest["splits"][name]

        path = (
            manifest_path.parent
            / details["file"]
        )

        assert checksum(path) == (
            details["sha256"]
        )

        subset = load_samples(path)

        assert len(subset) == (
            details["samples"]
        )

        split_records[name] = subset

        split_keys[name] = audit_samples(
            subset
        )

        split_games[name] = {

            sample["game_id"]

            for sample in subset.values()

        }

        assert split_games[name] == (
            set(details["game_ids"])
        )

        assert len(split_games[name]) == (
            details["games"]
        )

        reconstructed.update(subset)

        print_statistics(name, subset)

        print("File checksum: PASSED")

    for first, second in combinations(
        split_records, 2
    ):

        assert not (
            split_games[first]
            & split_games[second]
        )

        assert not (
            split_keys[first]
            & split_keys[second]
        )

    assert reconstructed == samples

    assert set().union(
        *split_keys.values()
    ) == all_keys

    print("\n" + "=" * 60)

    print("FINAL AUDIT RESULTS")

    print("=" * 60)

    print("Database integrity: PASSED")

    print("Dataset checksums: PASSED")

    print("Sample preservation: PASSED")

    print("Game leakage: NONE")

    print("Position key leakage: NONE")

    print("Held-out protection: PASSED")

    print("Total raw samples:", raw_count)

    print("Validated samples:", len(samples))

    print(
        "Records removed:",
        raw_count - len(samples)
    )

    print("Original files: UNCHANGED")

    print("\nALL FINAL DATASET AUDITS PASSED")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT
    )

    args = parser.parse_args()

    run_audit(args.report)
