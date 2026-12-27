
import chess
import json
import random
import argparse
import hashlib
import time

from pathlib import Path
from datetime import datetime
from collections import defaultdict, Counter
from itertools import combinations

from training_data.schema import (
    sample_to_json,
    SCHEMA_VERSION,
    TEACHER_VERSION
)

from training_data.position_generator import (
    position_key
)

from training_data.dataset_validator import (
    load_held_out_keys
)


ENGINE_DIRECTORY = Path(
    __file__
).resolve().parents[1]


from training_data.storage_config import RESULTS_ROOT


RESULTS_DIRECTORY = RESULTS_ROOT


DEFAULT_DATASET = (
    RESULTS_DIRECTORY
    / "validated_data"
    / "validated_20261226_225903_579958.jsonl"
)


SPLIT_DIRECTORY = (
    RESULTS_DIRECTORY
    / "dataset_splits"
)


DEFAULT_SEED = 42


def file_checksum(path):

    with path.open("rb") as file:

        return hashlib.file_digest(
            file,
            "sha256"
        ).hexdigest()


def load_dataset(dataset_path):

    samples = []

    with dataset_path.open(
        encoding="utf-8"
    ) as input_file:

        for line in input_file:

            if line.strip():

                samples.append(
                    json.loads(line)
                )

    if not samples:

        raise RuntimeError(
            "Dataset is empty"
        )

    return samples


def sample_position_key(sample):

    return position_key(
        chess.Board(sample["fen"])
    )


def validate_input(samples):

    seen_positions = set()

    seen_records = set()

    held_out = load_held_out_keys()

    for sample in samples:

        if sample["schema_version"] != SCHEMA_VERSION:

            raise RuntimeError(
                "Incorrect schema version"
            )

        if sample["teacher_version"] != TEACHER_VERSION:

            raise RuntimeError(
                "Incorrect teacher version"
            )

        record = (
            sample["game_id"],
            sample["ply"]
        )

        if record in seen_records:

            raise RuntimeError(
                "Duplicate game record"
            )

        seen_records.add(record)

        key = sample_position_key(sample)

        if key in seen_positions:

            raise RuntimeError(
                "Duplicate position in input dataset"
            )

        if key in held_out:

            raise RuntimeError(
                "Protected position found in dataset"
            )

        seen_positions.add(key)


def split_by_game(samples, seed):

    grouped = defaultdict(list)

    for sample in samples:

        grouped[
            sample["game_id"]
        ].append(sample)

    game_ids = sorted(grouped)

    total_games = len(game_ids)

    if total_games < 3:

        raise RuntimeError(
            "At least three source games are required"
        )

    rng = random.Random(seed)

    rng.shuffle(game_ids)

    validation_count = max(
        1,
        round(total_games * 0.10)
    )

    test_count = max(
        1,
        round(total_games * 0.10)
    )

    training_count = (
        total_games
        - validation_count
        - test_count
    )

    assignments = {

        "train": game_ids[
            :training_count
        ],

        "validation": game_ids[
            training_count:
            training_count + validation_count
        ],

        "test": game_ids[
            training_count + validation_count:
        ]

    }

    splits = {}

    for name, ids in assignments.items():

        splits[name] = [
            sample
            for game_id in ids
            for sample in grouped[game_id]
        ]

        splits[name].sort(
            key=lambda sample: (
                sample["game_id"],
                sample["ply"]
            )
        )

    return splits, assignments


def verify_splits(samples, splits):

    game_sets = {}

    position_sets = {}

    held_out = load_held_out_keys()

    all_records = []

    for name, subset in splits.items():

        if not subset:

            raise RuntimeError(
                f"Empty dataset split: {name}"
            )

        game_sets[name] = {
            sample["game_id"]
            for sample in subset
        }

        position_sets[name] = {
            sample_position_key(sample)
            for sample in subset
        }

        if len(position_sets[name]) != len(subset):

            raise RuntimeError(
                f"Duplicate positions inside {name}"
            )

        if position_sets[name] & held_out:

            raise RuntimeError(
                f"Held-out position found in {name}"
            )

        all_records.extend(subset)

    # Check for overlapping source games
    # and identical chess positions.

    for first, second in combinations(
        splits,
        2
    ):

        if game_sets[first] & game_sets[second]:

            raise RuntimeError(
                f"Game leakage: {first} and {second}"
            )

        if position_sets[first] & position_sets[second]:

            raise RuntimeError(
                f"Position leakage: {first} and {second}"
            )

    # Verify that every original sample
    # appears exactly once and is unchanged.

    def record_key(sample):

        return (
            sample["game_id"],
            sample["ply"]
        )

    if sorted(
        all_records,
        key=record_key
    ) != sorted(
        samples,
        key=record_key
    ):

        raise RuntimeError(
            "Dataset preservation check failed"
        )


def print_split_statistics(name, samples, total):

    games = {
        sample["game_id"]
        for sample in samples
    }

    colours = Counter(
        sample["side_to_move"]
        for sample in samples
    )

    average_depth = sum(
        sample["depth"]
        for sample in samples
    ) / len(samples)

    average_score = sum(
        sample["score_cp"]
        for sample in samples
    ) / len(samples)

    print("\n" + name.upper())

    print("Games:", len(games))

    print("Samples:", len(samples))

    print(
        "Percentage:",
        round(len(samples) / total * 100, 2),
        "%"
    )

    print("White:", colours["white"])

    print("Black:", colours["black"])

    print(
        "Average depth:",
        round(average_depth, 2)
    )

    print(
        "Average score:",
        round(average_score, 2)
    )

    print(
        "Minimum score:",
        min(s["score_cp"] for s in samples)
    )

    print(
        "Maximum score:",
        max(s["score_cp"] for s in samples)
    )


def run_split(dataset_path, seed):

    start_time = time.perf_counter()

    if not dataset_path.is_file():

        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    print("=" * 60)

    print("COOKIE ENGINE DATASET SPLITTER")

    print("=" * 60)

    samples = load_dataset(dataset_path)

    validate_input(samples)

    print("Source dataset:", dataset_path)

    print("Total samples:", len(samples))

    print("Random seed:", seed)

    splits, assignments = split_by_game(
        samples,
        seed
    )

    verify_splits(
        samples,
        splits
    )

    # Test reproducibility.

    repeated_splits, repeated_assignments = (
        split_by_game(
            samples,
            seed
        )
    )

    if (
        splits != repeated_splits
        or assignments != repeated_assignments
    ):

        raise RuntimeError(
            "Reproducibility test failed"
        )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_directory = (
        SPLIT_DIRECTORY
        / f"split_{timestamp}"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=False
    )

    manifest = {

        "schema_version": SCHEMA_VERSION,

        "teacher_version": TEACHER_VERSION,

        "random_seed": seed,

        "split_method": "source_game",

        "source_dataset": str(
            dataset_path.resolve()
        ),

        "source_sha256": file_checksum(
            dataset_path
        ),

        "total_samples": len(samples),

        "splits": {}

    }

    for name, subset in splits.items():

        output_path = (
            output_directory
            / f"{name}.jsonl"
        )

        with output_path.open(
            "x",
            encoding="utf-8"
        ) as output_file:

            for sample in subset:

                output_file.write(
                    sample_to_json(sample)
                    + "\n"
                )

        manifest["splits"][name] = {

            "file": output_path.name,

            "samples": len(subset),

            "games": len(assignments[name]),

            "game_ids": assignments[name],

            "sha256": file_checksum(
                output_path
            )

        }

        print_split_statistics(
            name,
            subset,
            len(samples)
        )

    # Read the saved files again.

    saved_splits = {

        name: load_dataset(
            output_directory / f"{name}.jsonl"
        )

        for name in splits

    }

    if saved_splits != splits:

        raise RuntimeError(
            "Saved dataset verification failed"
        )

    verify_splits(
        samples,
        saved_splits
    )

    manifest_path = (
        output_directory
        / "manifest.json"
    )

    with manifest_path.open(
        "x",
        encoding="utf-8"
    ) as manifest_file:

        json.dump(
            manifest,
            manifest_file,
            indent=4
        )

    print("\n" + "=" * 60)

    print("FINAL SPLIT VERIFICATION")

    print("=" * 60)

    print("Game overlap: NONE")

    print("Position key overlap: NONE")

    print("Held-out protection: PASSED")

    print("Sample preservation: PASSED")

    print("Reproducibility: PASSED")

    print("Saved file verification: PASSED")

    print(
        "Total samples preserved:",
        sum(
            len(subset)
            for subset in saved_splits.values()
        )
    )

    print(
        "Total time:",
        round(
            time.perf_counter() - start_time,
            3
        ),
        "seconds"
    )

    print(
        "Output directory:",
        output_directory
    )

    print(
        "Manifest saved to:",
        manifest_path
    )

    print("\nDATASET SPLITTING COMPLETED")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED
    )

    args = parser.parse_args()

    run_split(
        dataset_path=args.dataset,
        seed=args.seed
    )
