
import sqlite3
import json
import argparse
import time

from pathlib import Path
from contextlib import closing

from training_data.schema import (
    SCHEMA_VERSION,
    TEACHER_VERSION
)


ENGINE_DIRECTORY = Path(
    __file__
).resolve().parents[1]


from training_data.storage_config import RESULTS_ROOT


RESULTS_DIRECTORY = RESULTS_ROOT


DEFAULT_JSONL = (
    RESULTS_DIRECTORY
    / "labelled_data"
    / "labels_20261226_223555_421415.jsonl"
)


DEFAULT_DATABASE = (
    RESULTS_DIRECTORY
    / "dataset_storage"
    / "cookie_training.db"
)


FIELDS = (
    "schema_version",
    "teacher_version",
    "fen",
    "side_to_move",
    "score_cp",
    "depth",
    "best_move",
    "game_id",
    "ply"
)


def initialize_database(connection):

    connection.executescript("""

        CREATE TABLE IF NOT EXISTS samples (

            schema_version INTEGER NOT NULL,

            teacher_version TEXT NOT NULL,

            fen TEXT NOT NULL,

            side_to_move TEXT NOT NULL
                CHECK (
                    side_to_move IN ('white', 'black')
                ),

            score_cp INTEGER NOT NULL
                CHECK (
                    score_cp BETWEEN -89999 AND 89999
                ),

            depth INTEGER NOT NULL
                CHECK (depth >= 1),

            best_move TEXT NOT NULL,

            game_id TEXT NOT NULL,

            ply INTEGER NOT NULL
                CHECK (ply >= 0),

            position_key TEXT NOT NULL,

            source_file TEXT NOT NULL,

            PRIMARY KEY (game_id, ply)

        );

        CREATE INDEX IF NOT EXISTS idx_position_key
            ON samples(position_key);

        CREATE INDEX IF NOT EXISTS idx_depth
            ON samples(depth);

        CREATE INDEX IF NOT EXISTS idx_score
            ON samples(score_cp);

    """)


def prepare_sample(sample):

    if not isinstance(sample, dict):

        raise ValueError(
            "Sample must be a JSON object"
        )

    if set(sample) != set(FIELDS):

        raise ValueError(
            "Unexpected or missing dataset fields"
        )

    integer_fields = (
        "schema_version",
        "score_cp",
        "depth",
        "ply"
    )

    for field in integer_fields:

        if type(sample[field]) is not int:

            raise ValueError(
                f"Invalid integer field: {field}"
            )

    for field in FIELDS:

        if field not in integer_fields:

            if (
                not isinstance(sample[field], str)
                or not sample[field].strip()
            ):

                raise ValueError(
                    f"Invalid text field: {field}"
                )

    if sample["schema_version"] != SCHEMA_VERSION:

        raise ValueError(
            "Unsupported schema version"
        )

    if sample["teacher_version"] != TEACHER_VERSION:

        raise ValueError(
            "Unexpected teacher version"
        )

    fen_parts = sample["fen"].split()

    if len(fen_parts) != 6:

        raise ValueError(
            "Invalid FEN structure"
        )

    # Ignore move counters for duplicate analysis.

    position_key = " ".join(
        fen_parts[:4]
    )

    values = tuple(
        sample[field]
        for field in FIELDS
    )

    return values, position_key


def import_jsonl(connection, jsonl_path):

    processed = 0

    inserted = 0

    already_present = 0

    columns = ", ".join(FIELDS)

    insert_sql = f"""

        INSERT INTO samples (
            {columns},
            position_key,
            source_file
        )

        VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        )

        ON CONFLICT(game_id, ply)
        DO NOTHING

    """

    with jsonl_path.open(
        encoding="utf-8"
    ) as input_file:

        for line_number, line in enumerate(
            input_file,
            start=1
        ):

            if not line.strip():

                continue

            try:

                sample = json.loads(line)

                values, position_key = (
                    prepare_sample(sample)
                )

                cursor = connection.execute(
                    insert_sql,
                    values + (
                        position_key,
                        str(jsonl_path.resolve())
                    )
                )

                processed += 1

                if cursor.rowcount == 1:

                    inserted += 1

                else:

                    # Verify existing record matches.
                    # Never silently overwrite labels.

                    existing = connection.execute(
                        f"""
                        SELECT {columns}
                        FROM samples
                        WHERE game_id = ?
                        AND ply = ?
                        """,
                        (
                            sample["game_id"],
                            sample["ply"]
                        )
                    ).fetchone()

                    if existing != values:

                        raise ValueError(
                            "Conflicting training record"
                        )

                    already_present += 1

            except (
                ValueError,
                sqlite3.IntegrityError
            ) as error:

                raise RuntimeError(
                    f"Import failed at line "
                    f"{line_number}: {error}"
                ) from error

            if processed % 100 == 0:

                print(
                    f"Processed: {processed} | "
                    f"Inserted: {inserted} | "
                    f"Already present: {already_present}",
                    flush=True
                )

    if processed == 0:

        raise RuntimeError(
            "Source dataset is empty"
        )

    return processed, inserted, already_present


def print_database_statistics(connection):

    total = connection.execute(
        "SELECT COUNT(*) FROM samples"
    ).fetchone()[0]

    games = connection.execute(
        """
        SELECT COUNT(DISTINCT game_id)
        FROM samples
        """
    ).fetchone()[0]

    unique_positions = connection.execute(
        """
        SELECT COUNT(DISTINCT position_key)
        FROM samples
        """
    ).fetchone()[0]

    statistics = connection.execute(
        """
        SELECT
            MIN(score_cp),
            MAX(score_cp),
            AVG(score_cp),
            AVG(depth)
        FROM samples
        """
    ).fetchone()

    print("\nDATABASE STATISTICS")

    print("Total samples:", total)

    print("Source games:", games)

    print(
        "Unique position keys:",
        unique_positions
    )

    print(
        "Repeated position keys:",
        total - unique_positions
    )

    print("Minimum score:", statistics[0])

    print("Maximum score:", statistics[1])

    print(
        "Average score:",
        round(statistics[2], 2)
    )

    print(
        "Average depth:",
        round(statistics[3], 2)
    )

    print("\nSEARCH DEPTH DISTRIBUTION")

    rows = connection.execute(
        """
        SELECT depth, COUNT(*)
        FROM samples
        GROUP BY depth
        ORDER BY depth
        """
    )

    for depth, count in rows:

        print(f"Depth {depth}: {count}")

    print("\nCOLOUR DISTRIBUTION")

    rows = connection.execute(
        """
        SELECT side_to_move, COUNT(*)
        FROM samples
        GROUP BY side_to_move
        """
    )

    for colour, count in rows:

        print(f"{colour}: {count}")


def main(jsonl_path, database_path):

    jsonl_path = jsonl_path.resolve()

    database_path = database_path.resolve()

    if not jsonl_path.is_file():

        raise FileNotFoundError(
            f"Dataset not found: {jsonl_path}"
        )

    if jsonl_path == database_path:

        raise ValueError(
            "Source and database must be different files"
        )

    database_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    start_time = time.perf_counter()

    print("=" * 60)

    print("COOKIE ENGINE DATASET STORAGE")

    print("=" * 60)

    print("Source:", jsonl_path)

    print("Database:", database_path)

    with closing(
        sqlite3.connect(database_path)
    ) as connection:

        initialize_database(connection)

        # Commit the import only if every row succeeds.
        # Errors cause the transaction to roll back.

        with connection:

            processed, inserted, existing = (
                import_jsonl(
                    connection,
                    jsonl_path
                )
            )

            integrity = connection.execute(
                "PRAGMA quick_check"
            ).fetchall()

            if integrity != [("ok",)]:

                raise RuntimeError(
                    f"Database integrity error: {integrity}"
                )

        print("\nIMPORT STATISTICS")

        print("Processed:", processed)

        print("New samples inserted:", inserted)

        print("Already present:", existing)

        print_database_statistics(connection)

        print("\nDatabase integrity: PASSED")

    elapsed = (
        time.perf_counter() - start_time
    )

    print(
        "Database size:",
        round(database_path.stat().st_size / 1024, 2),
        "KB"
    )

    print(
        "Total time:",
        round(elapsed, 3),
        "seconds"
    )

    print("Database saved to:", database_path)

    print("\nDATASET STORAGE COMPLETED")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--jsonl",
        type=Path,
        default=DEFAULT_JSONL
    )

    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DATABASE
    )

    args = parser.parse_args()

    main(
        args.jsonl,
        args.db
    )
