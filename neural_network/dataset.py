
import json
import hashlib
import time

from pathlib import Path

import torch

from torch.utils.data import (
    Dataset,
    DataLoader
)

from neural_network.board_encoder import (
    encode_fen,
    INPUT_CHANNELS,
    BOARD_SIZE
)

from training_data.storage_config import (
    RESULTS_ROOT
)

from training_data.schema import (
    SCHEMA_VERSION,
    TEACHER_VERSION
)


DEFAULT_BATCH_SIZE = 256

DEFAULT_SEED = 42

DEFAULT_REPORT = (
    RESULTS_ROOT
    / "generation_runs"
    / "scale_10k"
    / "completed.json"
)


def file_checksum(path):

    with path.open("rb") as file:

        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


class CookieDataset(Dataset):

    def __init__(
        self,
        file_path,
        metadata
    ):

        self.file_path = Path(file_path)

        self.sample_count = metadata["samples"]

        if self.sample_count <= 0:

            raise ValueError(
                "Dataset cannot be empty"
            )

        if file_checksum(self.file_path) != (
            metadata["sha256"]
        ):

            raise RuntimeError(
                "Dataset checksum mismatch"
            )

        print(
            "\nLoading:",
            self.file_path.name
        )

        print("Checksum: PASSED")

        start_time = time.perf_counter()

        # Preallocate CPU memory.

        self.positions = torch.empty(
            (
                self.sample_count,
                INPUT_CHANNELS,
                BOARD_SIZE,
                BOARD_SIZE
            ),
            dtype=torch.float32
        )

        self.scores = torch.empty(
            self.sample_count,
            dtype=torch.float32
        )

        self.depths = torch.empty(
            self.sample_count,
            dtype=torch.int64
        )

        self.game_ids = set()

        self.load_samples()

        if self.game_ids != set(
            metadata["game_ids"]
        ):

            raise RuntimeError(
                "Source game mismatch"
            )

        if len(self.game_ids) != metadata["games"]:

            raise RuntimeError(
                "Source game count mismatch"
            )

        elapsed = (
            time.perf_counter()
            - start_time
        )

        print("Loaded samples:", len(self))

        print("Source games:", len(self.game_ids))

        print(
            "Memory usage:",
            round(
                self.memory_bytes() / 1024**2,
                2
            ),
            "MiB"
        )

        print(
            "Loading time:",
            round(elapsed, 3),
            "seconds"
        )


    def load_samples(self):

        count = 0

        records = set()

        with self.file_path.open(
            encoding="utf-8"
        ) as file:

            for line in file:

                if not line.strip():

                    continue

                if count >= self.sample_count:

                    raise RuntimeError(
                        "Too many samples"
                    )

                sample = json.loads(line)

                if sample["schema_version"] != (
                    SCHEMA_VERSION
                ):

                    raise ValueError(
                        "Invalid schema version"
                    )

                if sample["teacher_version"] != (
                    TEACHER_VERSION
                ):

                    raise ValueError(
                        "Invalid teacher version"
                    )

                score = sample["score_cp"]

                depth = sample["depth"]

                if (
                    type(score) is not int
                    or abs(score) >= 90000
                ):

                    raise ValueError(
                        "Invalid evaluation score"
                    )

                if (
                    type(depth) is not int
                    or depth < 2
                ):

                    raise ValueError(
                        "Invalid search depth"
                    )

                record = (
                    sample["game_id"],
                    sample["ply"]
                )

                if record in records:

                    raise ValueError(
                        "Duplicate sample record"
                    )

                records.add(record)

                fen = sample["fen"]

                side_to_move = (
                    "white"
                    if fen.split()[1] == "w"
                    else "black"
                )

                if side_to_move != (
                    sample["side_to_move"]
                ):

                    raise ValueError(
                        "Side-to-move mismatch"
                    )

                self.positions[count] = (
                    encode_fen(fen)
                )

                self.scores[count] = score

                self.depths[count] = depth

                self.game_ids.add(
                    sample["game_id"]
                )

                count += 1

                if count % 2000 == 0:

                    print(
                        f"Encoded {count}/"
                        f"{self.sample_count}"
                    )

        if count != self.sample_count:

            raise RuntimeError(
                "Dataset sample count mismatch"
            )

        if not torch.isfinite(
            self.positions
        ).all().item():

            raise RuntimeError(
                "Non-finite input tensor"
            )


    def __len__(self):

        return self.sample_count


    def __getitem__(self, index):

        return (
            self.positions[index],
            self.scores[index],
            self.depths[index]
        )


    def memory_bytes(self):

        return sum(

            tensor.numel()
            * tensor.element_size()

            for tensor in (
                self.positions,
                self.scores,
                self.depths
            )

        )


def load_datasets(report_path=DEFAULT_REPORT):

    report = read_json(
        Path(report_path)
    )

    manifest_path = Path(
        report["manifest"]
    )

    manifest = read_json(
        manifest_path
    )

    if manifest["schema_version"] != SCHEMA_VERSION:

        raise RuntimeError(
            "Manifest schema mismatch"
        )

    if manifest["teacher_version"] != TEACHER_VERSION:

        raise RuntimeError(
            "Manifest teacher mismatch"
        )

    metadata = manifest["splits"]

    total_samples = sum(
        details["samples"]
        for details in metadata.values()
    )

    if total_samples != report["validated_samples"]:

        raise RuntimeError(
            "Manifest sample count mismatch"
        )

    training = CookieDataset(

        manifest_path.parent
        / metadata["train"]["file"],

        metadata["train"]

    )

    validation = CookieDataset(

        manifest_path.parent
        / metadata["validation"]["file"],

        metadata["validation"]

    )

    # Read test metadata only.
    # Do not load test samples.

    test_games = set(
        metadata["test"]["game_ids"]
    )

    if (
        training.game_ids & validation.game_ids
        or training.game_ids & test_games
        or validation.game_ids & test_games
    ):

        raise RuntimeError(
            "Source game leakage detected"
        )

    print("\nGame separation: PASSED")

    print("Test samples: RESERVED")

    return training, validation


def create_dataloaders(

    training,
    validation,
    batch_size=DEFAULT_BATCH_SIZE,
    seed=DEFAULT_SEED,
    device="cpu"

):

    if type(batch_size) is not int or batch_size < 1:

        raise ValueError(
            "Invalid batch size"
        )

    pin_memory = (
        torch.device(device).type == "cuda"
    )

    generator = torch.Generator()

    generator.manual_seed(seed)

    train_loader = DataLoader(

        training,

        batch_size=batch_size,

        shuffle=True,

        num_workers=0,

        pin_memory=pin_memory,

        drop_last=False,

        generator=generator

    )

    validation_loader = DataLoader(

        validation,

        batch_size=batch_size,

        shuffle=False,

        num_workers=0,

        pin_memory=pin_memory,

        drop_last=False

    )

    return train_loader, validation_loader


if __name__ == "__main__":

    print("=" * 60)

    print("COOKIE ENGINE NEURAL DATASET")

    print("=" * 60)

    training, validation = load_datasets()

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    train_loader, validation_loader = (
        create_dataloaders(
            training,
            validation,
            device=device
        )
    )

    positions, scores, depths = next(
        iter(train_loader)
    )

    print("\n" + "=" * 60)

    print("DATALOADER STATISTICS")

    print("=" * 60)

    print("Training positions:", len(training))

    print("Validation positions:", len(validation))

    print("Batch size:", DEFAULT_BATCH_SIZE)

    print("Training batches:", len(train_loader))

    print("Validation batches:", len(validation_loader))

    print("Input batch shape:", positions.shape)

    print("Score batch shape:", scores.shape)

    print("Depth batch shape:", depths.shape)

    print("Input dtype:", positions.dtype)

    print("Score dtype:", scores.dtype)

    print("Depth dtype:", depths.dtype)

    print("Cached tensor device:", training.positions.device)

    print("Training device:", device)

    print("Pinned memory:", positions.is_pinned())

    total_memory = (
        training.memory_bytes()
        + validation.memory_bytes()
    )

    print(
        "Total cached tensor memory:",
        round(total_memory / 1024**2, 2),
        "MiB"
    )

    print("\nDATASET AND DATALOADER READY")
