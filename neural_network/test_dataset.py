
import torch

from neural_network.dataset import (
    load_datasets,
    create_dataloaders,
    DEFAULT_BATCH_SIZE
)

from neural_network.model import (
    CookieNet
)


def test_dataset_counts(training, validation):

    assert len(training) == 8935

    assert len(validation) == 1432

    assert len(training.game_ids) == 157

    assert len(validation.game_ids) == 20

    assert not (
        training.game_ids
        & validation.game_ids
    )

    print("Dataset counts: PASSED")

    print("Game separation: PASSED")


def test_sample_structure(dataset):

    position, score, depth = dataset[0]

    assert position.shape == (18, 8, 8)

    assert position.dtype == torch.float32

    assert score.ndim == 0

    assert score.dtype == torch.float32

    assert depth.ndim == 0

    assert depth.dtype == torch.int64

    assert depth.item() >= 2

    assert torch.isfinite(position).all()

    assert torch.isfinite(score)

    print("Sample structure: PASSED")


def test_cached_data(dataset):

    assert dataset.positions.device.type == "cpu"

    assert dataset.scores.device.type == "cpu"

    assert dataset.depths.device.type == "cpu"

    assert torch.isfinite(
        dataset.positions
    ).all()

    assert torch.isfinite(
        dataset.scores
    ).all()

    assert dataset.depths.min().item() >= 2

    assert dataset.positions.min().item() >= 0

    assert dataset.positions.max().item() <= 1

    assert not dataset.positions.requires_grad

    print("Cached tensor integrity: PASSED")


def test_batch_processing(loader):

    positions, scores, depths = next(
        iter(loader)
    )

    assert positions.shape == (
        DEFAULT_BATCH_SIZE,
        18,
        8,
        8
    )

    assert scores.shape == (
        DEFAULT_BATCH_SIZE,
    )

    assert depths.shape == (
        DEFAULT_BATCH_SIZE,
    )

    print("Batch structure: PASSED")


def test_complete_epoch(loader, expected):

    processed = 0

    last_batch_size = 0

    for positions, scores, depths in loader:

        batch_size = positions.shape[0]

        assert len(scores) == batch_size

        assert len(depths) == batch_size

        processed += batch_size

        last_batch_size = batch_size

    assert processed == expected

    print(
        "Complete epoch:",
        processed,
        "samples"
    )

    print(
        "Final batch size:",
        last_batch_size
    )

    print("Epoch sample accounting: PASSED")


def test_validation_order(
    validation,
    loader
):

    positions, scores, depths = next(
        iter(loader)
    )

    count = positions.shape[0]

    assert torch.equal(
        positions,
        validation.positions[:count]
    )

    assert torch.equal(
        scores,
        validation.scores[:count]
    )

    assert torch.equal(
        depths,
        validation.depths[:count]
    )

    print("Validation order: PASSED")


def test_reproducibility(training, validation):

    first, _ = create_dataloaders(

        training,

        validation,

        seed=42

    )

    second, _ = create_dataloaders(

        training,

        validation,

        seed=42

    )

    first_batch = next(iter(first))

    second_batch = next(iter(second))

    for a, b in zip(first_batch, second_batch):

        assert torch.equal(a, b)

    print("Shuffle reproducibility: PASSED")


def test_gpu_transfer(loader):

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA unavailable"
        )

    positions, scores, depths = next(
        iter(loader)
    )

    assert positions.is_pinned()

    assert scores.is_pinned()

    assert depths.is_pinned()

    positions = positions.to(
        "cuda",
        non_blocking=True
    )

    scores = scores.to(
        "cuda",
        non_blocking=True
    )

    depths = depths.to(
        "cuda",
        non_blocking=True
    )

    assert positions.is_cuda

    assert scores.is_cuda

    assert depths.is_cuda

    torch.cuda.synchronize()

    print("Pinned CPU memory: PASSED")

    print("GPU batch transfer: PASSED")


def test_model_compatibility(loader):

    model = CookieNet().to("cuda")

    model.eval()

    positions, scores, depths = next(
        iter(loader)
    )

    positions = positions.to("cuda")

    with torch.inference_mode():

        predictions = model(positions)

    assert predictions.shape == scores.shape

    assert predictions.is_cuda

    assert torch.isfinite(predictions).all()

    print("Real-data model inference: PASSED")


if __name__ == "__main__":

    print("=" * 60)

    print("COOKIE ENGINE DATASET TESTS")

    print("=" * 60)

    training, validation = load_datasets()

    train_loader, validation_loader = (
        create_dataloaders(

            training,

            validation,

            device="cuda"

        )
    )

    print("\nRunning automated tests...\n")

    test_dataset_counts(
        training,
        validation
    )

    test_sample_structure(training)

    test_cached_data(training)

    test_cached_data(validation)

    test_batch_processing(train_loader)

    test_complete_epoch(
        train_loader,
        len(training)
    )

    test_complete_epoch(
        validation_loader,
        len(validation)
    )

    test_validation_order(
        validation,
        validation_loader
    )

    test_reproducibility(
        training,
        validation
    )

    test_gpu_transfer(train_loader)

    test_model_compatibility(train_loader)

    print("\nTest dataset: UNTOUCHED")

    print("Model training: NOT STARTED")

    print("\nALL DATASET TESTS PASSED")
