
import io

import chess
import torch

from neural_network.board_encoder import (
    encode_board
)

from neural_network.model import (
    CookieNet,
    EXPECTED_PARAMETERS
)


def create_test_batch():

    board = chess.Board()

    positions = [

        encode_board(board)

    ]

    for move in [

        "e4",
        "e5",
        "Nf3",
        "Nc6",
        "Bc4",
        "Bc5",
        "O-O"

    ]:

        board.push_san(move)

        positions.append(
            encode_board(board)
        )

    return torch.stack(positions)


def test_parameter_count():

    model = CookieNet()

    assert (
        model.count_parameters()
        == EXPECTED_PARAMETERS
    )

    assert all(

        parameter.requires_grad

        for parameter in model.parameters()

    )

    print("Parameter count: PASSED")


def test_single_position():

    model = CookieNet()

    model.eval()

    board = chess.Board()

    position = encode_board(
        board
    ).unsqueeze(0)

    with torch.inference_mode():

        result = model(position)

    assert result.shape == (1,)

    assert torch.isfinite(result).all()

    print("Single position inference: PASSED")


def test_batch_processing():

    model = CookieNet()

    model.eval()

    batch = create_test_batch()

    with torch.inference_mode():

        result = model(batch)

    assert batch.shape == (8, 18, 8, 8)

    assert result.shape == (8,)

    assert torch.isfinite(result).all()

    print("Batch processing: PASSED")


def test_output_range():

    model = CookieNet()

    batch = create_test_batch()

    with torch.inference_mode():

        result = model(batch)

    assert result.min().item() >= -1

    assert result.max().item() <= 1

    print("Output range: PASSED")


def test_batch_consistency():

    model = CookieNet()

    model.eval()

    batch = create_test_batch()

    with torch.inference_mode():

        batch_result = model(batch)

        individual_results = torch.cat([

            model(
                position.unsqueeze(0)
            )

            for position in batch

        ])

    assert torch.allclose(

        batch_result,

        individual_results,

        atol=1e-5,

        rtol=1e-4

    )

    print("Batch consistency: PASSED")


def test_weight_initialization():

    model = CookieNet()

    for name, parameter in (
        model.named_parameters()
    ):

        assert torch.isfinite(
            parameter
        ).all()

        if name.endswith("weight"):

            assert (
                parameter.abs().sum().item()
                > 0
            )

        elif name.endswith("bias"):

            assert (
                parameter.abs().sum().item()
                == 0
            )

    print("Weight initialization: PASSED")


def test_backward_pass(device):

    model = CookieNet().to(device)

    model.train()

    batch = create_test_batch().to(device)

    targets = torch.linspace(

        -0.8,

        0.8,

        steps=batch.shape[0],

        device=device

    )

    predictions = model(batch)

    loss = (
        predictions - targets
    ).square().mean()

    loss.backward()

    assert torch.isfinite(loss)

    total_gradient = 0.0

    for parameter in model.parameters():

        assert parameter.grad is not None

        assert torch.isfinite(
            parameter.grad
        ).all()

        total_gradient += (
            parameter.grad.abs().sum().item()
        )

    assert total_gradient > 0

    if device.type == "cuda":

        torch.cuda.synchronize()

    print(
        f"{device.type.upper()} backward pass: PASSED"
    )


def test_gpu_inference():

    if not torch.cuda.is_available():
        print("GPU inference: SKIPPED (CUDA unavailable)")
        print("CPU/GPU consistency: SKIPPED (CUDA unavailable)")
        return

    cpu_model = CookieNet()

    gpu_model = CookieNet().to("cuda")

    gpu_model.load_state_dict(
        cpu_model.state_dict()
    )

    cpu_model.eval()
    gpu_model.eval()

    batch = create_test_batch()

    with torch.inference_mode():

        cpu_result = cpu_model(batch)

        gpu_result = gpu_model(
            batch.to("cuda")
        )

    assert gpu_result.is_cuda

    assert torch.isfinite(gpu_result).all()

    torch.cuda.synchronize()

    assert torch.allclose(
        cpu_result,
        gpu_result.cpu(),
        atol=1e-4,
        rtol=1e-4
    )

    print("GPU inference: PASSED")

    print("CPU/GPU consistency: PASSED")


def test_model_serialization():

    model = CookieNet()

    model.eval()

    batch = create_test_batch()

    buffer = io.BytesIO()

    torch.save(
        model.state_dict(),
        buffer
    )

    buffer.seek(0)

    restored = CookieNet()

    restored.load_state_dict(

        torch.load(

            buffer,

            map_location="cpu",

            weights_only=True

        )

    )

    restored.eval()

    with torch.inference_mode():

        original_result = model(batch)

        restored_result = restored(batch)

    assert torch.equal(

        original_result,

        restored_result

    )

    print("Model serialization: PASSED")


def test_invalid_input():

    model = CookieNet()

    invalid_inputs = [

        torch.zeros(18, 8, 8),

        torch.zeros(2, 17, 8, 8),

        torch.zeros(2, 18, 7, 8),

        torch.zeros(2, 1152)

    ]

    for positions in invalid_inputs:

        try:

            model(positions)

        except ValueError:

            continue

        raise AssertionError(
            "Invalid input was accepted"
        )

    print("Invalid input rejection: PASSED")


if __name__ == "__main__":

    torch.manual_seed(42)

    print("=" * 60)

    print("COOKIE ENGINE NEURAL NETWORK TESTS")

    print("=" * 60)

    test_parameter_count()

    test_single_position()

    test_batch_processing()

    test_output_range()

    test_batch_consistency()

    test_weight_initialization()

    test_backward_pass(
        torch.device("cpu")
    )

    test_gpu_inference()

    if torch.cuda.is_available():
        test_backward_pass(
            torch.device("cuda")
        )
    else:
        print("CUDA backward pass: SKIPPED (CUDA unavailable)")

    test_model_serialization()

    test_invalid_input()

    print("\nALL NEURAL NETWORK TESTS PASSED")
