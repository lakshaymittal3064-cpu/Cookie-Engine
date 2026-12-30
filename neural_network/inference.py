
import hashlib
import io
import json

from pathlib import Path

import chess
import torch

from neural_network.board_encoder import (
    ENCODER_VERSION,
    encode_board
)

from neural_network.model import (
    CookieNet,
    MODEL_VERSION
)


INFERENCE_VERSION = 1

RELEASE_VERSION = "v0.13.0"

EXPECTED_CP_SCALE = 400.0

EXPECTED_PARAMETERS = 332225


PROJECT_ROOT = (
    Path(__file__).resolve().parents[1]
)

DEFAULT_MANIFEST_PATH = (
    PROJECT_ROOT
    / "neural_network"
    / "model_manifest.json"
)

from cookie_model_paths import MODELS_ROOT

DEFAULT_MODEL_PATH = (
    MODELS_ROOT
    / "releases"
    / "v0.13.0"
    / "cookie_net_v1"
    / "best_model.pt"
)


class NeuralEvaluator:

    def __init__(
        self,
        model_path=DEFAULT_MODEL_PATH,
        manifest_path=DEFAULT_MANIFEST_PATH
    ):

        self.model_path = Path(model_path)

        self.manifest_path = Path(manifest_path)

        self.device = torch.device("cpu")

        self._model = None

        self.metadata = None

        self._load_model()


    def _require(self, condition, message):

        if not condition:

            raise RuntimeError(message)


    def _load_model(self):

        if not self.model_path.is_file():

            raise FileNotFoundError(
                f"Neural model not found: "
                f"{self.model_path}"
            )

        if not self.manifest_path.is_file():

            raise FileNotFoundError(
                f"Model manifest not found: "
                f"{self.manifest_path}"
            )

        manifest = json.loads(
            self.manifest_path.read_text(
                encoding="utf-8"
            )
        )

        self._require(
            manifest["release"] == RELEASE_VERSION,
            "Release version mismatch"
        )

        selected = manifest["selected_model"]

        metadata = manifest["models"][selected]

        model_file = metadata["model_file"]

        file_record = manifest["files"][model_file]

        # Read the checkpoint once and verify
        # the exact bytes that will be loaded.

        model_bytes = self.model_path.read_bytes()

        actual_hash = hashlib.sha256(
            model_bytes
        ).hexdigest()

        self._require(
            len(model_bytes) == file_record["bytes"],
            "Neural model file size mismatch"
        )

        self._require(
            actual_hash == metadata["model_sha256"],
            "Neural model checksum mismatch"
        )

        self._require(
            actual_hash == file_record["sha256"],
            "Release file checksum mismatch"
        )

        checkpoint = torch.load(

            io.BytesIO(model_bytes),

            map_location="cpu",

            weights_only=True

        )

        config = checkpoint["config"]

        self._require(
            config["model_version"] == MODEL_VERSION,
            "Neural architecture version mismatch"
        )

        self._require(
            config["encoder_version"] == ENCODER_VERSION,
            "Board encoder version mismatch"
        )

        self._require(
            config["cp_scale"] == EXPECTED_CP_SCALE,
            "Score normalization mismatch"
        )

        self._require(
            config["cp_scale"] == manifest["cp_scale"],
            "Manifest score scale mismatch"
        )

        self._require(
            config["teacher_version"]
            == manifest["teacher_version"],
            "Teacher version mismatch"
        )

        self._require(
            config["manifest_sha256"]
            == manifest["dataset"]["manifest_sha256"],
            "Training dataset manifest mismatch"
        )

        self._require(
            config["report_sha256"]
            == manifest["dataset"]["report_sha256"],
            "Training dataset report mismatch"
        )

        self._require(
            checkpoint["best_epoch"]
            == metadata["best_epoch"],
            "Checkpoint epoch mismatch"
        )

        self._require(
            checkpoint["best_epoch"] > 0,
            "Checkpoint is not trained"
        )

        model = CookieNet().to(self.device)

        weights = checkpoint["model_state"]

        expected_weights = model.state_dict()

        self._require(
            weights.keys() == expected_weights.keys(),
            "Model parameter keys mismatch"
        )

        for name, tensor in weights.items():

            self._require(
                tensor.shape
                == expected_weights[name].shape,
                f"Invalid parameter shape: {name}"
            )

            self._require(
                tensor.dtype == torch.float32,
                f"Invalid parameter dtype: {name}"
            )

            self._require(
                torch.isfinite(tensor).all().item(),
                f"Non-finite parameter: {name}"
            )

        model.load_state_dict(
            weights,
            strict=True
        )

        model.eval()

        model.requires_grad_(False)

        parameter_count = sum(

            parameter.numel()

            for parameter in model.parameters()

        )

        self._require(
            parameter_count == EXPECTED_PARAMETERS,
            "Unexpected model parameter count"
        )

        self._model = model

        self.metadata = {

            "inference_version": INFERENCE_VERSION,

            "release": RELEASE_VERSION,

            "model": selected,

            "model_version": MODEL_VERSION,

            "encoder_version": ENCODER_VERSION,

            "teacher_version": config["teacher_version"],

            "best_epoch": checkpoint["best_epoch"],

            "parameters": parameter_count,

            "cp_scale": config["cp_scale"],

            "sha256": actual_hash,

            "device": str(self.device)

        }


    def _validate_predictions(self, predictions):

        self._require(
            torch.isfinite(predictions).all().item(),
            "Non-finite neural prediction"
        )

        self._require(
            (
                (predictions >= -1.0)
                & (predictions <= 1.0)
            ).all().item(),
            "Neural prediction outside valid range"
        )


    @torch.inference_mode()
    def evaluate(self, board: chess.Board):

        position = encode_board(board)

        position = position.unsqueeze(0)

        prediction = self._model(position)

        self._validate_predictions(prediction)

        return float(prediction.item())


    @torch.inference_mode()
    def evaluate_batch(self, boards):

        positions = [
            encode_board(board)
            for board in boards
        ]

        if not positions:

            return []

        batch = torch.stack(
            positions,
            dim=0
        )

        predictions = self._model(batch)

        self._validate_predictions(predictions)

        return predictions.tolist()


    def get_metadata(self):

        return dict(self.metadata)




    def export_linear_parameters(self):

        layers = []

        for module in self._model.modules():

            if isinstance(module, torch.nn.Linear):

                weights = (
                    module.weight
                    .detach()
                    .cpu()
                    .numpy()
                    .copy()
                )

                biases = (
                    module.bias
                    .detach()
                    .cpu()
                    .numpy()
                    .copy()
                )

                layers.append(
                    (weights, biases)
                )

        return layers




    
