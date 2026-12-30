from dataclasses import dataclass, replace
from pathlib import Path


DEFAULT_MODEL = "<default>"
MAX_CACHE_CAPACITY = 262144


UCI_OPTIONS = (
    "option name UseNeural type check default false",
    "option name NeuralWeight type spin default 5 min 0 max 100",
    "option name NeuralCache type check default true",
    "option name NeuralCacheSize type spin default 65536 min 0 max 262144",
    "option name NeuralModelPath type string default <default>"
)


@dataclass(frozen=True)
class NeuralSettings:

    enabled: bool = False
    weight: int = 5
    cache_enabled: bool = True
    cache_capacity: int = 65536
    model_path: str = DEFAULT_MODEL

    @property
    def effective_weight(self):

        return self.weight if self.enabled else 0


def parse_boolean(value):

    value = value.strip().lower()

    if value not in ("true", "false"):
        raise ValueError("Expected true or false")

    return value == "true"


def parse_integer(value, minimum, maximum):

    try:
        result = int(value)
    except ValueError:
        raise ValueError("Expected an integer") from None

    if not minimum <= result <= maximum:
        raise ValueError(
            f"Expected a value from {minimum} to {maximum}"
        )

    return result


def build_evaluator(settings):

    # Import neural dependencies only when required.

    from neural_network.numpy_inference import (
        NumpyEvaluator
    )

    from neural_network.hybrid_evaluation import (
        HybridEvaluator
    )

    from neural_network.evaluation_cache import (
        CachedNeuralEvaluator
    )

    if settings.model_path == DEFAULT_MODEL:

        model = NumpyEvaluator()

    else:

        model = NumpyEvaluator(
            model_path=Path(
                settings.model_path
            ).expanduser().resolve()
        )

    if settings.cache_enabled and settings.cache_capacity > 0:

        model = CachedNeuralEvaluator(
            model,
            capacity=settings.cache_capacity
        )

    return HybridEvaluator(
        settings.effective_weight,
        model
    )


class NeuralOptions:

    def __init__(self, factory=None):

        self._settings = NeuralSettings()

        self._factory = (
            build_evaluator if factory is None else factory
        )

        self._evaluator = None

    @property
    def settings(self):

        return self._settings

    def set_option(self, name, value):

        name = name.strip().lower()
        value = value.strip()

        if name == "useneural":

            updated = replace(
                self._settings,
                enabled=parse_boolean(value)
            )

        elif name == "neuralweight":

            updated = replace(
                self._settings,
                weight=parse_integer(value, 0, 100)
            )

        elif name == "neuralcache":

            updated = replace(
                self._settings,
                cache_enabled=parse_boolean(value)
            )

        elif name == "neuralcachesize":

            updated = replace(
                self._settings,
                cache_capacity=parse_integer(
                    value, 0, MAX_CACHE_CAPACITY
                )
            )

        elif name == "neuralmodelpath":

            updated = replace(
                self._settings,
                model_path=value or DEFAULT_MODEL
            )

        else:

            raise ValueError(
                f"Unknown neural option: {name}"
            )

        if updated == self._settings:
            return False

        self._settings = updated

        # Discard evaluator and associated cache whenever
        # the configuration changes.

        self._evaluator = None

        return True

    def get_evaluator(self):

        if self._settings.effective_weight == 0:

            return None

        if self._evaluator is None:

            candidate = self._factory(self._settings)

            if not callable(
                getattr(candidate, "evaluate", None)
            ):
                raise TypeError("Invalid evaluator")

            self._evaluator = candidate

        return self._evaluator

    def reset_evaluator(self):

        self._evaluator = None
