import unittest

from unittest.mock import Mock

from neural_uci_options import (
    NeuralOptions,
    UCI_OPTIONS,
    DEFAULT_MODEL
)


class TestNeuralUCIOptions(unittest.TestCase):

    def setUp(self):

        self.factory = Mock()

        self.model = Mock()

        self.factory.return_value = self.model

        self.options = NeuralOptions(self.factory)

    def test_option_count(self):

        self.assertEqual(len(UCI_OPTIONS), 5)

    def test_classical_default(self):

        self.assertFalse(self.options.settings.enabled)

        self.assertEqual(self.options.settings.weight, 5)

        self.assertEqual(
            self.options.settings.effective_weight, 0
        )

        self.assertIsNone(self.options.get_evaluator())

        self.factory.assert_not_called()

    def test_lazy_loading(self):

        self.options.set_option("UseNeural", "true")

        self.factory.assert_not_called()

        self.assertIs(
            self.options.get_evaluator(), self.model
        )

        self.factory.assert_called_once()

    def test_evaluator_reuse(self):

        self.options.set_option("UseNeural", "true")

        first = self.options.get_evaluator()
        second = self.options.get_evaluator()

        self.assertIs(first, second)

        self.factory.assert_called_once()

    def test_neural_weight(self):

        self.options.set_option("UseNeural", "true")
        self.options.set_option("NeuralWeight", "100")

        self.assertEqual(
            self.options.settings.effective_weight, 100
        )

    def test_zero_weight(self):

        self.options.set_option("UseNeural", "true")
        self.options.set_option("NeuralWeight", "0")

        self.assertIsNone(self.options.get_evaluator())

        self.factory.assert_not_called()

    def test_cache_configuration(self):

        self.options.set_option("NeuralCache", "false")

        self.options.set_option(
            "NeuralCacheSize", "131072"
        )

        self.assertFalse(
            self.options.settings.cache_enabled
        )

        self.assertEqual(
            self.options.settings.cache_capacity,
            131072
        )

    def test_model_path_with_spaces(self):

        value = "C:/Cookie Models/best_model.pt"

        self.options.set_option("NeuralModelPath", value)

        self.assertEqual(
            self.options.settings.model_path, value
        )

    def test_restore_default_path(self):

        self.options.set_option(
            "NeuralModelPath", "custom.pt"
        )

        self.options.set_option("NeuralModelPath", "")

        self.assertEqual(
            self.options.settings.model_path,
            DEFAULT_MODEL
        )

    def test_invalid_values(self):

        cases = (
            ("UseNeural", "yes"),
            ("NeuralCache", "maybe"),
            ("NeuralWeight", "-1"),
            ("NeuralWeight", "101"),
            ("NeuralWeight", "5.5"),
            ("NeuralCacheSize", "-1"),
            ("NeuralCacheSize", "262145"),
            ("UnknownOption", "true")
        )

        original = self.options.settings

        for name, value in cases:

            with self.subTest(name=name, value=value):

                with self.assertRaises(ValueError):

                    self.options.set_option(name, value)

                self.assertEqual(
                    self.options.settings, original
                )

    def test_configuration_invalidation(self):

        self.options.set_option("UseNeural", "true")

        self.options.get_evaluator()

        self.options.set_option("NeuralWeight", "10")

        self.options.get_evaluator()

        self.assertEqual(self.factory.call_count, 2)

    def test_unchanged_configuration(self):

        self.options.set_option("UseNeural", "true")

        self.options.get_evaluator()

        changed = self.options.set_option(
            "NeuralWeight", "5"
        )

        self.assertFalse(changed)

        self.options.get_evaluator()

        self.factory.assert_called_once()

    def test_disable_neural(self):

        self.options.set_option("UseNeural", "true")

        self.options.get_evaluator()

        self.options.set_option("UseNeural", "false")

        self.assertIsNone(self.options.get_evaluator())

    def test_model_loading_failure(self):

        self.options.set_option("UseNeural", "true")

        self.factory.side_effect = FileNotFoundError(
            "Missing model"
        )

        with self.assertRaises(FileNotFoundError):

            self.options.get_evaluator()

        self.factory.side_effect = None

        self.assertIs(
            self.options.get_evaluator(), self.model
        )

    def test_reset_evaluator(self):

        self.options.set_option("UseNeural", "true")

        self.options.get_evaluator()

        self.options.reset_evaluator()

        self.options.get_evaluator()

        self.assertEqual(self.factory.call_count, 2)


if __name__ == "__main__":
    unittest.main()
