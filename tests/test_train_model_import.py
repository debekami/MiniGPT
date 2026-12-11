import argparse
import contextlib
import importlib.util
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minigpt.autograd import xp as backend_state
from minigpt.training.gpt_trainer import GPTTrainer


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TrainModelImportTests(unittest.TestCase):
    def setUp(self):
        backend_state.set_gpu(False)

    def tearDown(self):
        backend_state.set_gpu(False)

    def load_train_module(self):
        spec = importlib.util.spec_from_file_location(
            "train_model_import_probe",
            PROJECT_ROOT / "train_model.py",
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_import_has_no_cli_backend_training_or_file_side_effects(self):
        original_backend = backend_state.get_xp()
        original_dont_write_bytecode = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        output = io.StringIO()
        try:
            with (
                mock.patch.object(
                    argparse.ArgumentParser,
                    "parse_args",
                    side_effect=AssertionError("CLI parser ran during import"),
                ),
                mock.patch.object(
                    backend_state,
                    "set_gpu",
                    side_effect=AssertionError("backend changed during import"),
                ) as set_backend,
                mock.patch.object(GPTTrainer, "fit") as fit,
                mock.patch("builtins.open", side_effect=AssertionError("file opened during import")),
                mock.patch("numpy.savez", side_effect=AssertionError("checkpoint saved during import")),
                contextlib.redirect_stdout(output),
            ):
                self.load_train_module()
        finally:
            sys.dont_write_bytecode = original_dont_write_bytecode

        self.assertIs(backend_state.get_xp(), original_backend)
        set_backend.assert_not_called()
        fit.assert_not_called()
        self.assertEqual(output.getvalue(), "")

    def test_gpu_count_sets_batch_and_falls_back_to_one_on_cpu(self):
        module = self.load_train_module()
        module.NUM_GPUS = 2
        module.USE_GPU = True
        module.check_num_gpus()
        self.assertEqual(module.training_batch_size(16), 32)
        self.assertFalse(module.training_loader_on_gpu())

        module.USE_GPU = False
        with contextlib.redirect_stdout(io.StringIO()):
            module.check_num_gpus()
        self.assertEqual(module.NUM_GPUS, 1)
        self.assertEqual(module.training_batch_size(16), 16)

        module.NUM_GPUS = 0
        with self.assertRaises(ValueError):
            module.check_num_gpus()

    def test_main_keeps_cli_arguments_and_configures_backend_before_training(self):
        module = self.load_train_module()
        self.assertEqual(module.build_parser().parse_args([]).mode, "new")
        self.assertEqual(
            module.build_parser().parse_args(["continue", "--profile-batches", "3"]),
            argparse.Namespace(mode="continue", profile_batches=3, gpus=None, data=None),
        )
        self.assertEqual(
            module.build_parser().parse_args(["finetune", "--gpus", "1"]).gpus, 1
        )

        class TrainingReached(Exception):
            pass

        with (
            mock.patch.object(module, "set_gpu") as set_backend,
            mock.patch.object(module, "prepare_data", side_effect=TrainingReached),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with self.assertRaises(TrainingReached):
                module.main(["new", "--profile-batches", "2"])

        set_backend.assert_called_once_with(module.USE_GPU)
        self.assertEqual(module.MODE, "new")
        self.assertEqual(module.PROFILE_BATCHES, 2)


if __name__ == "__main__":
    unittest.main()
