import concurrent.futures
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from minigpt.autograd import xp as backend_state
from minigpt.models.gpt import GPT
from minigpt.runtime import GenerationConfig, InferenceRuntime
from minigpt.runtime import inference as inference_module
from minigpt.runtime.inference import (
    HARD_MAX_NEW_TOKENS,
    MAX_QUEUED_GENERATIONS,
    GenerationQueueFullError,
)
from minigpt.serialization.checkpoint import save_checkpoint
from minigpt.tokenizer.bpe import BPETokenizer
from minigpt.tokenizer.character import Tokenizer


def make_model(vocab_size):
    return GPT(
        vocab_size=vocab_size,
        context_length=4,
        embedding_dim=4,
        num_heads=2,
        num_layers=1,
        expansion_factor=2,
        dropout=0.0,
    )


class FakeModel:
    context_length = 4

    def __init__(self):
        self.training_modes = []
        self.parameters_list = [SimpleNamespace(data=np.zeros((2, 3)))]

    def set_training(self, mode):
        self.training_modes.append(mode)

    def parameters(self):
        return self.parameters_list


class FakeTokenizer:
    vocab_size = 3

    def encode(self, text):
        return [0]

    def decode(self, tokens):
        return "prompt completion"


class InferenceRuntimeTests(unittest.TestCase):
    def setUp(self):
        backend_state.set_gpu(False)
        self.checkpoint_path = (
            Path(__file__).resolve().parent / "_task64_runtime_checkpoint"
        )
        self.checkpoint_path.mkdir()
        self.addCleanup(self.cleanup_checkpoint)

    def tearDown(self):
        backend_state.set_gpu(False)

    def cleanup_checkpoint(self):
        for child in self.checkpoint_path.iterdir():
            if child.is_file():
                child.unlink()
        self.checkpoint_path.rmdir()

    def save_character_checkpoint(self):
        tokenizer = Tokenizer()
        tokenizer.fit("abc")
        model = make_model(tokenizer.vocab_size)
        save_checkpoint(model, tokenizer, str(self.checkpoint_path))
        return model, tokenizer

    def wait_for_queued_calls(self, runtime, expected):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            with runtime._generation_condition:
                queued = len(runtime._generation_waiters)
            if queued >= expected:
                return
            time.sleep(0.005)
        self.fail(f"expected {expected} queued calls, got {queued}")

    def test_generation_config_defaults_and_validation(self):
        config = GenerationConfig()
        self.assertEqual(config.max_new_tokens, 96)
        self.assertEqual(config.temperature, 0.0)
        self.assertEqual(config.top_k, 10)
        self.assertEqual(GenerationConfig(max_new_tokens=0, top_k=None).max_new_tokens, 0)

        invalid_configs = (
            {"max_new_tokens": -1},
            {"max_new_tokens": 1.5},
            {"max_new_tokens": True},
            {"temperature": -0.1},
            {"temperature": float("nan")},
            {"temperature": float("inf")},
            {"top_k": 0},
            {"top_k": 1.5},
            {"top_k": True},
        )
        for kwargs in invalid_configs:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                GenerationConfig(**kwargs)

    def test_checkpoint_load_sets_backend_first_and_sets_eval_mode(self):
        model, tokenizer = self.save_character_checkpoint()
        events = []
        original_set_gpu = inference_module.set_gpu

        def set_backend(use_gpu):
            events.append("set_backend")
            original_set_gpu(use_gpu)

        original_loader = inference_module.load_checkpoint

        def load(path):
            events.append("load_checkpoint")
            return original_loader(path)

        with (
            mock.patch.object(inference_module, "set_gpu", side_effect=set_backend),
            mock.patch.object(inference_module, "load_checkpoint", side_effect=load),
        ):
            runtime = InferenceRuntime.from_checkpoint(self.checkpoint_path, device="cpu")

        self.assertEqual(events, ["set_backend", "load_checkpoint"])
        self.assertTrue(all(block.training is False for block in runtime.model.blocks))
        self.assertEqual(runtime.tokenizer.vocab_size, tokenizer.vocab_size)
        self.assertEqual(runtime.model.vocab_size, model.vocab_size)

    def test_info_reports_checkpoint_model_and_tokenizer(self):
        model, tokenizer = self.save_character_checkpoint()
        runtime = InferenceRuntime.from_checkpoint(self.checkpoint_path)

        self.assertEqual(runtime.info, {
            "checkpoint_path": str(self.checkpoint_path),
            "device": "cpu",
            "parameter_count": sum(parameter.data.size for parameter in model.parameters()),
            "context_length": model.context_length,
            "vocab_size": tokenizer.vocab_size,
            "tokenizer_type": "char",
        })

    def test_generate_text_delegates_config_caps_top_k_and_returns_full_text(self):
        model = FakeModel()
        tokenizer = FakeTokenizer()
        default_generation = GenerationConfig(
            max_new_tokens=4,
            temperature=0.2,
            top_k=2,
        )
        request_generation = GenerationConfig(
            max_new_tokens=7,
            temperature=0.65,
            top_k=99,
        )
        runtime = InferenceRuntime(
            model,
            tokenizer,
            self.checkpoint_path,
            "cpu",
            default_generation,
        )

        with mock.patch.object(
            inference_module,
            "generate",
            side_effect=["hello world", "hello again"],
        ) as generate:
            result = runtime.generate_text("hello", generation=request_generation)
            default_result = runtime.generate_text("hello")

        self.assertEqual(result, "hello world")
        self.assertEqual(default_result, "hello again")
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(generate.call_args_list[0], mock.call(
            model,
            tokenizer,
            "hello",
            max_new_tokens=7,
            temperature=0.65,
            top_k=tokenizer.vocab_size,
            top_p=None,
            repetition_penalty=1.3,
            tool=mock.ANY,
        ))
        self.assertEqual(generate.call_args_list[1], mock.call(
            model,
            tokenizer,
            "hello",
            max_new_tokens=4,
            temperature=0.2,
            top_k=2,
            top_p=None,
            repetition_penalty=1.3,
            tool=mock.ANY,
        ))
        # The calculator knows the prompt: it refuses numbers made up.
        tool = generate.call_args_list[0].kwargs["tool"]
        self.assertEqual(tool("<<1 - 10="), "?>>")
        self.assertIsNone(tool("no call"))
        self.assertIs(runtime.generation, default_generation)
        with self.assertRaises(TypeError):
            runtime.generate_text(123)
        with self.assertRaises(TypeError):
            runtime.generate_text("hello", generation={"temperature": 1})

    def test_generate_text_rejects_values_above_hard_limit(self):
        model = FakeModel()
        tokenizer = FakeTokenizer()
        runtime = InferenceRuntime(model, tokenizer, self.checkpoint_path, "cpu")
        excessive_generation = GenerationConfig(
            max_new_tokens=HARD_MAX_NEW_TOKENS + 1
        )

        with mock.patch.object(inference_module, "generate") as generate:
            with self.assertRaisesRegex(ValueError, str(HARD_MAX_NEW_TOKENS)):
                runtime.generate_text("hello", generation=excessive_generation)

        generate.assert_not_called()

    def test_bpe_checkpoint_uses_existing_loader(self):
        tokenizer = BPETokenizer()
        tokenizer.fit("abcabc", vocab_size=256)
        model = make_model(tokenizer.vocab_size)
        save_checkpoint(model, tokenizer, str(self.checkpoint_path))

        runtime = InferenceRuntime.from_checkpoint(self.checkpoint_path)

        self.assertEqual(runtime.info["tokenizer_type"], "bpe")
        self.assertEqual(runtime.info["vocab_size"], 256)

    def test_invalid_device_and_checkpoint_errors_are_controlled(self):
        with mock.patch.object(inference_module, "set_gpu") as set_backend:
            with self.assertRaises(ValueError):
                InferenceRuntime.from_checkpoint(self.checkpoint_path, device="tpu")
        set_backend.assert_not_called()

        with mock.patch.object(inference_module, "load_checkpoint") as loader:
            loader.side_effect = RuntimeError("GPU requested but unavailable")
            with self.assertRaisesRegex(RuntimeError, "GPU requested"):
                InferenceRuntime.from_checkpoint(self.checkpoint_path, device="gpu")
        loader.assert_not_called()

        empty_path = self.checkpoint_path / "missing"
        with self.assertRaises((OSError, ValueError)):
            InferenceRuntime.from_checkpoint(empty_path)

    def test_gpu_selection_error_does_not_attempt_checkpoint_load(self):
        with (
            mock.patch.object(
                inference_module,
                "set_gpu",
                side_effect=RuntimeError("GPU unavailable"),
            ),
            mock.patch.object(inference_module, "load_checkpoint") as loader,
        ):
            with self.assertRaisesRegex(RuntimeError, "GPU unavailable"):
                InferenceRuntime.from_checkpoint(self.checkpoint_path, device="gpu")
        loader.assert_not_called()

    def test_concurrent_calls_on_one_runtime_are_serialized(self):
        runtime = InferenceRuntime(
            FakeModel(), FakeTokenizer(), self.checkpoint_path, "cpu"
        )
        active_calls = 0
        maximum_active_calls = 0
        count_lock = threading.Lock()

        def slow_generate(*args, **kwargs):
            nonlocal active_calls, maximum_active_calls
            with count_lock:
                active_calls += 1
                maximum_active_calls = max(maximum_active_calls, active_calls)
            time.sleep(0.03)
            with count_lock:
                active_calls -= 1
            return "prompt completion"

        with mock.patch.object(inference_module, "generate", side_effect=slow_generate):
            threads = [
                threading.Thread(target=runtime.generate_text, args=("prompt",))
                for _ in range(2)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=2)

        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(maximum_active_calls, 1)

    def test_generation_queue_is_bounded_fifo_and_releases_slots_after_success(self):
        runtime = InferenceRuntime(
            FakeModel(), FakeTokenizer(), self.checkpoint_path, "cpu"
        )
        started = threading.Event()
        release = threading.Event()
        call_lock = threading.Lock()
        call_order = []

        def controlled_generate(model, tokenizer, prompt, **kwargs):
            with call_lock:
                call_order.append(prompt)
                first_call = len(call_order) == 1
            if first_call:
                started.set()
                if not release.wait(timeout=5):
                    raise TimeoutError("test generation was not released")
            return prompt + " completion"

        with mock.patch.object(
            inference_module, "generate", side_effect=controlled_generate
        ):
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=MAX_QUEUED_GENERATIONS + 2
            ) as pool:
                active = pool.submit(runtime.generate_text, "active")
                self.assertTrue(started.wait(timeout=2))
                queued = []
                for index in range(MAX_QUEUED_GENERATIONS):
                    queued.append(
                        pool.submit(runtime.generate_text, f"queued-{index}")
                    )
                    self.wait_for_queued_calls(runtime, index + 1)

                with self.assertRaises(GenerationQueueFullError):
                    runtime.generate_text("overflow")
                self.assertFalse(release.is_set())
                release.set()

                self.assertEqual(active.result(timeout=5), "active completion")
                self.assertEqual(
                    [future.result(timeout=5) for future in queued],
                    [f"queued-{index} completion" for index in range(MAX_QUEUED_GENERATIONS)],
                )

        self.assertEqual(
            call_order,
            ["active"] + [f"queued-{index}" for index in range(MAX_QUEUED_GENERATIONS)],
        )
        self.assertEqual(len(runtime._generation_waiters), 0)

    def test_generation_queue_releases_waiting_call_after_generation_error(self):
        runtime = InferenceRuntime(
            FakeModel(), FakeTokenizer(), self.checkpoint_path, "cpu"
        )
        started = threading.Event()
        release = threading.Event()
        calls = 0
        call_lock = threading.Lock()

        def fail_first_generate(*args, **kwargs):
            nonlocal calls
            with call_lock:
                calls += 1
                call_number = calls
            if call_number == 1:
                started.set()
                if not release.wait(timeout=5):
                    raise TimeoutError("test generation was not released")
                raise RuntimeError("controlled generation failure")
            return "recovered result"

        with mock.patch.object(
            inference_module, "generate", side_effect=fail_first_generate
        ):
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                failing = pool.submit(runtime.generate_text, "first")
                self.assertTrue(started.wait(timeout=2))
                waiting = pool.submit(runtime.generate_text, "second")
                self.wait_for_queued_calls(runtime, 1)
                release.set()

                with self.assertRaisesRegex(
                    RuntimeError, "controlled generation failure"
                ):
                    failing.result(timeout=5)
                self.assertEqual(waiting.result(timeout=5), "recovered result")

        self.assertEqual(calls, 2)
        self.assertEqual(len(runtime._generation_waiters), 0)

    def test_interrupted_waiter_is_removed_without_leaking_a_queue_place(self):
        runtime = InferenceRuntime(
            FakeModel(), FakeTokenizer(), self.checkpoint_path, "cpu"
        )
        started = threading.Event()
        release = threading.Event()

        def blocked_generate(*args, **kwargs):
            started.set()
            if not release.wait(timeout=5):
                raise TimeoutError("test generation was not released")
            return "active result"

        with mock.patch.object(
            inference_module, "generate", side_effect=blocked_generate
        ):
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                active = pool.submit(runtime.generate_text, "active")
                self.assertTrue(started.wait(timeout=2))

                with mock.patch.object(
                    runtime._generation_condition,
                    "wait",
                    side_effect=KeyboardInterrupt("simulated request interruption"),
                ):
                    with self.assertRaisesRegex(
                        KeyboardInterrupt, "simulated request interruption"
                    ):
                        runtime.generate_text("interrupted waiter")

                with runtime._generation_condition:
                    self.assertEqual(len(runtime._generation_waiters), 0)
                    self.assertTrue(runtime._generation_active)

                release.set()
                self.assertEqual(active.result(timeout=5), "active result")
                self.assertEqual(runtime.generate_text("after interruption"), "active result")

        with runtime._generation_condition:
            self.assertEqual(len(runtime._generation_waiters), 0)
            self.assertFalse(runtime._generation_active)

    def test_generation_lock_is_released_after_error_and_config_is_per_call(self):
        runtime = InferenceRuntime(
            FakeModel(),
            FakeTokenizer(),
            self.checkpoint_path,
            "cpu",
            GenerationConfig(max_new_tokens=5, temperature=0.0, top_k=2),
        )
        override = GenerationConfig(max_new_tokens=2, temperature=0.6, top_k=1)
        with mock.patch.object(
            inference_module,
            "generate",
            side_effect=[RuntimeError("temporary failure"), "prompt recovered"],
        ) as generate:
            with self.assertRaisesRegex(RuntimeError, "temporary failure"):
                runtime.generate_text("prompt", generation=override)
            self.assertEqual(runtime.generate_text("prompt"), "prompt recovered")

        self.assertEqual(generate.call_count, 2)
        self.assertEqual(generate.call_args_list[0].kwargs["max_new_tokens"], 2)
        self.assertEqual(generate.call_args_list[1].kwargs["max_new_tokens"], 5)
        self.assertEqual(runtime.generation, GenerationConfig(5, 0.0, 2))


if __name__ == "__main__":
    unittest.main()

