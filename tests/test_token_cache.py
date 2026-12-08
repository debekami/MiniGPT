import tempfile
import unittest
from pathlib import Path

import numpy as np

from train_model import load_token_cache, save_token_cache


class TokenCacheTests(unittest.TestCase):
    def test_roundtrip_memmap_and_train_validation_lengths(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokens_sample.bin"
            save_token_cache(path, [1, 257, 12], [4, 5], vocab_size=300)
            train, validation = load_token_cache(path, vocab_size=300)
            self.assertIsInstance(train.base, np.memmap)
            self.assertEqual(train.tolist(), [1, 257, 12])
            self.assertEqual(validation.tolist(), [4, 5])
            train._mmap.close()

    def test_empty_parts_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokens_empty.bin"
            save_token_cache(path, [], [2, 3], vocab_size=10)
            train, validation = load_token_cache(path, vocab_size=10)
            self.assertEqual(train.tolist(), [])
            self.assertEqual(validation.tolist(), [2, 3])

    def test_rejects_out_of_vocab_and_uint16_overflow_before_write(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokens_invalid.bin"
            with self.assertRaises(ValueError):
                save_token_cache(path, [10], [], vocab_size=10)
            self.assertFalse(path.exists())
            with self.assertRaises(ValueError):
                save_token_cache(path, [65536], [], vocab_size=70000)
            self.assertFalse(path.exists())

    def test_rejects_truncated_or_malformed_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokens_bad.bin"
            save_token_cache(path, [1, 2], [3], vocab_size=10)
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                load_token_cache(path, vocab_size=10)

    def test_rejects_cached_id_outside_current_vocab(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokens_vocab.bin"
            save_token_cache(path, [1, 9], [], vocab_size=10)
            with self.assertRaises(ValueError):
                load_token_cache(path, vocab_size=9)


if __name__ == "__main__":
    unittest.main()
