"""Corpus building on tiny fake documents. No network, no model training."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import train_model
from minigpt.data import corpus as corpus_module
from minigpt.data.corpus import prepare_corpus, split_documents
from minigpt.data.dataset import TextDataset

ROWS = [
    {"document_id": f"d{i}", "text": f"Ala ma kota numer {i}. Kot ma Alę i psa. " * 3}
    for i in range(200)
]


class CorpusTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "corpus"
        self.opened = 0

    def documents(self):
        self.opened += 1
        return split_documents(ROWS, 42, 1000)

    def prepare(self, documents=None, **changes):
        options = dict(settings={"dataset": "test"}, vocab_size=300,
                       train_tokens=2000, val_tokens=200, tokenizer_characters=3000)
        options.update(changes)
        with contextlib.redirect_stdout(io.StringIO()):
            result = prepare_corpus(self.path, documents or self.documents, **options)
        # Windows cannot delete a mapped file, so the map is closed at the end.
        self.addCleanup(result.train_tokens._mmap.close)
        return result

    def expected(self, tokenizer, validation, limit):
        tokens = []
        for is_validation, text in split_documents(ROWS, 42, 1000):
            if is_validation == validation:
                tokens += tokenizer.encode(text) + [tokenizer.eos_id]
        return tokens[:limit]

    def test_validation_rate_is_configurable_and_deterministic(self):
        rows = [{"text": f"dokument {i}", "document_id": str(i)} for i in range(5000)]
        tenth = [v for v, _ in split_documents(rows, 42, 1000)]
        rare = [v for v, _ in split_documents(rows, 42, 1000, validation_every=1000)]
        self.assertAlmostEqual(sum(tenth) / len(rows), 0.1, delta=0.02)
        self.assertLess(sum(rare), 20)
        self.assertEqual(rare, [v for v, _ in split_documents(rows, 42, 1000, 1000)])
        with self.assertRaises(ValueError):
            list(split_documents(rows, 42, 1000, validation_every=1))

    def test_tokens_match_documents_with_eos(self):
        result = self.prepare()
        for tokens, validation, limit in (
            (result.train_tokens, False, 2000), (result.val_tokens, True, 200)
        ):
            self.assertEqual(
                tokens.tolist(), self.expected(result.tokenizer, validation, limit)
            )
        self.assertIsInstance(result.train_tokens, np.memmap)

    def test_write_buffer_size_does_not_matter(self):
        first = self.prepare()
        self.path = self.path.with_name("other")
        with (
            mock.patch.object(corpus_module, "_WRITE_BUFFER_TOKENS", 7),
            mock.patch.object(corpus_module, "_PROGRESS_TOKENS", 100),
        ):
            second = self.prepare()
        self.assertEqual(first.train_tokens.tolist(), second.train_tokens.tolist())
        self.assertEqual(first.digest, second.digest)

    def test_finished_corpus_is_reused_without_opening_the_stream(self):
        first = self.prepare()
        second = self.prepare()
        third = self.prepare(tokenizer=first.tokenizer)
        self.assertEqual(self.opened, 1)
        self.assertEqual({first.digest, second.digest, third.digest}, {first.digest})

    def test_interrupted_build_is_not_mistaken_for_a_finished_one(self):
        def broken():
            for index, item in enumerate(self.documents()):
                if index == 60:
                    raise ConnectionError
                yield item

        with self.assertRaises(ConnectionError):
            self.prepare(broken, train_tokens=10**6)
        names = {p.name for p in self.path.iterdir()}
        self.assertEqual(names, {"tokenizer.json"})
        tokenizer_file = (self.path / "tokenizer.json").read_bytes()
        self.prepare()
        self.assertEqual((self.path / "tokenizer.json").read_bytes(), tokenizer_file)

    def test_longer_corpus_starts_with_the_shorter_one(self):
        short = self.prepare().train_tokens.tolist()
        tokenizer = corpus_module.load_matching_tokenizer(self.path, 300)
        self.path = self.path.with_name("longer")
        longer = self.prepare(train_tokens=4000, tokenizer=tokenizer)
        self.assertEqual(longer.train_tokens[:2000].tolist(), short)

    def test_small_dataset_warns_but_works(self):
        result = self.prepare(train_tokens=10**7)
        self.assertEqual(
            result.train_tokens.tolist(), self.expected(result.tokenizer, False, None)
        )

    def test_windows_cover_every_token_once_without_copying(self):
        tokens = np.arange(41, dtype=np.uint16)
        dataset = TextDataset(tokens, 8, stride=8)
        self.assertIs(dataset.tokens, tokens)
        targets = []
        for index in range(len(dataset)):
            x, y = dataset[index]
            self.assertEqual((x.dtype, y.dtype), (np.int64, np.int64))
            np.testing.assert_array_equal(x + 1, y)
            targets += y.tolist()
        self.assertEqual(targets, list(range(1, 41)))

    def test_prepare_mode_never_touches_the_gpu(self):
        with (
            mock.patch.object(train_model, "set_gpu") as set_gpu,
            mock.patch.object(train_model, "prepare_data") as prepare,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            train_model.main(["prepare"])
        prepare.assert_called_once_with()
        set_gpu.assert_not_called()


if __name__ == "__main__":
    unittest.main()
