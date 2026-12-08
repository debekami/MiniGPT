import random
import unittest

from minigpt.tokenizer.bpe import BPETokenizer, merge_pair


def reference_encode(tokenizer, text):
    tokens = list(text.encode("utf-8"))
    for new_id, pair in tokenizer.merges.items():
        tokens = merge_pair(tokens, pair, new_id)
    return tokens


class BPETokenizerTests(unittest.TestCase):
    def make_tokenizer(self):
        tokenizer = BPETokenizer()
        tokenizer.fit(
            "abababab abcabcabc polski tekst zażółć gęślą jaźń "
            "aaaaa aaaaaa ababa abababa",
            vocab_size=300,
        )
        return tokenizer

    def test_exact_compatibility_for_representative_and_overlapping_text(self):
        tokenizer = self.make_tokenizer()
        samples = [
            "", "a", "abababab", "abcabcabc", "polski tekst",
            "zażółć gęślą jaźń", "tekst tekst tekst", "🙂🚀",
            "aaaaaaa", "ababababa", "abababab abcabcabc polski tekst zażółć gęślą jaźń",
        ]
        for sample in samples:
            with self.subTest(sample=sample):
                self.assertEqual(tokenizer.encode(sample), reference_encode(tokenizer, sample))

    def test_random_texts_match_old_reference(self):
        tokenizer = self.make_tokenizer()
        rng = random.Random(731)
        alphabet = "abcxyz  !?ąęłó🙂"
        for case in range(250):
            sample = "".join(rng.choice(alphabet) for _ in range(rng.randrange(100)))
            with self.subTest(case=case):
                self.assertEqual(tokenizer.encode(sample), reference_encode(tokenizer, sample))

    def test_decode_roundtrip_and_legacy_serialization(self):
        tokenizer = self.make_tokenizer()
        sample = "Polskie znaki: ąęćłńóśźż 🙂🚀 " * 4
        encoded = tokenizer.encode(sample)
        self.assertEqual(tokenizer.decode(encoded), sample)
        restored = BPETokenizer.load(tokenizer.save())
        self.assertEqual(restored.encode(sample), reference_encode(restored, sample))
        self.assertEqual(restored.save(), tokenizer.save())


if __name__ == "__main__":
    unittest.main()
