import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minigpt.data import sft_files

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class SftFilesTests(unittest.TestCase):
    def test_all_data_is_in_the_sft_data_folder(self):
        folder = PROJECT_ROOT / "sft_data"
        self.assertEqual(sft_files.sft_data_dir(), folder)
        for name in (
            "my_sft.jsonl",
            "rozmowy/krotkie.txt",
            "rozmowy/odpowiedzi_na_odpowiedz.txt",
            "wiedza/kraje.txt",
            "wiedza/fakty.txt",
        ):
            self.assertTrue((folder / name).is_file(), name)
        self.assertGreaterEqual(len(list((folder / "sytuacje").glob("*.txt"))), 8)

    def test_comments_are_skipped_and_text_is_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "a.txt").write_text(
                "# opis\nA | B\n  # wcięty komentarz\n\nC | D\n", encoding="utf-8"
            )
            with mock.patch.dict(os.environ, {"MINIGPT_SFT_DATA": folder}):
                self.assertEqual(sft_files.read_table("a.txt"), "A | B\n\nC | D")

    def test_missing_file_names_the_folder(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            mock.patch.dict(os.environ, {"MINIGPT_SFT_DATA": folder}),
            self.assertRaisesRegex(FileNotFoundError, "sft_data"),
        ):
            sft_files.read_table("brak.txt")


if __name__ == "__main__":
    unittest.main()
