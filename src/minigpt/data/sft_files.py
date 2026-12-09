"""Where the fine-tuning data lives: the ``sft_data/`` folder of the project.

Everything written by hand (conversations, situations, facts) is kept there
as plain text, so it can be read and extended without touching the code.
The code in ``minigpt.data`` only turns it into training rows. Lines that
start with "#" are comments. MINIGPT_SFT_DATA points to another folder.
"""
import os
from functools import cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def sft_data_dir() -> Path:
    return Path(os.environ.get("MINIGPT_SFT_DATA", PROJECT_ROOT / "sft_data"))


@cache
def _read(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(
            f"Brak pliku danych SFT: {path}. Dane leżą w folderze sft_data/ "
            "projektu (albo w folderze z MINIGPT_SFT_DATA)."
        )
    lines = path.read_text(encoding="utf-8").splitlines()
    return "\n".join(line for line in lines if not line.lstrip().startswith("#"))


def read_table(relative: str) -> str:
    """Text of a file in sft_data/ without its comment lines."""
    return _read(sft_data_dir() / relative)
