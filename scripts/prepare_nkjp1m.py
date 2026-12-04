import gzip
import json
import urllib.request
from pathlib import Path


BASE_URL = "https://huggingface.co/datasets/ipipan/nkjp1m/resolve/main/"
DATA_DIR = Path(__file__).resolve().parents[1] / "datasets"
ARCHIVE_PATH = DATA_DIR / "nkjp1m_train.jsonl.gz"
OUTPUT_PATH = DATA_DIR / "nkjp1m_train.txt"


def download_archive():
    if ARCHIVE_PATH.exists():
        return

    url = BASE_URL + "nkjp1m_train.jsonl.gz?download=true"
    request = urllib.request.Request(url, headers={"User-Agent": "MiniGPT-NKJP1M-converter/1.0"})
    with urllib.request.urlopen(request) as response, ARCHIVE_PATH.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            output.write(chunk)


def sentence_from_record(record):
    tokens = record.get("tokens", [])
    no_space_before = record.get("nps", [])

    if len(tokens) != len(no_space_before):
        return ""

    return "".join(
        ("" if index == 0 or no_space_before[index] else " ") + token
        for index, token in enumerate(tokens)
    )


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    download_archive()

    sentence_count = 0
    with gzip.open(ARCHIVE_PATH, "rt", encoding="utf-8") as source, OUTPUT_PATH.open(
        "w", encoding="utf-8", newline="\n"
    ) as output:
        for line in source:
            record = json.loads(line)
            sentence = sentence_from_record(record).strip()
            if sentence:
                output.write(sentence + "\n")
                sentence_count += 1

    attribution = DATA_DIR / "nkjp1m_attribution.txt"
    attribution.write_text(
        "Źródło: NKJP1M-SGJP, Narodowy Korpus Języka Polskiego, IPI PAN.\n"
        "Licencja: Creative Commons Attribution 4.0 International (CC BY 4.0).\n"
        "Dane pobrano z https://huggingface.co/datasets/ipipan/nkjp1m\n",
        encoding="utf-8",
    )
    print(f"Zapisano {sentence_count} zdań do: {OUTPUT_PATH}")
    print(f"Informacja o źródle i licencji: {attribution}")


if __name__ == "__main__":
    main()
