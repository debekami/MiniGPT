from pathlib import Path
text = Path("datasets/corpus.txt").read_text(encoding="utf-8").lower()
print(f"Rozmiar: {len(text)} znaków")
print(f"Linie: {text.count(chr(10))}")
print(f"Linki http: {text.count('http')}")
print(f"Wolne lektury: {text.count('wolnelektury')}")

lines = text.split("\n")
print(f"Unikalne linie: {len(set(lines))} / {len(lines)}")

from collections import Counter
import re

paragraphs = re.split(r"\n\s*\n", text)
paragraphs = [
    re.sub(r"\s+", " ", p).strip().casefold()
    for p in paragraphs
]
paragraphs = [p for p in paragraphs if p]

counts = Counter(paragraphs)
duplicates = [(p, n) for p, n in counts.items() if n > 1]

print(f"Akapitów: {len(paragraphs)}")
print(f"Powtarzających się akapitów: {len(duplicates)}")

for paragraph, count in duplicates[:10]:
    print(f"\n{count}× {paragraph[:200]}")