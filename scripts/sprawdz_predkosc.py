"""Ile tokenów model naprawdę generuje i jak szybko (bez API i bazy danych).

Użycie (z folderu projektu):
    python scripts/sprawdz_predkosc.py checkpoints/MiniGPTv3_SFT
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minigpt.conversation import extract_assistant_response, format_history  # noqa: E402
from minigpt.generation.generator import generate  # noqa: E402
from minigpt.serialization.checkpoint import load_checkpoint  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/MiniGPTv3_SFT"
started = time.perf_counter()
model, tokenizer = load_checkpoint(path)
print(f"Checkpoint: {path} (wczytanie {time.perf_counter() - started:.1f} s)")
print(f"Kontekst: {model.context_length}, warstwy: {len(model.blocks)}")

history = [
    ["Hej, jak się masz?", "Miło, że pytasz! U mnie wszystko w porządku. Co u Ciebie?"],
    ["u mnie też w porządku", None],
]
prompt = format_history(history)
for attempt in range(1, 4):
    trace = []
    started = time.perf_counter()
    generated = generate(
        model, tokenizer, prompt, max_new_tokens=96,
        temperature=0.7, top_k=40, repetition_penalty=1.3, trace=trace,
    )
    seconds = time.perf_counter() - started
    answer = extract_assistant_response(generated, prompt)
    print(f"\nPróba {attempt}: {len(trace)} tokenów w {seconds:.2f} s "
          f"= {len(trace) / seconds:.1f} tok/s")
    print(f"  pokazana odpowiedź: {answer!r}")
    print(f"  cały wygenerowany tekst: {generated[len(prompt):]!r}")
