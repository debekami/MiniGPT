"""Ask a checkpoint fixed questions and score the answers.

    python -m minigpt.evaluation --checkpoint checkpoints/MiniGPTv2_SFT

Conversation answers pass when they contain one of the expected word stems,
none of the rejected ones ("reject": e.g. "gratulacje" to "I am sad") and are
short, finished and not a loop. An expected stem that is already in the
question does not count, because repeating the question is no answer;
"echo": true allows it (e.g. "make a sentence with the word 'cat'"), and
"min_words" asks for at least that many words. That catches nonsense but not every bad
sentence, so the saved report with all answers is worth reading. Arithmetic is scored exactly, on
calculations that fine-tuning never shows the model.

``--effort low medium high`` scores the checkpoint once per Best-of-N level
(minigpt.generation.best_of_n), each with its own report and its own rows in
history.csv ("low" under the plain name, as before; the others as
"name@medium", "name@high"), so a v2/v3 comparison compares the same level.
Sampling starts from a fixed seed for every level: the same model at the
same level always gets the same score.
"""
import argparse
import csv
import json
import re
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from minigpt.conversation import extract_assistant_response, format_history
from minigpt.data.math_sft import compute, is_held_out
from minigpt.generation.best_of_n import EFFORTS, parse_effort_samples
from minigpt.tools.calculator import CALL_START

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_QUESTIONS = PROJECT_ROOT / "evaluation" / "questions.jsonl"
DEFAULT_REPORTS = PROJECT_ROOT / "runs" / "evaluation"
MATH_PER_GROUP = 20
# A simple question deserves a short answer; rambling on is a failure too.
MAX_ANSWER_CHARACTERS = 160


def build_math_questions():
    """The same held-out calculations every time."""
    import random

    groups = (
        ("matematyka: + i - do 20", "+-", 20),
        ("matematyka: + i - do 100", "+-", 100),
        ("matematyka: + i - do 1000", "+-", 1000),
        ("matematyka: tabliczka", "*/", 10),
    )
    rng = random.Random(2026)
    questions = []
    for category, signs, limit in groups:
        seen = set()
        while len(seen) < MATH_PER_GROUP:
            sign = signs[len(seen) % 2]
            if sign in "+-":
                # Subtract within the same range as the additions.
                a, b = rng.randint(limit // 10, limit), rng.randint(1, limit)
                if sign == "-":
                    a, b = max(a, b), min(a, b)
                if not is_held_out(sign, a, b):
                    continue
            else:
                a, b = rng.randint(2, 10), rng.randint(2, 10)
                if sign == "/":
                    a *= b
            if (sign, a, b) in seen:
                continue
            seen.add((sign, a, b))
            questions.append({
                "category": category,
                "prompt": f"Ile to {a} {sign} {b}?",
                "number": compute(sign, a, b),
            })
    return questions


def load_questions(path):
    with Path(path).open(encoding="utf-8") as questions_file:
        questions = [json.loads(line) for line in questions_file if line.strip()]
    return questions + build_math_questions()


def is_loop(answer: str) -> bool:
    """True when the answer keeps repeating one to three words."""
    words = re.findall(r"\w+", answer.casefold())
    for size in (1, 2, 3):
        for start in range(len(words) - 3 * size + 1):
            part = words[start:start + size]
            if words[start:start + 3 * size] == part * 3:
                return True
    return False


def score_answer(question, answer: str, finished: bool = True) -> bool:
    if "number" in question:
        # The result ends a calculation; a remark may follow it.
        numbers = re.findall(r"=\s*(-?\d+)", answer) or re.findall(r"-?\d+", answer)
        return bool(numbers) and int(numbers[0]) == question["number"]
    text = answer.casefold()
    expect = question["expect"]
    if not question.get("echo"):
        prompt = question.get("prompt", "").casefold()
        expect = [stem for stem in expect if not _contains_any(prompt, [stem])]
    found = _contains_any(text, expect)
    if len(re.findall(r"\w+", answer)) < question.get("min_words", 1):
        found = False
    rejected = _contains_any(text, question.get("reject", ()))
    return (
        found and not rejected and finished
        and len(answer) <= MAX_ANSWER_CHARACTERS and not is_loop(answer)
    )


def _contains_any(text, stems):
    # Stems match at the start of a word, so "pa" does not match "lampa".
    return any(
        re.search(rf"(?<!\w){re.escape(stem.casefold())}", text)
        if stem[0].isalnum() else stem in text
        for stem in stems
    )


def evaluate(ask, questions):
    results = []
    for question in questions:
        answer, finished = ask(question["prompt"])
        results.append({**question, "answer": answer,
                        "passed": score_answer(question, answer, finished)})
    return results


def summarize(results):
    groups = defaultdict(list)
    for result in results:
        groups[result["category"]].append(result["passed"])
    return {name: (sum(passed), len(passed)) for name, passed in groups.items()}


def save_report(directory, name, results, summary):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now()
    report = directory / f"{name}-{stamp:%Y%m%d-%H%M%S}.txt"
    lines = [f"{name}, {stamp:%Y-%m-%d %H:%M}", ""]
    for category in summary:
        good, total = summary[category]
        lines.append(f"== {category}: {good}/{total}")
        for result in results:
            if result["category"] == category:
                mark = "OK " if result["passed"] else "-- "
                lines.append(f"{mark}{result['prompt']}  ->  {result['answer']!r}")
        lines.append("")
    report.write_text("\n".join(lines), encoding="utf-8")

    history = directory / "history.csv"
    is_new = not history.exists()
    with history.open("a", encoding="utf-8", newline="") as history_file:
        writer = csv.writer(history_file)
        if is_new:
            writer.writerow(["date", "model", "category", "passed", "total"])
        for category, (good, total) in summary.items():
            writer.writerow([f"{stamp:%Y-%m-%d %H:%M}", name, category, good, total])
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Ocena checkpointu MiniGPT.")
    parser.add_argument("--checkpoint", required=True, help="Katalog checkpointu")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--questions", default=DEFAULT_QUESTIONS)
    parser.add_argument("--reports", default=DEFAULT_REPORTS)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument(
        "--effort",
        nargs="+",
        choices=EFFORTS,
        default=["low"],
        help="Poziomy Best-of-N do oceny, np. --effort low medium high",
    )
    parser.add_argument(
        "--effort-samples",
        default="1,4,16",
        help="Liczba prób dla low,medium,high (domyślnie: 1,4,16)",
    )
    parser.add_argument("--seed", type=int, default=2026,
                        help="Ziarno losowania prób (to samo dla każdego poziomu)")
    args = parser.parse_args(argv)
    try:
        effort_samples = parse_effort_samples(args.effort_samples)
    except ValueError as error:
        parser.error(f"--effort-samples: {error}")

    from minigpt.runtime import GenerationConfig, InferenceRuntime

    # Temperature 0: the same model always gets the same score. With more
    # than one sample it becomes the Best-of-N temperature (and the seed
    # keeps the score repeatable).
    runtime = InferenceRuntime.from_checkpoint(
        args.checkpoint,
        device=args.device,
        generation=GenerationConfig(args.max_new_tokens, temperature=0.0),
        effort_samples=effort_samples,
    )

    # Old Windows consoles cannot print every character the model may write.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    name = Path(args.checkpoint).resolve().name
    questions = load_questions(args.questions)
    totals = {}
    for effort in dict.fromkeys(args.effort):
        totals[effort] = run_level(
            runtime, questions, name, effort, effort_samples[effort], args
        )
    if len(totals) > 1:
        print(f"\nPorównanie poziomów ({name}):")
        for effort, (good, total, seconds) in totals.items():
            print(
                f"  {effort:<7} N={effort_samples[effort]:<3} {good:>3}/{total:<3} "
                f"{good / total:>5.0%}  {seconds:>6.0f} s"
            )


def report_name(name: str, effort: str) -> str:
    """"low" keeps the plain name, so earlier history rows stay comparable."""
    return name if effort == "low" else f"{name}@{effort}"


def run_level(runtime, questions, name, effort, samples, args):
    """Score every question at one effort level; return (passed, total, seconds)."""
    import numpy as np

    from minigpt.runtime import GenerationConfig

    generation = GenerationConfig(args.max_new_tokens, temperature=0.0, effort=effort)
    calculator_calls = []
    methods = defaultdict(int)

    def ask(message):
        prompt = format_history([[message, None]])
        selection = {}
        generated = runtime.generate_text(
            prompt, generation=generation, selection=selection
        )
        methods[selection.get("method", "single")] += 1
        if CALL_START in generated[len(prompt):]:
            calculator_calls.append(message)
        # An answer cut off by the token limit did not end by itself.
        length = len(runtime.tokenizer.encode(generated[len(prompt):]))
        return (
            extract_assistant_response(generated, prompt),
            length < args.max_new_tokens,
        )

    np.random.seed(args.seed)
    started = time.perf_counter()
    results = evaluate(ask, questions)
    seconds = time.perf_counter() - started
    summary = summarize(results)
    label = report_name(name, effort)
    print(f"\nOcena: {label} (effort {effort}, {samples} "
          f"{'próba' if samples == 1 else 'prób'} na pytanie)")
    for category, (good, total) in summary.items():
        print(f"  {category:<28} {good:>3}/{total:<3} {good / total:>5.0%}")
    good = sum(item[0] for item in summary.values())
    print(f"  {'RAZEM':<28} {good:>3}/{len(results):<3} {good / len(results):>5.0%}")
    print(f"  Kalkulator użyty w {len(calculator_calls)} odpowiedziach.")
    if samples > 1:
        print(
            f"  Wybór: większością głosów {methods['majority']}, "
            f"prawdopodobieństwem {methods['likelihood']}."
        )
    report = save_report(args.reports, label, results, summary)
    print(f"Czas: {seconds:.0f} s. Wszystkie odpowiedzi: {report}")
    return good, len(results), seconds


if __name__ == "__main__":
    main()
