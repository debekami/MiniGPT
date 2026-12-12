import argparse
from pathlib import Path

from minigpt.conversation import (
    extract_assistant_response,
    fit_history_to_context,
    format_history,
)


DEFAULT_CHECKPOINT = "checkpoints/MiniGPTv2_SFT"


def build_parser():
    parser = argparse.ArgumentParser(
        prog="minigpt",
        description="Interaktywny czat z lokalnym checkpointem MiniGPT.",
    )
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
        help=f"Katalog checkpointu (domyślnie: {DEFAULT_CHECKPOINT})",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "gpu"),
        default="cpu",
        help="Urządzenie obliczeniowe (domyślnie: cpu)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=96,
        help="Maksymalna liczba generowanych tokenów",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Temperatura losowania; 0 oznacza wybór najbardziej prawdopodobnego tokenu",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Losowanie spośród maksymalnie K najbardziej prawdopodobnych tokenów",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help=(
            "Losowanie z najmniejszego zbioru tokenów o łącznym "
            "prawdopodobieństwie >= P, np. 0.9 (działa przy --temperature > 0)"
        ),
    )
    parser.add_argument(
        "--effort",
        choices=("low", "medium", "high"),
        default="low",
        help=(
            "Best-of-N: low = 1 odpowiedź, medium i high = najlepsza z kilku "
            "(domyślnie 4 i 16, zob. --effort-samples); kosztuje N razy więcej czasu"
        ),
    )
    parser.add_argument(
        "--effort-samples",
        default="1,4,16",
        help="Liczba prób dla low,medium,high (domyślnie: 1,4,16)",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.3,
        help="Kara za powtarzanie tokenów; 1 wyłącza (domyślnie: 1.3)",
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens musi być większe od zera")
    if args.temperature < 0:
        parser.error("--temperature nie może być ujemne")
    if args.top_k <= 0:
        parser.error("--top-k musi być większe od zera")
    if args.top_p is not None and not 0 < args.top_p <= 1:
        parser.error("--top-p musi być w przedziale (0, 1]")
    if not 1 <= args.repetition_penalty < float("inf"):
        parser.error("--repetition-penalty musi wynosić co najmniej 1")
    from minigpt.generation.best_of_n import parse_effort_samples

    try:
        effort_samples = parse_effort_samples(args.effort_samples)
    except ValueError as error:
        parser.error(f"--effort-samples: {error}")

    checkpoint_path = Path(args.checkpoint)
    required_files = ("config.json", "tokenizer.json", "weights.npz")
    missing_files = [
        filename
        for filename in required_files
        if not (checkpoint_path / filename).is_file()
    ]
    if missing_files:
        parser.error(
            f"Checkpoint {checkpoint_path} jest niekompletny lub nie istnieje. "
            f"Brak plików: {', '.join(missing_files)}. "
            "Utwórz checkpoint przez trening albo podaj właściwy katalog "
            "opcją --checkpoint."
        )

    try:
        from minigpt.runtime import GenerationConfig, InferenceRuntime

        runtime = InferenceRuntime.from_checkpoint(
            checkpoint_path,
            device=args.device,
            generation=GenerationConfig(
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                effort=args.effort,
            ),
            effort_samples=effort_samples,
        )
    except RuntimeError as error:
        parser.error(str(error))
    except (OSError, ValueError, KeyError) as error:
        parser.error(f"Nie udało się wczytać checkpointu: {error}")

    runtime_info = runtime.info

    print("MiniGPT — tryb rozmowy")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Urządzenie: {'GPU (CuPy)' if args.device == 'gpu' else 'CPU (NumPy)'}")
    print(f"Parametry: {runtime_info['parameter_count']:,}")
    print(
        f"Kontekst: {runtime_info['context_length']} tokenów | "
        f"Słownik: {runtime_info['vocab_size']}"
    )
    samples = effort_samples[args.effort]
    if samples > 1:
        print(f"Effort: {args.effort} (najlepsza z {samples} odpowiedzi)")
    print("Wpisz /help, aby zobaczyć polecenia. Historia działa do końca sesji.")

    history = []
    while True:
        try:
            message = input("\nTy > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nDo widzenia.")
            break

        if not message:
            continue
        if message.lower() in {"/exit", "/quit", "exit", "quit", "wyjście"}:
            print("Do widzenia.")
            break
        if message.lower() == "/help":
            print("Wpisz wiadomość, /help lub /exit.")
            continue

        history.append([message, None])
        prompt = fit_history_to_context(
            history,
            runtime.tokenizer,
            runtime_info["context_length"],
        )
        if prompt is None:
            history.pop()
            print(
                "Wiadomość jest za długa i nie mieści się w kontekście modelu. "
                "Skróć ją i spróbuj ponownie."
            )
            continue

        try:
            generated = runtime.generate_text(prompt)
        except (KeyError, ValueError) as error:
            history.pop()
            print(f"Nie udało się wygenerować odpowiedzi: {error}")
            continue

        answer = extract_assistant_response(generated, prompt)
        history[-1][1] = answer
        print(f"Asystent > {answer or '(brak odpowiedzi)'}")


if __name__ == "__main__":
    main()
