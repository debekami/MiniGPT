import argparse
from pathlib import Path


DEFAULT_CHECKPOINT = "checkpoints/gollem-corpus-16b-pl_sft"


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
        default=0.7,
        help="Temperatura losowania; 0 oznacza wybór najbardziej prawdopodobnego tokenu",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Losowanie spośród maksymalnie K najbardziej prawdopodobnych tokenów",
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

    from minigpt.autograd.xp import set_gpu

    try:
        set_gpu(args.device == "gpu")
    except RuntimeError as error:
        parser.error(str(error))

    from minigpt.generation.generator import generate
    from minigpt.serialization.checkpoint import load_checkpoint

    try:
        model, tokenizer = load_checkpoint(str(checkpoint_path))
    except (OSError, ValueError, KeyError) as error:
        parser.error(f"Nie udało się wczytać checkpointu: {error}")

    model.set_training(False)
    top_k = min(args.top_k, tokenizer.vocab_size)
    parameter_count = sum(parameter.data.size for parameter in model.parameters())

    print("MiniGPT — tryb rozmowy")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Urządzenie: {'GPU (CuPy)' if args.device == 'gpu' else 'CPU (NumPy)'}")
    print(f"Parametry: {parameter_count:,}")
    print(f"Kontekst: {model.context_length} tokenów | Słownik: {tokenizer.vocab_size}")
    print("Wpisz /help, aby zobaczyć polecenia. Każda wiadomość jest osobnym promptem.")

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

        prompt = f"Użytkownik: {message}\nAsystent:"
        try:
            generated = generate(
                model,
                tokenizer,
                prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=top_k,
            )
        except (KeyError, ValueError) as error:
            print(f"Nie udało się wygenerować odpowiedzi: {error}")
            continue

        answer = generated[len(prompt):]
        for marker in ("\nUżytkownik:", "\nTy >"):
            answer = answer.split(marker, 1)[0]
        answer = answer.strip()
        print(f"Asystent > {answer or '(brak odpowiedzi)'}")


if __name__ == "__main__":
    main()
