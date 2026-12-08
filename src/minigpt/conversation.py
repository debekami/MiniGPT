def format_history(history):
    """Format the CLI/API user-assistant turns as the model prompt."""
    parts = []
    for user_message, assistant_message in history:
        parts.append(f"<|user|>: {user_message}\n<|assistant|>:")
        if assistant_message is not None:
            parts.append(f" {assistant_message}\n")
    return "".join(parts)


def fit_history_to_context(history, tokenizer, context_length: int) -> str | None:
    """Trim oldest complete turns and return a prompt that fits the context.

    ``history`` uses the existing ``[user_text, assistant_text_or_none]``
    representation and is shortened in place, matching the CLI behavior.
    The current unanswered user turn is never removed by this function.
    """
    prompt = format_history(history)
    token_count = len(tokenizer.encode(prompt))

    while token_count > context_length:
        if len(history) <= 1 or history[0][1] is None:
            break
        history.pop(0)
        prompt = format_history(history)
        token_count = len(tokenizer.encode(prompt))

    if token_count > context_length:
        return None
    return prompt


def extract_assistant_response(generated: str, prompt: str) -> str:
    """Extract the assistant portion using the established CLI rules."""
    answer = generated[len(prompt):]
    for marker in ("\n<|user|>:", "\nUżytkownik:", "\nTy >"):
        answer = answer.split(marker, 1)[0]
    return answer.strip()
