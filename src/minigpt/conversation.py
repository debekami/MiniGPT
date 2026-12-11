from minigpt.tokenizer.special import escape_special
from minigpt.tools.calculator import strip_calls

_ANSWER_END_MARKERS = ("\n<|user|>:", "\nUżytkownik:", "\nTy >")


def format_history(history):
    """Format the CLI/API user-assistant turns as the model prompt."""
    parts = []
    for user_message, assistant_message in history:
        # Messages can never form a role token (minigpt.tokenizer.special).
        parts.append(f"<|user|>: {escape_special(user_message)}\n<|assistant|>:")
        if assistant_message is not None:
            parts.append(f" {escape_special(assistant_message)}\n")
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
    for marker in _ANSWER_END_MARKERS:
        answer = answer.split(marker, 1)[0]
    # Calculator calls are the model's working, not part of the answer.
    return strip_calls(answer).strip()


def visible_partial_answer(text: str) -> str:
    """Return the part of an unfinished answer that is safe to show already.

    Text shown once is never taken back: a possible beginning of an end marker
    and an incomplete character wait for the tokens that decide what they are.
    """
    for marker in _ANSWER_END_MARKERS:
        text = text.split(marker, 1)[0]
    text = strip_calls(text, partial=True)
    text = text.rstrip("\ufffd")
    for size in range(max(map(len, _ANSWER_END_MARKERS)) - 1, 0, -1):
        if len(text) >= size and any(
            marker.startswith(text[-size:]) for marker in _ANSWER_END_MARKERS
        ):
            text = text[:-size]
            break
    return text.strip()
