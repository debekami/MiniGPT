from minigpt.tokenizer.special import USER, escape_special
from minigpt.tools.calculator import _CALL, strip_calls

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


def answer_token_details(tokenizer, trace, answer: str) -> list[dict] | None:
    """Split the shown answer into the tokens that wrote it.

    ``trace`` holds the generator's entries for the whole continuation
    (minigpt.generation.generator.trace_entry). The answer is cut and cleaned
    the same way as in ``extract_assistant_response``; every character keeps
    the token that wrote it. Returns pieces {"text", "p", "top"} whose texts
    make up ``answer`` exactly, or None when they cannot be matched.
    A character split over two tokens belongs to the one that completes it.
    """
    ids = [entry["id"] for entry in trace]
    text, owners = "", []
    for index in range(len(ids)):
        decoded = tokenizer.decode(ids[: index + 1])
        if index < len(ids) - 1:
            decoded = decoded.rstrip("�")
        if not decoded.startswith(text):
            return None
        owners += [index] * (len(decoded) - len(text))
        text = decoded

    cut = min((text.find(m) for m in _ANSWER_END_MARKERS if m in text), default=len(text))
    keep = list(range(cut))
    hidden = {i for match in _CALL.finditer(text[:cut]) for i in range(*match.span())}
    keep = [i for i in keep if i not in hidden]
    while keep and text[keep[0]].isspace():
        keep.pop(0)
    while keep and text[keep[-1]].isspace():
        keep.pop()
    if "".join(text[i] for i in keep) != answer:
        return None

    pieces: list[dict] = []
    for i in keep:
        owner = owners[i]
        if pieces and pieces[-1]["owner"] == owner:
            pieces[-1]["text"] += text[i]
            continue
        entry = trace[owner]
        pieces.append({
            "owner": owner,
            "text": text[i],
            "p": entry["p"],
            "top": [[_token_label(tokenizer, token), p] for token, p in entry["top"]],
        })
    for piece in pieces:
        del piece["owner"]
    return pieces


def _token_label(tokenizer, token: int) -> str:
    """A token as text; the tokens that end an answer have no text of their own."""
    user_id = (getattr(tokenizer, "special_tokens", None) or {}).get(USER)
    if token in (getattr(tokenizer, "eos_id", None), user_id):
        return "[koniec]"
    return tokenizer.decode([token])
