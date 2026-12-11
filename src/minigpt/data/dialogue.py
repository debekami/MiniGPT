"""One conversation as text pieces, each trained or not.

Fine-tuning (InstructionDataset) and the dialogues of the last pretraining
phase both write conversations through here, exactly as
minigpt.conversation.format_history writes them at inference:

    <|user|>: message\\n<|assistant|>: answer\\n<|user|>: message\\n<|assistant|>: answer<EOS>

A row is {"prompt", "answer"} and optionally "history": [[user, answer,
trained], ...] of earlier turns. A trained earlier answer is a target like
the last one, so one conversation teaches every answer in it; its "\\n" is
not (the model ends an answer with EOS). Untrained history is context only.
"""
from minigpt.tokenizer.special import ASSISTANT, USER, escape_special
from minigpt.tools.calculator import split_tool_output


def turn_prompt(message: str) -> str:
    return f"{USER}: {escape_special(message.strip())}\n{ASSISTANT}:"


def dialogue_pieces(row, ending: str = "") -> tuple[list, list]:
    """Return (prompt pieces, answer pieces) as lists of (text, trained).

    The prompt is everything before the last answer. ``ending`` follows the
    last answer (old tokenizers without EOS end it with "\\n").
    """
    prompt = []
    for user, answer, trained in row.get("history") or ():
        prompt.append((turn_prompt(user), False))
        prompt.append((f" {escape_special(answer.strip())}", bool(trained)))
        prompt.append(("\n", False))
    prompt.append((turn_prompt(row["prompt"]), False))
    answer = split_tool_output(f" {escape_special(row['answer'].strip())}{ending}")
    return prompt, answer


def encode_pieces(pieces, tokenizer) -> tuple[list[int], list[bool]] | None:
    """Tokens and their trained flags, or None if encoding the pieces apart
    gives other tokens than encoding their text at once (then the flags
    could not be matched to what the model reads at inference)."""
    tokens, trained = [], []
    for text, is_trained in pieces:
        piece = tokenizer.encode(text)
        tokens += piece
        trained += [is_trained] * len(piece)
    if tokens != tokenizer.encode("".join(text for text, _ in pieces)):
        return None
    return tokens, trained
