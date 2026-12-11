"""Role tokens of conversations.

"<|user|>" and "<|assistant|>" are single tokens of their own in tokenizers
that have them (MiniGPTv3), like EOS: the model gets one clear signal of a
turn, and no text a user types can become one. Older tokenizers have none
and read the same markers as ordinary text.
"""

USER = "<|user|>"
ASSISTANT = "<|assistant|>"
ROLE_TOKENS = (USER, ASSISTANT)
# Spare ids up to a multiple of 8: the output layer is then a fast matrix
# product on tensor cores, and later tokens (a system role, tool calls) fit
# in without changing the vocabulary size again.
VOCAB_MULTIPLE = 8
_ESCAPE = "<⁠|"  # "<", WORD JOINER, "|": looks the same, is not a token


def reserved_token(index: int) -> str:
    return f"<|reserved_{index}|>"


def escape_special(text: str) -> str:
    """Make sure message text can never form a special token.

    Every special token starts with "<|"; a word joiner (invisible) goes in
    between. Applied to every message before it is put into a prompt.
    """
    return text.replace("<|", _ESCAPE)
