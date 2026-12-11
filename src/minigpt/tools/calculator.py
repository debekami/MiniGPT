"""A calculator the model can call while it writes an answer.

The model writes the expression in a call, ``<<298 + 55=``, and stops at "=".
The generator then asks this calculator and writes the result and the end of
the call for it, ``353>>``; the model copies the result into the sentence:

    <<298 + 55=353>>298 + 55 = 353.

The call is hidden from the user. The model only has to copy numbers from the
question into the call and from the call into the answer, which a small model
does far more reliably than adding them up itself. In training, the result
written by the calculator is not a target: the model never learns to guess it.
"""
import ast
import operator
import re
from decimal import Decimal, DivisionByZero, InvalidOperation, localcontext

from minigpt.tools.clock import clock_value

CALL_START = "<<"
CALL_END = ">>"
MAX_EXPRESSION_CHARACTERS = 64
# Numbers and results beyond this are refused rather than computed.
MAX_MAGNITUDE = Decimal(10) ** 15

_PENDING_CALL = re.compile(r"<<([^<>=\n]{1,64})=$")
_CALL = re.compile(r"<<[^<>\n]*?>>")
_NUMBER = r"\d+(?:[.,]\d+)?"
_EQUATION = re.compile(
    rf"(?<![\d.,]){_NUMBER}(?:\s*[-+*/:×]\s*{_NUMBER})+\s*=\s*-?{_NUMBER}(?![\d])"
)
_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _value(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        value = Decimal(node.value)
    elif isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        value = _OPERATORS[type(node.op)](_value(node.left), _value(node.right))
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
        operand = _value(node.operand)
        value = -operand if isinstance(node.op, ast.USub) else operand
    else:
        raise ValueError("unsupported expression")
    if abs(value) >= MAX_MAGNITUDE:
        raise ValueError("number too large")
    return value


def format_number(value: Decimal) -> str:
    """Integers as they are; fractions with a decimal comma, up to 6 places."""
    if value == value.to_integral_value():
        return str(int(value))
    text = f"{value.quantize(Decimal('0.000001')):f}".rstrip("0").rstrip(".")
    return text.replace(".", ",")


def calculate(expression: str) -> str | None:
    """Value of ``expression`` (+ - * / : × and brackets), or None.

    Only arithmetic is evaluated: the text is parsed, never executed.
    """
    if len(expression) > MAX_EXPRESSION_CHARACTERS:
        return None
    text = expression.replace("×", "*").replace(":", "/").replace("−", "-")
    # Decimal commas, and every number kept exact as a string.
    text = re.sub(r"(\d),(\d)", r"\1.\2", text)
    if not re.fullmatch(r"[\d.\s+\-*/()]+", text) or not re.search(r"\d", text):
        return None
    text = re.sub(r"\d+(?:\.\d+)?", lambda match: repr(match.group()), text)
    try:
        tree = ast.parse(text.strip(), mode="eval")
        with localcontext() as context:
            context.prec = 40
            context.traps[DivisionByZero] = True
            value = _value(tree.body)
    except (SyntaxError, ValueError, InvalidOperation, ArithmeticError, RecursionError):
        return None
    return format_number(value)


def _numbers(text: str) -> set[str]:
    return {number.replace(",", ".") for number in re.findall(_NUMBER, text)}


def complete_call(text: str, now=None, prompt: str | None = None) -> str | None:
    """Text that finishes a call the model has just opened, if it has.

    ``text`` is the answer written so far. For "... <<298 + 55=" this returns
    "353>>"; an expression the calculator refuses gets "?>>". A call named
    after the clock (``<<godzina=``, ``<<data=``, see minigpt.tools.clock)
    gets the current value; ``now`` replaces the clock in tests.

    With ``prompt`` (the conversation before the answer) every number of the
    expression must come from the prompt or from the answer so far, e.g. an
    earlier result. A model that makes a calculation up ("napisz 10 zdań" ->
    "<<1 - 10=") gets "?>>" instead of a result that looks right. Every call
    in the training data passes this check.
    """
    match = _PENDING_CALL.search(text)
    if match is None:
        return None
    expression = match.group(1)
    result = clock_value(expression, now)
    if result is None:
        known = _numbers(text[:match.start()] + "\n" + (prompt or ""))
        if prompt is None or _numbers(expression) <= known:
            result = calculate(expression)
    return f"{'?' if result is None else result}{CALL_END}"


def calculator_for(prompt: str):
    """The calculator for one answer to ``prompt``; see complete_call."""

    def tool(text: str) -> str | None:
        return complete_call(text, prompt=prompt)

    return tool


def strip_calls(text: str, partial: bool = False) -> str:
    """Remove the calls from an answer, as the user should see it.

    With ``partial`` the answer is still being written: an unfinished call,
    or a "<" that may start one, is held back too.
    """
    text = _CALL.sub("", text)
    if partial:
        start = text.find(CALL_START)
        if start >= 0:
            text = text[:start]
        elif text.endswith("<"):
            text = text[:-1]
    return text


def annotate(answer: str) -> str:
    """Add a call before every correct equation in a training answer.

    "298 + 55 = 353." becomes "<<298 + 55=353>>298 + 55 = 353.". Equations
    whose written result is wrong, and answers that already hold a call, are
    left alone.
    """
    if CALL_START in answer:
        return answer
    parts, last = [], 0
    for match in _EQUATION.finditer(answer):
        left, written = match.group().split("=", 1)
        result = calculate(left)
        if result is None or result != written.strip():
            continue
        parts.append(answer[last:match.start()])
        parts.append(f"{CALL_START}{left.strip()}={result}{CALL_END}")
        last = match.start()
    parts.append(answer[last:])
    return "".join(parts)


def split_tool_output(text: str) -> list[tuple[str, bool]]:
    """Split text into (piece, trained) parts; calculator output is not trained.

    "<<2 + 3=5>>2 + 3 = 5." gives [("<<2 + 3=", True), ("5>>", False),
    ("2 + 3 = 5.", True)]. Pieces are tokenized separately, exactly as the
    generator adds the calculator output to what the model wrote.
    """
    parts, last = [], 0
    for match in re.finditer(r"<<[^<>=\n]*=([^<>\n]*>>)", text):
        output_start = match.start(1)
        parts.append((text[last:output_start], True))
        parts.append((match.group(1), False))
        last = match.end()
    parts.append((text[last:], True))
    return [(piece, trained) for piece, trained in parts if piece]
