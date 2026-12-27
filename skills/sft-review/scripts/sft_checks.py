"""Inspect text demonstrations without running code, calling tools or fetching links."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import unicodedata
import warnings
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:
    from . import sft_signals as signals
else:
    import sft_signals as signals


class InvalidRow(ValueError):
    """A fixed reason code, safe to include in a report."""


def _object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise InvalidRow("duplicate_json_key")
    return result


def _nonfinite(_value):
    raise InvalidRow("nonfinite_number")


def canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def parse(raw: bytes | str, *, decimal=False):
    """Do not accept duplicate keys, non-JSON numbers or unpaired surrogates."""
    try:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        value = json.loads(
            text,
            object_pairs_hook=_object,
            parse_constant=_nonfinite,
            parse_float=Decimal if decimal else float,
        )
        # JSON escapes can introduce unpaired surrogates even in a UTF-8 file.
        json.dumps(value, ensure_ascii=False, allow_nan=False, default=str).encode("utf-8")
        return value
    except InvalidRow:
        raise
    except RecursionError:
        raise InvalidRow("json_too_deep") from None
    except (ValueError, InvalidOperation):
        raise InvalidRow("invalid_json") from None


def digest(value: Any) -> bytes:
    try:
        return hashlib.sha256(canonical(value)).digest()
    except RecursionError:
        raise InvalidRow("json_too_deep") from None


def _identifier(value: Any) -> bool:
    return type(value) is int or (isinstance(value, str) and bool(value.strip()))


def _messages(row: dict[str, Any], heldout: bool) -> list[dict[str, Any]]:
    """Only accept unambiguous formats. Preserve optional input and system context."""
    fields = row.keys()
    shapes = fields & {"messages", "prompt", "instruction"}
    if len(shapes) != 1:
        raise InvalidRow("ambiguous_format" if shapes else "unsupported_format")
    if "messages" in row:
        if not isinstance(row["messages"], list) or not row["messages"]:
            raise InvalidRow("invalid_messages")
        if fields & {"completion", "response", "answer", "output"}:
            raise InvalidRow("ambiguous_target")
        if fields & {"system", "input"}:
            raise InvalidRow("separate_message_context")
        return row["messages"]

    messages = []
    if "system" in row:
        messages.append({"role": "system", "content": row["system"]})
    shape = "instruction" if "instruction" in row else "prompt"
    user = {"role": "user", "content": row[shape]}
    if "input" in row and row["input"] != "":
        if not isinstance(row["input"], str):
            raise InvalidRow("invalid_input")
        user["input"] = row["input"]
    messages.append(user)
    targets = fields & {"output", "completion", "response", "answer"}
    if len(targets) > 1:
        raise InvalidRow("ambiguous_target")
    if targets:
        if ("output" in targets) != (shape == "instruction"):
            raise InvalidRow("unsupported_target")
        messages.append({"role": "assistant", "content": row[next(iter(targets))]})
    elif not heldout:
        raise InvalidRow("missing_target")
    return messages


def _fold(text: str) -> str:
    # Deliberately lossy. Use only for retrieving possible overlaps.
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def _function(item):
    if isinstance(item, dict):
        function = item.get("function", item)
        if isinstance(function, dict):
            return function
    return {}


def _declare(tools, declarations, flags):
    if not isinstance(tools, list):
        flags.add("unsupported_tool_declaration")
        return
    for item in tools:
        function = _function(item)
        name = function.get("name")
        if not isinstance(name, str) or not name.strip():
            flags.add("unsupported_tool_declaration")
            continue
        schema = function.get("parameters")
        if name in declarations and declarations[name] != schema:
            flags.add("conflicting_tool_declaration")
            schema = None
        declarations[name] = schema


def _wrong_type(value, spec):
    """Only diagnose explicit, recognized JSON primitive or union types."""
    if not isinstance(spec, dict) or (value is None and spec.get("nullable") is True):
        return False
    types = spec.get("type")
    if isinstance(types, str):
        types = [types]
    valid = {
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "boolean": isinstance(value, bool),
        "null": value is None,
        "number": type(value) in (int, float),
        "integer": type(value) is int or (isinstance(value, float) and value.is_integer()),
    }
    return (
        isinstance(types, list)
        and bool(types)
        and all(isinstance(t, str) and valid.get(t) is False for t in types)
    )


def _check_call(call, declarations, view, user, *, compare):
    """Check the declared top level without resolving references or running a tool."""
    view.tool_calls += 1
    function = _function(call)
    name = function.get("name")
    if not isinstance(name, str) or not name.strip():
        view.flags.add("missing_call_name")
        return None
    if declarations and name not in declarations:
        view.flags.add("undeclared_tool")
    args = function.get("arguments")
    if isinstance(args, str):
        try:
            args = parse(args)
        except InvalidRow:
            args = None
    if not isinstance(args, dict):
        view.flags.add("invalid_tool_arguments")
        return name
    if compare and args:
        signals.call_arguments(user, args, "\n".join(view.context), view.flags)
        if isinstance(title := args.get("title"), str) and title:
            view.titles.append(title)
        # Call IDs and surrounding tool schemas can change between exports.
        key = ("tool_call", digest([name, args]), None)
        if key in view.keys and re.search(
            r"\b(?:other|different|more|else|alternatives?|already seen)\b", user, re.I
        ):
            view.flags.add("repeated_request_for_alternatives")
        view.keys.append(key)
    schema = declarations.get(name)
    if not isinstance(schema, dict):
        return name
    view.calls_with_schema += 1
    required = schema.get("required")
    if isinstance(required, list) and any(isinstance(k, str) and k not in args for k in required):
        view.flags.add("missing_required_argument")
    properties = schema.get("properties")
    if isinstance(properties, dict):
        if any(_wrong_type(v, properties.get(k)) for k, v in args.items()):
            view.flags.add("argument_type_mismatch")
        if (
            schema.get("additionalProperties") is False
            and not schema.get("patternProperties")
            and args.keys() - properties.keys()
        ):
            view.flags.add("extra_argument")
    return name


def _observe_tools(message, pending, seen, declarations, view, user, *, compare):
    flags = view.flags
    if message["role"] in ("system", "developer") and message.get("tools") is not None:
        _declare(message["tools"], declarations, flags)
    if message["role"] == "tool":
        call_id = message.get("tool_call_id")
        if not isinstance(call_id, str) or call_id not in pending:
            flags.add("unmatched_tool_result")
        else:
            name = pending.pop(call_id)
            if name and "name" in message and message["name"] != name:
                flags.add("tool_result_name_mismatch")
        return
    if pending:
        flags.add("missing_tool_result")
        pending.clear()
    calls = message.get("tool_calls")
    if calls is None:
        return
    if not isinstance(calls, list) or message["role"] != "assistant":
        raise InvalidRow("invalid_tool_calls")
    for call in calls:
        if not isinstance(call, dict) or not isinstance(call.get("id"), str) or not call["id"]:
            raise InvalidRow("missing_call_id")
        call_id = call["id"]
        if call_id in seen:
            flags.add("reused_call_id")
        pending[call_id] = _check_call(call, declarations, view, user, compare=compare)
        seen.add(call_id)
    if compare and len(calls) > 1:
        signals.parallel_calls(user, [name for name in pending.values() if name], flags)


_ECHO = re.compile(
    r"\b(?:copy|repeat|reproduce|echo(?:ing)?|quote)\b[^.!?\n]{0,70}"
    r"\b(?:verbatim|identically|exactly|as is|word for word)\b"
    r"|\b(?:copy|repeat|echo) (?:the |my )?(?:following |entire )?(?:prompt|text|request|passage)\b",
    re.IGNORECASE,
)
_PYTHON = re.compile(
    r"(^[ \t]+)?\x60{3}(?:py|python3?)[ \t]*\r?\n(.*?)\x60{3}",
    re.IGNORECASE | re.DOTALL | re.MULTILINE,
)
_DIVISION = re.compile(
    r"([+-]?\d{1,32})\s*[/÷]\s*([+-]?\d{1,32})\s*=\s*([+-]?\d{1,32}\.\d{1,32})\.?"
)


_TOTAL_WORDS = re.compile(
    r"\b(?:response|answer|email|essay|letter|speech|output|summary|(?:last |final |the )paragraph) "
    r"(?:(?:that |which )?(?:is |has |contains |(?:must|should) (?:be|have|contain) ))"
    r"(exactly|at most|no more than|at least|less than) (\d{1,5}) words?\b"
    r"(?! (?:per|each|in(?! length\b)|of)\b)",
    re.IGNORECASE,
)
_RAW_JSON = re.compile(
    r"\b(?:(?:entire|whole) (?:response|answer|output) (?:is |must be |should be )"
    r"(?:formatted )?(?:in |as )?|(?:return|output|provide) only )(?:valid |raw )?json\b",
    re.IGNORECASE,
)
_NO_TOOL = re.compile(
    r"\bI(?: will|'ll|'ve| have| just) (?:also |now |already |successfully )?"
    r"(?:send|sent|set|schedule[ds]?|book(?:ed)?)\b[^.!?\n]{0,48}"
    r"\b(?:reminder|invitation|invite|meeting|appointment|email|reservation|flight)\b"
    r"|\bi(?: will|'ll| can) (?:look up|check|retrieve) (?:your |the )?(?:latest )?(?:order|delivery|tracking|shipment) status\b"
    r"|(?:would you like me to|i can|i will) look up [^.!?\n]{0,40}\b(?:phone number|address|opening hours)\b",
    re.IGNORECASE,
)
_DEMO_TAIL = re.compile(
    r"^\s*#\s*(?:test(?:ing|s)?|samples?|examples?|expected output|usage|print|driver)\b",
    re.MULTILINE | re.IGNORECASE,
)
_PRINT = re.compile(
    r"\boutput(?: format)?\s*:?\**\s*:?\s*(?:-\s*)?(?:the program (?:must|should) )?print\b",
    re.IGNORECASE,
)


def _inspect_requirements(user, text, flags):
    signals.instructions(user, text, flags)
    if "word" in user.lower():
        for m in _TOTAL_WORDS.finditer(user):
            if user[: m.start()].lower().endswith(("each ", "every ")):
                continue
            scope = text
            if "paragraph" in m[0].lower():
                scope = re.split(r"\n\s*\n", text)[-1]
            count, target = len(scope.split()), int(m[2])
            if {
                "exactly": count != target,
                "at most": count > target,
                "no more than": count > target,
                "at least": count < target,
                "less than": count >= target,
            }[m[1].lower()]:
                flags.add("apparent_word_count")
    if "json" in user.lower() and _RAW_JSON.search(user):
        try:
            parse(text)
        except InvalidRow:
            flags.add("apparent_invalid_raw_json")


def python_blocks(text):
    """Remove the opening fence's Markdown indentation, preserving Python indentation."""
    for match in _PYTHON.finditer(text):
        margin, source = match.groups()
        if margin:
            source = "\n".join(line.removeprefix(margin) for line in source.split("\n"))
        yield source


def _inspect_answer(user, answer, view):
    """These are review leads. Extractive tasks and exported variables can be intentional."""
    flags = view.flags
    text = answer.strip()
    if len(text) >= 40 and text[:100] in user and not _ECHO.search(user):
        flags.add("prompt_contains_answer")
    blocks = list(python_blocks(answer))
    for block in blocks:
        if code := block.rstrip().lstrip("\r\n"):
            view.keys.append(("python_body", digest(code), None))
    # Bound parsing only. Long or multi-block answers still count for overlap.
    if len(text) > 32_768 or len(blocks) != 1 or text.count(chr(96) * 3) != 2:
        return
    block = blocks[0]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(block)
            body = tree.body
    except (ValueError, SyntaxError, RecursionError, OverflowError):
        flags.add("python_parse_error")
        return
    definitions = [
        n.name for n in body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    if len(definitions) != len(set(definitions)):
        flags.add("python_redefined_name")
    if definitions and isinstance(body[-1], (ast.Assign, ast.AnnAssign)):
        flags.add("python_trailing_assignment")
    if body and body[-1].end_lineno:
        suffix = re.split(r"\r\n?|\n", block)[body[-1].end_lineno :]
        if _DEMO_TAIL.search("\n".join(suffix)):
            flags.add("python_trailing_demo")
    signals.python_contract(user, tree, flags)
    line_io = re.search(r"\bfirst line (?:contains|consists|of input)\b", user, re.I) and re.search(
        r"\b(?:single line (?:containing|of)|standard output|stdout)\b", user, re.I
    )
    if (_PRINT.search(user) or line_io) and not any(
        isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == "print")
            or (isinstance(node.func, ast.Attribute) and node.func.attr == "write")
        )
        for node in ast.walk(tree)
    ):
        flags.add("python_missing_print")


def _failed_result(text):
    try:
        result = parse(text)
    except InvalidRow:
        return False
    return isinstance(result, dict) and (
        result.get("ok") is False or result.get("success") is False
    )


# A narrow diagnostic for complete simple integer equalities in a derivation.
# No evaluation of expressions, templates, Python snippets or arbitrary regexes.
_EQUATION = re.compile(
    r"([+-]?[0-9]{1,32})\s*([-+*/\u00d7÷])\s*([+-]?[0-9]{1,32})\s*=\s*([+-]?[0-9]{1,64})\.?"
)


def _inspect_text(text: str, flags: set[str]) -> None:
    lines = Counter()
    for line in text.splitlines():
        line = line.strip()
        if len(line) >= 8:
            lines[line] += 1
        division = _DIVISION.fullmatch(line)
        if division:
            a, b, c = division.groups()
            if not int(b) or int(a) != int(b) * Fraction(c):
                flags.add("inexact_decimal_equality")
        match = _EQUATION.fullmatch(line)
        if match:
            a, op, b, c = match.groups()
            left, right, result = int(a), int(b), int(c)
            if op in "/÷":
                correct = right != 0 and left == right * result
            elif op == "+":
                correct = left + right == result
            elif op == "-":
                correct = left - right == result
            else:
                correct = left * right == result
            if not correct:
                flags.add("inconsistent_equation")
    if any(n >= 3 for n in lines.values()):
        flags.add("repeated_line")
    if len(text) >= 120 and text[-40:] in text[:-40]:
        flags.add("repeated_tail")


@dataclass
class View:
    flags: set[str] = field(default_factory=set)
    # Only hashes leave the current row. The last entry is the target for a prefix.
    keys: list[tuple[str, bytes, bytes | None]] = field(default_factory=list)
    target_chars: int = 0
    reasoning_chars: int = 0
    reasoning_turns: int = 0
    tool_calls: int = 0
    calls_with_schema: int = 0
    titles: list[str] = field(default_factory=list)
    context: list[str] = field(default_factory=list)
    supervised_turns: int = 0
    final: str | None = None


TEST_FIELDS = {"tests", "test", "test_cases", "unit_tests", "test_code"}


def test_suite(value):
    if isinstance(value, str) and value.lstrip().startswith(("[", "{")):
        try:
            return parse(value)
        except InvalidRow:
            pass  # A test may itself begin with a bracket.
    return value


def inspect_suite(value, flags, limit=signals.DEFAULT_EXPANSION_LIMIT):
    signals.execution_risk(value, flags)
    signals.test_work(value, flags, limit)
    if signals.null_only_tests(value):
        flags.add("python_null_only_tests")


def inspect_row(row: dict[str, Any], *, heldout: bool = False) -> View:
    if not isinstance(row, dict):
        raise InvalidRow("not_an_object")
    view = View()
    for field_name in ("id", "group_id"):
        if field_name in row:
            if not _identifier(row[field_name]):
                raise InvalidRow("invalid_" + field_name)
            view.keys.append((field_name, digest(row[field_name]), None))
    for key in ("source", "domain", "stratum"):
        if key in row and (not isinstance(row[key], str) or not row[key].strip()):
            raise InvalidRow("invalid_" + key)
    for key in ("scored_tokens", "stepped_tokens"):
        if key in row and (type(row[key]) is not int or not 0 <= row[key] < 2**63):
            raise InvalidRow("invalid_" + key)
    if row.get("scored_tokens") == 0:
        view.flags.add("zero_scored_tokens")
    if (heldout and row.get("split") == "train") or (
        not heldout and row.get("split") in ("dev", "validation", "eval", "test", "heldout")
    ):
        view.flags.add("split_mismatch")
    if row.get("finish_reason") in ("length", "max_tokens") or row.get("truncated") is True:
        view.flags.add("truncated")

    messages = _messages(row, heldout)
    prefix = hashlib.sha256(canonical(row.get("tools")))
    folded = prefix.copy()
    seen, pending, declarations = set(), {}, {}
    last_user = ""
    directives = []
    user_turns = 0
    supervised_call = False
    for field_name in row.keys() & TEST_FIELDS:
        inspect_suite(test_suite(row[field_name]), view.flags)
    if "code" in row:
        signals.execution_risk(row["code"], view.flags)
    if row.get("tools") is not None:
        _declare(row["tools"], declarations, view.flags)
    for i, message in enumerate(messages):
        if not isinstance(message, dict):
            raise InvalidRow("invalid_message")
        role = message.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise InvalidRow("unsupported_role")
        call_id = message.get("tool_call_id")
        supervised_result = (
            role == "tool" and supervised_call and isinstance(call_id, str) and call_id in pending
        )
        _observe_tools(
            message,
            pending,
            seen,
            declarations,
            view,
            last_user,
            compare=heldout or message.get("weight", 1) == 1,
        )
        text = message.get("content")
        if text is None and message.get("tool_calls"):
            text = ""
        if not isinstance(text, str):
            raise InvalidRow("unsupported_content")
        if "\ufffd" in text:
            view.flags.add("replacement_character")
        if supervised_result and _failed_result(text):
            view.flags.add("supervised_tool_failure")
        if role in ("system", "developer", "user", "tool"):
            view.context.append(text)
        signals.execution_risk(text, view.flags)
        if role in ("system", "developer") and text:
            directives.append(text)
        if role == "user":
            view.titles.clear()
            user_turns += 1
            last_user = text
            if not text.strip():
                view.flags.add("empty_user")
            else:
                view.keys.append(("user", digest(_fold(text)), None))
        visible = message.copy()
        weight = visible.pop("weight", 1)
        if type(weight) is not int or weight not in (0, 1):
            raise InvalidRow("unsupported_message_weight")
        if role == "assistant":
            supervised_call = bool(weight and message.get("tool_calls"))
        if role == "assistant" and (heldout or weight):
            _inspect_answer(last_user, text, view)
            if not message.get("tool_calls"):
                for instruction in (*directives, last_user):
                    _inspect_requirements(instruction, text.strip(), view.flags)
                signals.dialogue(last_user, text, view.flags)
                if directives:
                    signals.context_requirements(directives, last_user, text, view.flags)
                if i and messages[i - 1]["role"] == "tool":
                    signals.tool_answer(view.titles, text, view.flags)
                    if i == len(messages) - 1 and re.search(
                        r"\b(?:now,? )?i (?:will|shall) (?:now )?proceed with (?:the )?(?:submission|execution|creation|booking)\b",
                        text,
                        re.I,
                    ):
                        view.flags.add("unfinished_tool_sequence")
                if not seen:
                    signals.unverified_claims(last_user, text, view.flags)
                if (
                    i >= 2
                    and "listen to" in last_user.lower()
                    and "enjoy listening to" in text.lower()
                    and messages[i - 2]["role"] == "assistant"
                    and "would you like to listen to"
                    in (messages[i - 2].get("content") or "").lower()
                    and not any("play" in name.lower() for name in declarations)
                    and not re.search(r"\b(?:can['’]t|cannot|unable|link)\b|https?://", text, re.I)
                ):
                    view.flags.add("possible_unsupported_playback")
            if (
                not declarations
                and not seen
                and _NO_TOOL.search(text.replace("\u2019", "'"))
                and not re.search(
                    r"\b(?:pretend|draft|rewrite|role[- ]?play|fictional|dialogue|story)\b",
                    last_user,
                    re.IGNORECASE,
                )
            ):
                view.flags.add("external_action_without_tool")
            if not i:
                view.flags.add("no_context")
            if not text.strip() and not message.get("tool_calls"):
                view.flags.add("empty_target")
            view.supervised_turns += 1
            view.target_chars += len(text)
            _inspect_text(text, view.flags)
            rationale = message.get("reasoning")
            if rationale is not None:
                if not isinstance(rationale, str):
                    raise InvalidRow("unsupported_reasoning")
                view.reasoning_turns += 1
                view.reasoning_chars += len(rationale)
                if "\ufffd" in rationale:
                    view.flags.add("replacement_character")
                _inspect_text(rationale, view.flags)
                if re.search(
                    r"\b(?:avoid (?:any )?|do not use |no )markdown\b", rationale, re.I
                ) and re.search(r"\*\*[^*]+\*\*|(?m:^#{1,6} )", text):
                    view.flags.add("reasoning_format_conflict")
                if user_turns == 1 and re.search(
                    r"\b(?:the )?user (?:previously|earlier) (?:asked|requested|said)\b",
                    rationale,
                    re.I,
                ):
                    view.flags.add("possible_invented_history")
                if len(rationale.strip()) >= 80:
                    view.keys.append(("reasoning", digest(_fold(rationale)), None))
            if i == len(messages) - 1 and not message.get("tool_calls"):
                view.final = text
            answer = digest(visible)
            joint = hashlib.sha256(prefix.digest() + answer).digest()
            view.keys.append(("prompt", prefix.digest(), answer))
            view.keys.append(("prompt_target", joint, None))
            # A short evaluation can end inside a longer training conversation.
            # Match its entire context and final action against any trained turn.
            if not heldout or i == len(messages) - 1:
                view.keys.append(("final_target", joint, None))
            view.keys.append(("folded", folded.digest(), None))
            if len(text.strip()) >= 80:
                view.keys.append(("answer", digest(text), None))

        prefix.update(b"\n" + canonical(visible))
        normalized = {**visible, "content": _fold(text)}
        if isinstance(visible.get("input"), str):
            normalized["input"] = _fold(visible["input"])
        folded.update(b"\n" + canonical(normalized))
    if messages[-1]["role"] != "assistant":
        if pending:
            view.flags.add("missing_tool_result")
        if heldout:
            view.keys.append(("prompt", prefix.digest(), None))
            view.keys.append(("folded", folded.digest(), None))
        else:
            view.flags.add("ends_in_context")
    if not heldout and not view.supervised_turns:
        view.flags.add("no_supervised_turn")
    view.keys.append(("example", digest([row.get("tools"), messages]), None))
    return view


def _number(text: str) -> Fraction | None:
    # Accept an entire number only. Never grade a denominator or a substring.
    if not re.fullmatch(r"[+-]?[0-9]{1,128}(?:\.[0-9]{1,128}|/[0-9]{1,128})?", text):
        return None
    try:
        return Fraction(text)
    except ZeroDivisionError:
        return None


def _json_equal(left, right):
    if type(left) is bool or type(right) is bool:
        return left is right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return left == right


def check_final(target: str | None, rule: dict[str, Any]) -> str:
    """Apply one independent reference, or import a trusted external verdict."""
    if not isinstance(rule, dict) or len(rule) != 1:
        raise ValueError("expected one check operation")
    kind, expected = next(iter(rule.items()))
    if kind == "status" and expected in ("pass", "fail", "unknown"):
        return expected
    if kind == "exact" and isinstance(expected, str):
        ok = target == expected
    elif kind == "number" and isinstance(expected, str):
        value = _number(expected)
        if value is None:
            raise ValueError("expected a valid numeric reference")
        ok = target is not None and _number(target.strip()) == value
    elif kind == "json":
        try:
            ok = target is not None and _json_equal(parse(target, decimal=True), expected)
        except RecursionError:
            return "unknown"
        except InvalidRow as exc:
            if str(exc) == "json_too_deep":
                return "unknown"
            ok = False
    else:
        raise ValueError("invalid check operation or reference")
    if target is None:
        return "unknown"
    return "pass" if ok else "fail"
