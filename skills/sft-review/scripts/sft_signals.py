"""Static review leads. None of these establish correctness or make execution safe."""

from __future__ import annotations

import ast
import re

# A second voice answering a request inside the same user message.
_QUESTION = re.compile(r"\?$|^(?:please |can you )?(?:write|tell me|explain|introduce)\b", re.I)
_ANSWER = re.compile(
    r"^(?:to (?:start|begin),|here (?:are|is)|some (?:possible )?(?:ways|options|steps)|"
    r"i(?: am|'m) (?:an? |here to ))|"
    r"\b(?:you should|your (?:first step|focus) should|you can start by)\b",
    re.I,
)
_TRANSFORM = re.compile(
    r"\b(?:rewrite|translate|summari[sz]e|critique|edit|proofread|review|example|passage|"
    r"transcript|provided text|following (?:text|document|answer))\b",
    re.I,
)
_SLOT = re.compile(r"(?<!such as )\[(?:keyword|ender|destination|[a-z]+_[a-z_]+)\](?![\[(])", re.I)
_BOUND = re.compile(
    r"(\[\w+\])(?:\s+(?:(?:which|that) )?(?:is|are|can be|should be|means|equals)\b|[ \t]*[:=][ \t]*(?=[^\s\[]))",
    re.I,
)
_TEMPLATE = re.compile(
    r"\b(?:template|literal(?:ly)?|verbatim|use (?:the )?placeholders|fill.in.the.blank)\b", re.I
)
_NEW_PROBLEM = re.compile(r"\n[ \t]*\**new problem\**\s*:|\(note:\s*(?:the )?new problem\b", re.I)
_PARAGRAPH = re.compile(
    r"\bfirst word of the (first|second|third|fourth|last) paragraph "
    r'(?:should|must) be ["“]([^"”\s]+)["”]',
    re.I,
)
_JSON_CONTAINER = re.compile(
    r"\b(?:return|output|provide|give me|respond|reply)\b[^.!?\n]{0,100}"
    r"\b(?:as|in|with) (?:an? )?(?:valid )?json (?:objects?|arrays?)\b",
    re.I,
)
_EMOJI_INSTRUCTION = re.compile(
    r"\b(?:us(?:e|es|ing)|include|add|with)\b[^.!?\n]{0,55}\bemojis?\b", re.I
)
_OPTIONAL_EMOJI = re.compile(
    r"\b(?:no|not|never|without|avoid|refrain\w*|don['’]t|may|can|sometimes|often|"
    r"occasionally|sparingly|optional\w*|appropriate|if|when|unless)\b",
    re.I,
)
_EMOJI = re.compile(r"[\U0001f1e6-\U0001faff\u2600-\u27bf\ufe0f\u20e3]")
_CJK = re.compile(r"[\u4e00-\u9fff]")
_FUSED = re.compile(r"[A-Za-z][\u4e00-\u9fff]|[\u4e00-\u9fff][A-Za-z]")
_ASSUMPTION = re.compile(
    r"\b(?:is|has|are|assum\w*) (?:about|approximately|roughly) (\d+ (?:days|weeks|months|years))\b",
    re.I,
)
_ROUNDING = re.compile(r"\bround(?:ing|ed)? (?:up|down)\b", re.I)
_DELETION = re.compile(
    r"\b(?:shutil\.rmtree|os\.(?:remove|unlink|rmdir|removedirs))\s*\(|\.(?:unlink|rmdir)\s*\("
)


def execution_risk(value, flags):
    """Source suites may be a string or contain nested assertion lists."""
    if isinstance(value, str):
        if _DELETION.search(value):
            flags.add("filesystem_deletion_code")
    elif isinstance(value, (list, dict)):
        for item in value.values() if isinstance(value, dict) else value:
            execution_risk(item, flags)


def null_only_tests(value):
    """Recognize simple assertion suites that would also pass with a no-op."""
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(test, str) for test in value):
        return False
    checks = [line.strip() for test in value for line in test.splitlines() if line.strip()]
    return bool(checks) and all(
        re.fullmatch(r"assert\s+[\w.]+\(.*\)\s*(?:is\s+|==\s*)None", line) for line in checks
    )


def instructions(prompt, text, flags):
    """Check visible output only, including instructions that survive a tool round trip."""
    lower = prompt.lower()
    if "```python" in text.casefold():
        return
    if "emoji" in lower and not _EMOJI.search(text):
        for clause in re.split(r"[.!?\n]", prompt):
            if (
                _EMOJI_INSTRUCTION.search(clause)
                and not _OPTIONAL_EMOJI.search(clause)
                and not _TRANSFORM.search(clause)
            ):
                flags.add("apparent_missing_emoji")
    if "json" in lower and _JSON_CONTAINER.search(prompt) and not re.search(r"[\[{]", text):
        flags.add("apparent_missing_json_container")
    if "paragraph" in lower and (match := _PARAGRAPH.search(prompt)):
        paragraphs = [p.strip() for p in re.split(r"\r?\n[ \t]*\r?\n", text) if p.strip()]
        index = {"first": 0, "second": 1, "third": 2, "fourth": 3, "last": -1}[match[1].lower()]
        if not any(
            part.split()[0].strip(".,:!?*") == match[2].strip(".,:!?*")
            for part in paragraphs[index:]
        ):
            flags.add("apparent_paragraph_opener")


def dialogue(user, text, flags):
    if "\n" in user:
        if _NEW_PROBLEM.search(user):
            flags.add("appended_problem")
        parts = re.split(r"\n\s*\n", user.strip(), maxsplit=1)
        if len(parts) == 2:
            request, rest = parts
            if (
                len(rest) >= 120
                and _QUESTION.search(request.strip())
                and _ANSWER.search(rest[:200])
                and not _TRANSFORM.search(request)
                and not rest.startswith((">", '"', "“", "```"))
            ):
                flags.add("possible_merged_turn")
    if "[" in user or "[" in text:
        if not _TEMPLATE.search(user) and not _TRANSFORM.search(user):
            if "[" in user and "`" not in user:
                slots = set(_SLOT.findall(user.casefold()))
                if slots.difference(_BOUND.findall(user.casefold())):
                    flags.add("possible_unfilled_slot")
            if re.search(r"\[[a-zA-Z]+\][a-zA-Z]", text) and "`" not in text:
                flags.add("bracket_inside_word")
    if (
        _FUSED.search(text)
        and not _CJK.search(user)
        and len(_CJK.findall(text)) <= 4
        and not re.search(r"\b(?:translat\w*|chinese|japanese|mandarin|kanji|hanzi)\b", user, re.I)
    ):
        flags.add("possible_script_splice")
    if r"\boxed{" in text and not re.search(
        r"\b(?:round\w*|estimat\w*|approximat\w*|about)\b", user, re.I
    ):
        if len(_ROUNDING.findall(text)) > 1:
            flags.add("repeated_rounding")
        if (match := _ASSUMPTION.search(text)) and match[1].lower() not in user.lower():
            flags.add("assumed_duration")


def unverified_claims(user, text, flags):
    """Surface current facts stated without a date or a retrieval result."""
    if _TRANSFORM.search(user) or re.search(r"\b(?:fictional|imagine|pretend|story)\b", user, re.I):
        return
    if (
        "latest" in user.lower()
        and re.search(r"\blatest (?:\w+ ){0,2}(?:model|release|version) is\b", text, re.I)
        and not re.search(
            r"\b(?:20\d{2}|as of|cutoff|knowledge|verify|check)\b", user + " " + text, re.I
        )
    ):
        flags.add("undated_current_claim")
    if (
        re.search(r"\b(?:shops?|stores?|restaurants?)\b", text, re.I)
        and len(
            re.findall(
                r"\b\d{1,6} (?:[A-Z][\w'-]* ){1,3}(?:St|Ave|Rd|Blvd|Street|Avenue|Road|Boulevard)\b",
                text,
            )
        )
        >= 2
        and not re.search(r"\b\d{1,6} [A-Z]", user)
    ):
        flags.add("unverified_business_addresses")


def parallel_calls(user, names, flags):
    if (
        any(re.match(r"(?:get|find|fetch|search|retrieve|list)", name, re.I) for name in names)
        and any(re.match(r"(?:add|update|send|create|delete|book)", name, re.I) for name in names)
        and re.search(
            r"\b(?:once (?:identified|found|retrieved)|(?:using|with) the (?:retrieved|returned|resulting)|based on the results)\b",
            user,
            re.I,
        )
    ):
        flags.add("possible_parallel_dependency")


def call_arguments(user, args, flags):
    year = args.get("year")
    if isinstance(year, (int, str)) and re.fullmatch(r"\d{3}0", str(year)):
        if re.search(rf"\b{year}s\b", user) and not re.search(rf"\b{year}\b", user):
            flags.add("decade_as_single_year")


def tool_answer(titles, text, flags):
    if any("starring " + title.casefold() in text.casefold() for title in titles):
        flags.add("possible_title_argument_mismatch")
    if re.search(r"\b(?:actual|real|production) implementation\b", text, re.I) and re.search(
        r"\bsuccessfully\b", text, re.I
    ):
        flags.add("possible_simulated_success")


def python_contract(user, tree, flags):
    lower = user.lower()
    if (
        "alphanumeric" in lower
        and "underscore" not in lower
        and re.search(
            r"\b(?:sequences?|runs?|groups?) of (?:consecutive |contiguous )?alphanumeric\b", lower
        )
    ):
        if any(
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and r"\w" in node.value
            and "_" not in node.value
            for node in ast.walk(tree)
        ):
            flags.add("python_word_character_scope")
    if "json" in lower and re.search(r"\b(?:equivalent|equal|identical|equality)\b", lower):
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        if names.isdisjoint({"bool", "type"}) and any(
            isinstance(node, ast.Compare)
            and isinstance(node.left, ast.Name)
            and isinstance(node.ops[0], ast.Eq)
            and isinstance(node.comparators[0], ast.Name)
            for node in ast.walk(tree)
        ):
            flags.add("python_json_equality")
