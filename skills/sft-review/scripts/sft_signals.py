"""Static review leads. None of these establish correctness or make execution safe."""

from __future__ import annotations

import ast
import re
import warnings
from collections.abc import Iterator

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


DEFAULT_EXPANSION_LIMIT = 1_000_000


def _literal_work(expr: ast.AST, limit: int) -> int:
    """Approximate elements or characters a consumer must visit, without expanding literals."""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, (str, bytes)):
        return len(expr.value)
    if isinstance(expr, (ast.List, ast.Tuple)):
        return sum(max(1, _literal_work(item, limit)) for item in expr.elts)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult):
        for count, sequence in ((expr.right, expr.left), (expr.left, expr.right)):
            if isinstance(count, ast.Constant) and type(count.value) is int:
                return min(limit + 1, count.value * _literal_work(sequence, limit))
    return 0


_CLOCK = re.compile(r"\b(?:perf_counter|monotonic|process_time|time)(?:_ns)?\s*\(")


def test_work(value, flags, limit):
    """A line-event budget misses large native operations inside a single assertion."""
    if isinstance(value, (list, dict)):
        for item in value.values() if isinstance(value, dict) else value:
            test_work(item, flags, limit)
    if not isinstance(value, str) or ("*" not in value and not _CLOCK.search(value)):
        return
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(value.strip())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = getattr(node.func, "attr", getattr(node.func, "id", ""))
                if _CLOCK.fullmatch(name + "("):
                    flags.add("python_clock_test")
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
                if _literal_work(node, limit) > limit:
                    flags.add("python_large_test_expansion")
    except (ValueError, SyntaxError, RecursionError, OverflowError):
        flags.add("unparsed_test_work")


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


_LIMIT = re.compile(
    r"\b(?:never|do not|don't) use more than (\d{1,5}) words (?:in|for) (?:your|the) (?:answer|response)\b",
    re.I,
)
_KEYWORDS = re.compile(
    r"(?<!not )\binclude (?:the )?keywords? \[([a-zA-Z]+(?:, *[a-zA-Z]+)+)\]", re.I
)
_FORMAT = re.compile(
    r"^(?:your (?:entire )?(?:answer|response)|the response) (?:should|must|has to|needs to) "
    r"|^(?:include keywords|do not (?:include|use)|highlight at least|answer with at least|"
    r"no capital letters|at the end of your response|in your response,|finish your response|"
    r"use the markdown bullet|no other words should follow)(?:\s|$)",
    re.I,
)
_SOURCE_MATERIAL = re.compile(
    r"\b(?:following(?! (?:up|question)\b)|below|given|excerpt|original|passage|quoted|source (?:text|material)|"
    r"based on|in response to|reply to|continue|build on|here (?:is|are))\b",
    re.I,
)
_DRAFT = re.compile(
    r"^(?:(?:now |please )?(?:finish|complete|continue|revise|extend) (?:this |the |my )?"
    r"(?:poem|story|passage|draft)|here(?:'s| is) (?:some details|what i have|my draft))\b",
    re.I | re.M,
)
_CREATE = re.compile(
    r"^(?:(?:please|can you|could you) )?(?:write|compose|create|tell me|describe)\b", re.I
)
_VOICE = re.compile(
    r"(?:\?|\.)\s*\n\s*\n(?:yes,|no,|certainly[,!]|sure[,!]|i can (?:help|assist)|as an ai)\s", re.I
)
_PAST_WINDOW = re.compile(
    r"\b(?:passed during|held steady throughout|completed during) the ([\w-]+(?: [\w-]+){0,5})",
    re.I,
)


def _continuation(user, text, request, rest):
    """A complete answer may be followed by a continuation or praise instead of a response."""
    if (
        _TRANSFORM.search(request)
        or _SOURCE_MATERIAL.search(request)
        or "```" in user
        or _DRAFT.search(rest)
    ):
        return False
    if re.match(r"^you are (?:an? |the )", request, re.I) and re.search(
        r"\bI can (?:assist|help)\b", rest, re.I
    ):
        return True
    if not _QUESTION.search(request) and not _CREATE.search(request):
        return False
    if rest.startswith(('"', "“")):
        return bool(re.match(r"your (?:alternative|revised|new) \w+ (?:is|looks)\b", text, re.I))
    if rest.startswith((">", "```")):
        return False
    if _QUESTION.search(request) and _ANSWER.search(rest[:200]):
        return True
    if _VOICE.search(user) or (
        _CREATE.search(request)
        and any(len(part) > 100 and part[:100] in rest for part in text.split("\n\n"))
    ):
        return True
    # Long completed prose following a creation request. Exclude lists and further directions.
    return bool(
        _CREATE.search(request)
        and len(rest) >= 400
        and re.match(r"[A-Z]", rest)
        and rest.rstrip().endswith((".", "!", "”", '"'))
        and not re.search(
            r"^(?:\d+[.)]|[-*]|(?:do not|make sure|please|include)\b)", rest, re.M | re.I
        )
    )


def _context(user, text, flags):
    """Review whether individually fluent template fragments agree when combined."""
    prompt = user.casefold()
    reply = text.casefold()
    if "ahead of the " in prompt or "ahead of the " in reply:
        for window in _PAST_WINDOW.findall(reply):
            if "ahead of the " + window in prompt or "ahead of the " + window in reply:
                flags.add("event_time_conflict")
    if (
        "incoming" in prompt
        and re.search(r"\b(?:guiding|for|addressed to|aimed at) (?:the )?incoming\b", prompt)
        and re.search(r"\b(?:tell|give|brief|inform|ask) (?:the )?incoming\b", reply)
    ):
        flags.add("audience_handoff")
    if " at " in prompt and re.search(r"\b(?:coastal|ocean|tide ?pools?|sea shore)\b", prompt):
        if re.search(r"\bat [^.,\n]{2,65} in [A-Z][\w-]+", user) and not re.search(
            r"\b(?:travel|trip|outing to|visit|drive|destination|excursion|inland)\b",
            prompt + " " + reply,
        ):
            flags.add("location_dependent_activity")
    if "daily" in prompt and re.search(
        r"\b(?:daily|each (?:morning|day)|every (?:morning|day))\b[^.!?\n]{0,140}"
        r"\bbefore (?:fastening|installing|assembling|pouring|sealing|mounting)\b",
        reply,
    ):
        flags.add("daily_one_time_step")
    if "key term" in prompt and "italic" in prompt:
        if re.search(
            r"(?<!\*)\*(?:helps?|boosts?|increases?|reduces?|allows?|makes?|uses?)\*(?!\*)", reply
        ):
            flags.add("weak_key_term")
    if "response" in prompt or "your answer" in prompt:
        parts = [s.strip() for s in re.split(r"(?:[.!?]+(?:\s+|$)|\n+)", user.strip()) if s.strip()]
        if (
            len(parts) >= 2
            and "?" not in user
            and all(
                _FORMAT.search(s)
                or re.match(r"^(?:\[\w+\] can be:|[pP]\.|[iI] hope this helps|\*highlighted)", s)
                for s in parts
            )
        ):
            flags.add("possible_missing_task")
    if "[" in text and ("placeholder" in prompt or "keywords [" in prompt):
        if re.search(
            r"\b(?:a|an|the) (?:valid )?\[[a-z]+(?: [a-z]+)?\] (?:of|[a-z]+ (?:and|that|to))\b",
            reply,
        ) or ("keywords" in prompt and len(re.findall(r"\b(?:a|an|the) \[[a-z]+\]", reply)) >= 2):
            flags.add("possible_bracketed_prose")


_END_SENTENCE = re.compile(
    r'\b(?:end|finish) (?:the |your )?\w+ with (?:the |this )?exact (?:sentence|phrase):? ["“]([^"”\n]+)["”]\.?\s*$',
    re.I,
)
_PARAGRAPH_WORDS = re.compile(
    r"\beach paragraph (?:should|must) contain (?:the )?keywords? (.{1,180}?) exactly (once|twice|two|three|four|five|\d{1,4})(?: times?)?\b",
    re.I,
)
_SENTENCES = re.compile(
    r"\b(?:in|(?:consist of|contain|write) exactly) (\d{1,3}) sentences?[.!?](?:\s|$)", re.I
)


def _scoped_instructions(prompt, lower, text, flags):
    if "exact" in lower:
        if (match := _END_SENTENCE.search(prompt)) and not text.rstrip().endswith(match[1]):
            flags.add("exact_sentence_ending")
        if "one of the following exact phrases" in lower:
            choices = re.findall(
                r'["“]([^"”\n]+)["”]', prompt[lower.index("one of the following exact phrases") :]
            )
            if choices and not any(choice in text for choice in choices):
                flags.add("exact_phrase_choice")
        if "paragraph" in lower and (match := _PARAGRAPH_WORDS.search(prompt)):
            words = re.findall(r'["“](\w+),?["”]', match[1])
            counts = {"once": 1, "twice": 2, "two": 2, "three": 3, "four": 4, "five": 5}
            frequency = match[2].casefold()
            expected = int(frequency) if frequency.isdigit() else counts[frequency]
            if any(
                len(re.findall(rf"\b{word}\b", paragraph, re.I)) != expected
                for paragraph in re.split(r"\r?\n[ \t]*\r?\n", text.strip())
                for word in words
            ):
                flags.add("paragraph_keyword_count")
    if "sentence" in lower and (match := _SENTENCES.search(prompt)):
        sentences = re.findall(r"[.!?]+[\"'’”]*(?=\s|$)", text)
        if len(sentences) != int(match[1]):
            flags.add("apparent_sentence_count")
    if "numbered bullet lists" in lower:
        visible = re.sub(r"```.*?```", "", text, flags=re.S)
        sections = re.split(r"(?m)^\d+[.)] ", visible)[1:]
        if any(not re.search(r"(?m)^[ \t]*[-*+] ", part) for part in sections):
            flags.add("list_without_bullets")
    if (
        "each" in lower
        and re.search(r"\beach \w+ name (?:must|should) contain the letter\b", lower)
        and not re.search(r"\b(?:fictional|invent|brainstorm|make up)\b", lower)
    ):
        flags.add("constrained_entity_names")


def instructions(prompt, text, flags):
    """Check visible output only, including instructions that survive a tool round trip."""
    lower = prompt.lower()
    if "```python" in text.casefold():
        return
    _scoped_instructions(prompt, lower, text, flags)
    if "words" in lower and (limit := _LIMIT.search(prompt)) and len(text.split()) > int(limit[1]):
        flags.add("apparent_word_count")
    if "keyword" in lower and (kw := _KEYWORDS.search(prompt)):
        if any(not re.search(rf"\b{word.strip()}\b", text, re.I) for word in kw[1].split(",")):
            flags.add("missing_keyword")
    if "emoji" in lower and not _EMOJI.search(text):
        for clause in re.split(r"[.!?\n]", prompt):
            if (
                _EMOJI_INSTRUCTION.search(clause)
                and not _OPTIONAL_EMOJI.search(clause)
                and not _TRANSFORM.search(clause)
            ):
                flags.add("apparent_missing_emoji")
    if (
        "json" in lower
        and (
            _JSON_CONTAINER.search(prompt)
            or re.search(
                r"\b(?:compil(?:e|ed)|output|return|respond|provide)\b[^.!?\n]{0,75}\bin (?:a )?json format\b",
                lower,
            )
        )
        and not re.search(r"[\[{]", text)
    ):
        flags.add("apparent_missing_json_container")
    if "paragraph" in lower and (match := _PARAGRAPH.search(prompt)):
        paragraphs = [p.strip() for p in re.split(r"\r?\n[ \t]*\r?\n", text) if p.strip()]
        index = {"first": 0, "second": 1, "third": 2, "fourth": 3, "last": -1}[match[1].lower()]
        if not any(
            part.split()[0].strip(".,:!?*") == match[2].strip(".,:!?*")
            for part in paragraphs[index:]
        ):
            flags.add("apparent_paragraph_opener")


_POWER_RULE = re.compile(r"\b([a-zA-Z])_([a-zA-Z])\s*=\s*[1-9]\d*\^\{\2\s*-\s*1\}")


def derivation(user, text, flags):
    """Surface unchecked assumptions even if the final numeric answer parses."""
    if "[asy]" in user.lower() and re.search(
        r"\b(?:diagram|coordinates?|shaded|vertex|drawing)\b", text, re.I
    ):
        flags.add("diagram_assumption")
    if re.search(r"\b(?:round\w*|approximately|nearest)\b", text, re.I) and not re.search(
        r"\b(?:round\w*|nearest|approximat\w*|estimat\w*|about)\b", user, re.I
    ):
        flags.add("unsolicited_rounding")
    if "_1" in text:
        for name, _ in _POWER_RULE.findall(text):
            if re.search(
                rf"\b{name}_1\s*=\s*(?:\d+\^1\s*=\s*)?(?:0|[2-9]\d*|1\d+)\s*(?:\$|[,;.]|$)", text
            ):
                flags.add("power_base_case")
    if (
        "!" in text
        and "probability" in user.lower()
        and re.search(r"\b(?:each \w+ (?:has|contains) exactly one|one of each)\b", user, re.I)
        and re.search(r"\\frac\{1\}\{\d+!\}", text)
    ):
        flags.add("singleton_permutation")


def dialogue(user, text, flags):
    if r"\boxed{" in text or "[asy]" in user:
        derivation(user, text, flags)
    if "```python" not in text.casefold() and r"\boxed{" not in text:
        _context(user, text, flags)
    if "\n" in user:
        if _NEW_PROBLEM.search(user):
            flags.add("appended_problem")
        parts = re.split(r"\n\s*\n", user.strip(), maxsplit=1)
        if len(parts) == 2:
            request, rest = parts
            if len(rest) >= 120 and _continuation(user, text, request.strip(), rest):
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


def context_requirements(directives, user, text, flags):
    """Compare a transformation with its source, distinct from the system instruction."""
    task = " ".join(directives).casefold()
    if re.search(r"\b(?:summary|summari[sz]e|rewrite|re-writing|key point)\b", task):
        if (
            re.search(r"\b(?:how about|could we|would you|shall we|what about)\b", user, re.I)
            and re.search(r"\b(?:confirms?|confirmed|agreed to|scheduled for)\b", text, re.I)
            and not re.search(r"\b(?:confirm\w*|agreed|scheduled)\b", user, re.I)
        ):
            flags.add("proposal_as_confirmation")
        for m in re.finditer(
            r"\b(?:past|last|next) (?:few|several|\d+) (days|weeks|months|years)\b", text, re.I
        ):
            if m[1].casefold() not in user.casefold():
                flags.add("unsupported_timeframe")
        if (
            re.search(r"\[[a-zA-Z][^][\n]{3,70}\]", user)
            and user.count("[") >= 3
            and "[" not in text
        ):
            flags.add("possible_missing_source_fields")
        if (
            re.search(r"[\u0600-\u06ff]{1,8}(?:\s|$)", user)
            and len(re.findall(r"[\u0600-\u06ff]", user)) <= 8
            and len(user) > 150
            and "translat" not in task
        ):
            flags.add("possible_script_splice")
    if (
        "communicates in bullet" in task
        and re.search(r"(?m)^[-*] ", text)
        and not re.match(r"^[-*] ", text.strip().split("\n")[-1])
    ):
        flags.add("nonbullet_postscript")
    if re.match(r"you are (?:a|an) ", task) and not re.search(
        r"\b(?:ai|bot|assistant|model)\b", task
    ):
        if re.search(r"\bas an ai\b", text, re.I):
            flags.add("possible_persona_break")


def unverified_claims(user, text, flags):
    """Surface current facts stated without a date or a retrieval result."""
    if _TRANSFORM.search(user) or re.search(r"\b(?:fictional|imagine|pretend|story)\b", user, re.I):
        return
    if re.search(r"\bmy knowledge\b[^.!?\n]{0,80}\b20\d{2}\b", text, re.I):
        flags.add("unverified_knowledge_cutoff")
    if (
        "example." in text
        and re.search(r"https?://(?:www\.)?example\.(?:org|net|com)/", text)
        and not re.search(
            r"\b(?:sample|example|illustrative|placeholder|mock)\b",
            user + " " + text.replace("example.", ""),
            re.I,
        )
    ):
        flags.add("placeholder_service_url")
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
    if any(re.match(r"(?:import|load|upload)", name, re.I) for name in names) and re.search(
        r"\bafter (?:the )?(?:import|load|upload)\b", user, re.I
    ):
        flags.add("possible_parallel_dependency")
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


def _strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, (dict, list)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from _strings(item)


def call_arguments(user, args, context, flags):
    year = str(args.get("year", args.get("release_year")))
    if re.fullmatch(r"\d{4}", year):
        if (
            year.endswith("0")
            and re.search(rf"\b(?:{year}|{year[-2:]})['’]?s\b", user, re.I)
            and not re.search(rf"\b{year}\b", user)
        ):
            flags.add("decade_as_single_year")
        if re.search(rf"\b(?:after|before|earlier than|later than) {year}\b", user, re.I):
            flags.add("year_range_as_equality")
        if re.search(r"\b(?:this|current|last|next) year\b", user, re.I) and not re.search(
            r"\b20\d{2}-\d{2}-\d{2}\b|\b(?:today|current (?:date|year)|as of|this year)\b[^\n.]{0,24}\b20\d{2}\b",
            context,
            re.I,
        ):
            flags.add("relative_year_without_date")
    if (
        isinstance(args.get("title"), str)
        and len(args["title"]) == 1
        and re.search(r"\b(?:starts?|starting|begins?|beginning) with\b", user, re.I)
    ):
        flags.add("prefix_as_title")
    if any(s.startswith("/path/to/") for s in _strings(args)):
        flags.add("placeholder_tool_path")
    if re.search(r"\b(?:fictional|dummy|mock|example|synthetic|sample|invent)\b", user, re.I):
        return
    known = context.casefold()
    for field, value in args.items():
        if field in {
            "messages",
            "transcript",
            "datasets",
            "dataset",
            "records",
            "rows",
        } and isinstance(value, (list, dict)):
            missing = {s for s in _strings(value) if len(s) >= 3 and s.casefold() not in known}
            if len(missing) >= 2:
                flags.add("unsupported_tool_data")
        if (
            field == "tasks"
            and isinstance(value, list)
            and any(
                isinstance(item, dict)
                and any(
                    k.endswith("_path")
                    and isinstance(v, str)
                    and v.startswith("/")
                    and v not in context
                    for k, v in item.items()
                )
                for item in value
            )
        ):
            flags.add("unsupported_tool_path")


def tool_answer(titles, text, flags):
    if any("starring " + title.casefold() in text.casefold() for title in titles):
        flags.add("possible_title_argument_mismatch")
    if re.search(r"\b(?:actual|real|production) implementation\b", text, re.I) and re.search(
        r"\bsuccessfully\b", text, re.I
    ):
        flags.add("possible_simulated_success")


def _lowered_characters(tree):
    """Look for join(c.lower() for c in text), distinct from lowering a whole string."""
    for call in ast.walk(tree):
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "join"
            and len(call.args) == 1
            and isinstance(call.args[0], (ast.ListComp, ast.GeneratorExp))
        ):
            continue
        group = call.args[0]
        value = group.elt
        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and value.func.attr == "lower"
            and isinstance(value.func.value, ast.Name)
            and any(
                isinstance(g.target, ast.Name)
                and g.target.id == value.func.value.id
                and (g.target.id in {"c", "ch", "char", "character"} or g.ifs)
                and not (
                    isinstance(g.iter, ast.Call)
                    and isinstance(g.iter.func, ast.Attribute)
                    and g.iter.func.attr in {"split", "rsplit", "splitlines"}
                )
                for g in group.generators
            )
        ):
            return True
    return False


def _recursive_path(arg, tree_prompt):
    if isinstance(arg, ast.Subscript) and _shrinks_one(arg):
        return True
    if not tree_prompt:
        return False
    if isinstance(arg, ast.Attribute):
        return arg.attr in {"left", "right", "next"}
    return (
        isinstance(arg, ast.Subscript)
        and isinstance(arg.slice, ast.Constant)
        and arg.slice.value in (0, 1, 2)
    )


_SMALL_LIMIT = r"(?:≤|<=|\bat most\b|\bup to\b|\bnot exceed\b|\bbetween \d+ and\b)\s*"
_SMALL_COUNT = r"(?:[1-9]\d?|100)\b(?!\s*(?:\^|\*\*|,\d))"
_SHORT_INPUT = re.compile(
    rf"{_SMALL_LIMIT}{_SMALL_COUNT}\s+(?:nodes|elements|items|entries|characters|integers)\b"
    rf"|\b(?:length|depth|len\([^)]{{1,40}}\))[^\n.;]{{0,50}}{_SMALL_LIMIT}{_SMALL_COUNT}"
    rf"|\|\w+\|\s*{_SMALL_LIMIT}{_SMALL_COUNT}"
)


def _python_edges(prompt, tree, flags):
    """Generate contract-specific review leads, never execute or label the program."""
    if "refactor" in prompt and not re.search(r"(?m)^\s*(?:async )?def \w+\(", prompt):
        flags.add("python_missing_original")
    if (
        "lower" in prompt
        and not re.search(r"\bascii\b|\benglish (?:letters|alphabet)\b|\ba-z\b", prompt)
        and _lowered_characters(tree)
    ):
        flags.add("python_character_lower")
    tree_prompt = bool(re.search(r"\b(?:tree|nested list|linked list)\b", prompt))
    if (tree_prompt or "list" in prompt or "recurs" in prompt) and not _SHORT_INPUT.search(prompt):
        for fn in ast.walk(tree):
            if isinstance(fn, ast.FunctionDef) and any(
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == fn.name
                and any(_recursive_path(arg, tree_prompt) for arg in call.args)
                for call in ast.walk(fn)
            ):
                flags.add("python_recursion_depth")
                break
    if not any(
        word in prompt
        for word in (
            "recurs",
            "integer",
            "utf-8",
            "unicode",
            "regex",
            "regular expression",
            "valid",
            "triplet",
            "non-digit",
            "average",
            "o(n)",
            "linear time",
            "url",
        )
    ):
        return
    nodes = list(ast.walk(tree))
    calls = [node for node in nodes if isinstance(node, ast.Call)]
    strings = [n.value for n in nodes if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    if "recurs" in prompt and re.search(r"\b(?:[1-9]\d*,?\d{3,}|10\^([3-9]|\d\d))\b", prompt):
        if any(
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == fn.name
            and any(_shrinks_one(arg) for arg in call.args)
            for fn in nodes
            if isinstance(fn, ast.FunctionDef)
            for call in ast.walk(fn)
        ):
            flags.add("python_recursion_bound")
    if (
        "integer" in prompt
        and re.search(
            r"\b(?:any (?:data )?type|invalid|reject|raise|not (?:an? )?(?:non-negative )?integer)\b",
            prompt,
        )
        and not any(isinstance(n, ast.Name) and n.id == "bool" for n in nodes)
    ):
        if any(
            isinstance(c.func, ast.Name)
            and c.func.id == "isinstance"
            and len(c.args) == 2
            and isinstance(c.args[1], ast.Name)
            and c.args[1].id == "int"
            for c in calls
        ):
            flags.add("python_integer_boolean")
    if (
        ("utf-8" in prompt or "unicode" in prompt)
        and "ascii" not in prompt
        and "alphanumeric" in prompt
    ):
        if any("[^" in pattern and "a-z" in pattern.lower() for pattern in strings):
            flags.add("python_ascii_only")
    methods = {c.func.attr for c in calls if isinstance(c.func, ast.Attribute)}
    if (
        methods & {"match", "search"}
        and "valid" in prompt
        and any(s.endswith("$") and not s.endswith(r"\$") for s in strings)
    ):
        flags.add("python_end_anchor")
    if "url" in prompt and "match" in methods and "numeric" not in prompt and "digit" not in prompt:
        if any(
            r"\d+" in pattern and "_id>" in pattern and not pattern.endswith(("$", r"\Z"))
            for pattern in strings
        ):
            flags.add("python_identifier_scope")
    if "non-digit" in prompt and "strings" in prompt and "isdigit" in methods:
        for n in nodes:
            if isinstance(n, ast.comprehension) and len(n.ifs) == 1:
                condition = n.ifs[0]
                if (
                    isinstance(condition, ast.UnaryOp)
                    and isinstance(condition.op, ast.Not)
                    and isinstance(condition.operand, ast.Call)
                    and isinstance(condition.operand.func, ast.Attribute)
                    and condition.operand.func.attr == "isdigit"
                ):
                    flags.add("python_empty_filter")
    if "triplet" in prompt and ("distinct" in prompt or "pythagor" in prompt or "^2" in prompt):
        if any(isinstance(c.func, ast.Name) and c.func.id == "set" for c in calls) and any(
            isinstance(n, ast.In) for n in nodes
        ):
            flags.add("python_distinct_indices")
    if "average" in prompt and re.search(r"\b(?:has no|with no|if there are no)\b", prompt):
        # A group created only when an observation increments its count may never
        # reach the zero branch. A list supplied by the caller can already be empty.
        counters = {
            n.target.slice.value
            for n in nodes
            if isinstance(n, ast.AugAssign)
            and isinstance(n.op, ast.Add)
            and isinstance(n.value, ast.Constant)
            and n.value.value == 1
            and isinstance(n.target, ast.Subscript)
            and isinstance(n.target.slice, ast.Constant)
        }
        if any(
            isinstance(n, ast.IfExp)
            and isinstance(n.body, ast.BinOp)
            and isinstance(n.body.op, ast.Div)
            and isinstance(n.body.right, ast.Subscript)
            and isinstance(n.body.right.slice, ast.Constant)
            and n.body.right.slice.value in counters
            for n in nodes
        ):
            flags.add("python_empty_group")
    if "string" in prompt and ("o(n)" in prompt or "linear time" in prompt):
        buffers = {
            target.id
            for n in nodes
            if isinstance(n, ast.Assign)
            and isinstance(n.value, ast.Constant)
            and n.value.value == ""
            for target in n.targets
            if isinstance(target, ast.Name)
        }
        if buffers and any(
            isinstance(n, ast.AugAssign)
            and isinstance(n.op, ast.Add)
            and isinstance(n.target, ast.Name)
            and n.target.id in buffers
            for loop in nodes
            if isinstance(loop, (ast.For, ast.While))
            for n in ast.walk(loop)
        ):
            flags.add("python_string_growth")


def _shrinks_one(arg):
    if isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Sub):
        return isinstance(arg.right, ast.Constant) and arg.right.value == 1
    if not isinstance(arg, ast.Subscript) or not isinstance(arg.slice, ast.Slice):
        return False
    lo, hi = arg.slice.lower, arg.slice.upper
    return arg.slice.step is None and (
        (hi is None and isinstance(lo, ast.Constant) and lo.value == 1)
        or (
            lo is None
            and isinstance(hi, ast.UnaryOp)
            and isinstance(hi.op, ast.USub)
            and isinstance(hi.operand, ast.Constant)
            and hi.operand.value == 1
        )
    )


def python_contract(user, tree, flags):
    lower = user.lower()
    _python_edges(lower, tree, flags)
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
