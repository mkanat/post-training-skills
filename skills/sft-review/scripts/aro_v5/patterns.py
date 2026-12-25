"""Post-review measurements on the frozen training population. Flags are leads."""

import json
import re
from collections import Counter, defaultdict
from hashlib import sha256

from .if_patterns import FREQ

PRONOUN = re.compile(
    r"\b(?:he|she|they|you|him|them|himself|herself|themselves|yourself|yourselves|hers|yours|theirs)\b",
    re.I,
)
BROAD = re.compile(r"\b(?:it|itself|her|his|their|its|your)\b", re.I)
BOUNDARY = re.compile(r"[.!?]+[\"')”\u2019]*\s+(?=[\"'“\u2018(]*[A-Z0-9])")
AGGREGATE = re.compile(r"^\s*SELECT\s+(?:AVG|SUM|COUNT|MIN|MAX)\s+\x60[^\x60]+\x60(?:\s|$)", re.I)
TEXT_LITERAL = re.compile(
    r"=\s*[A-Za-z][A-Za-z0-9]*\s+(?!AND\b|OR\b|LIMIT\b|ORDER\b|GROUP\b|ASC\b|DESC\b)[A-Za-z]+(?:\s|$)",
    re.I,
)


def has_word(pattern, a):
    return any(not m.group().isupper() for m in pattern.finditer(a))


def counts_shape(value):
    if isinstance(value, list):
        for v in value:
            yield from counts_shape(v)
    elif isinstance(value, dict):
        for v in value.values():
            yield from counts_shape(v)
    elif type(value) in (float, int):
        yield value


def instruction_context(prompt, answer):
    """Spot recurring mismatches in generated advice without consulting the generator."""
    if re.search(
        r"\b(?:spring opening|midsummer|early summer|late summer|late spring)\b",
        prompt,
        re.IGNORECASE,
    ) and re.search(r"\b(?:winter|midwinter|December)\b", answer, re.IGNORECASE):
        yield "if.season_conflict"
    if re.search(
        r"\bpolishing tarnished frets with (?:fine )?masking tape\b", answer, re.IGNORECASE
    ):
        yield "if.tape_as_polish"
    requested = re.search(r'Paragraph (\d{1,2}) must start with the word "(\w+)"', prompt)
    if requested and requested[2].casefold() in {
        "notably",
        "practically",
        "additionally",
        "importantly",
        "furthermore",
        "also",
        "specifically",
        "first",
        "beforehand",
        "clearly",
        "finally",
        "meanwhile",
        "overall",
        "ultimately",
        "next",
        "second",
        "regularly",
        "consistently",
    }:
        parts = re.split(r"\n\s*\n", answer)
        index = int(requested[1]) - 1
        if 0 <= index < len(parts) and parts[index].startswith(requested[2] + " "):
            yield "if.missing_opener_comma"


def probes(r):
    s = r["source"]
    m = r["messages"]
    q = next(x["content"] for x in m if x["role"] == "user")
    a = m[-1]["content"]
    system = m[0]["content"] if m[0]["role"] == "system" else ""
    if s == "local_if":
        yield from instruction_context(q, a)
    if s == "smoltalk2_summarize":
        if len(m) != 3:
            return
        n = len(BOUNDARY.findall(a)) + 1
        if (
            "up to three sentences" in system
            and "without using second or third person pronouns" in system
        ):
            yield "summary.three"
            core = has_word(PRONOUN, a)
            broad = core or has_word(BROAD, a)
            if core:
                yield "summary.core_forms"
            if broad:
                yield "summary.broader_forms"
            if n > 3:
                yield "summary.over_three"
            if core or n > 3:
                yield "summary.either_core_or_length"
            if broad or n > 3:
                yield "summary.either_broader_or_length"
        elif "in one very short sentence" in system:
            yield "summary.one"
            if n > 1:
                yield "summary.over_one"
    if s.startswith("smoltalk2_system"):
        answers = [x["content"] for x in m if x["role"] == "assistant"]
        if system == "Always respond in exactly 10 words.":
            yield "system.ten"
            if any(len(x.split()) != 10 for x in answers):
                yield "system.whitespace_not_ten"
        if system == "Never include punctuation marks in the response":
            yield "system.no_punctuation"
            if any(re.search(r"[.,?!]", x) for x in answers):
                yield "system.has_punctuation"
    if s == "synth_apigen":
        if len(m) != 3:
            return
        calls = m[-1]["tool_calls"]
        yield "api.all"
        if not re.search(r"\d", q):
            yield "api.no_digits"
            nums = {x for call in calls for x in counts_shape(call["arguments"]) if abs(x) >= 10}
            relevant = {t["function"]["name"]: t["function"] for t in m[0]["tools"]}
            descriptions = json.dumps([relevant[c["name"]] for c in calls])
            unseen = {
                x
                for x in nums
                if not re.search(r"(?<!\d)" + re.escape(str(x)) + r"(?!\d)", descriptions)
            }
            if len(unseen) >= 3:
                yield "api.three_numbers"
    if s == "smoltalk2_table_gpt" and '"SQL"' in q:
        yield "table.sql_prompt"
        try:
            body = json.loads(a).get("SQL")
        except (ValueError, AttributeError):
            body = None
        if isinstance(body, str):
            yield "table.sql"
            if AGGREGATE.search(body):
                yield "table.bare_aggregate"
            if TEXT_LITERAL.search(body):
                yield "table.bare_multiword"
            if AGGREGATE.search(body) or TEXT_LITERAL.search(body):
                yield "table.sql_either"
            if re.search(r"\bFROM\s+table\b", body, re.I):
                yield "table.unquoted_table"
    if s == "local_chat" and "Rewrite these facts" in q:
        bullets = re.search(r"exactly (\d+) bullet lines", q)
        u = re.search(r"- Units: (\d+)", q)
        t = re.search(r"- Latency: (\d+) ms", q)
        if not (bullets and u and t):
            return
        count = int(bullets[1])
        if count not in (2, 3, 4, 5):
            return
        text = "\n".join(a.splitlines()[1:])
        if len(a.splitlines()) != count + 1:
            yield "rewrite.wrong_line_count"
        units, latency = u[1], t[1]
        has_units = bool(re.search(r"\b" + units + r"\b", text)) and bool(
            re.search(r"\bunits?\b", text, re.I)
        )
        has_latency = bool(re.search(r"\b" + latency + r"\s*ms\b", text, re.I))
        yield "rewrite.all"
        yield "rewrite.n" + str(count)
        if not has_latency:
            yield "rewrite.no_latency"
        if not has_units:
            yield "rewrite.no_units"
    if s == "local_code_contract" and "val = int(val_s.strip())" in a:
        yield "code.kv_all"
        if "keeps integer values satisfying" in q:
            yield "code.kv_filter"
    if s == "local_if" and (match := FREQ.search(q)):
        yield "if.word_count"
        word, rel, target = match.groups()
        substr = a.casefold().count(word.casefold())
        count = len(re.findall(r"\b" + re.escape(word) + r"\b", a, re.I))
        if (substr >= int(target)) != (rel == "at least"):
            yield "if.substring_mismatch"
        if (count >= int(target)) != (rel == "at least"):
            yield "if.misses"


class Templates:
    """Count recurring forms. Store a pointer to each pattern instead of private text."""

    def __init__(self):
        self.counts = defaultdict(Counter)
        self.first = {}

    def add(self, record, ref):
        source = record["source"]
        ms = record["messages"]

        def count(name, text):
            key = sha256(text.encode()).hexdigest()
            self.counts[source, name][key] += 1
            self.first.setdefault((source, name, key), ref)

        if source.startswith("local_"):
            q = " ".join(x["content"] for x in ms if x["role"] == "user")
            stem = q.split(" Write the final")[0].split(" Check your work")[0]
            numbers = re.sub(r"\d+(?:\.\d+)?", "#", stem)
            count("numeric_template", numbers)
            if source == "local_math_word":
                count("word_problem_shape", re.sub(r"\b[A-Za-z]+\b", "w", numbers))
            if source == "local_grounded":
                count("question_shape", re.sub(r"\d+|[A-Z][a-z]+", "_", q.splitlines()[-1]))
            if source in ("local_chat", "local_if", "local_format_chat"):
                count("last_line_start", q.splitlines()[-1][:21])
        if record["domain"] == "code":
            count("answer_start", ms[-1]["content"].partition("\n")[0][:13])

    def describe(self):
        return [
            {
                "source": source,
                "pattern": name,
                "unique": len(counts),
                "rows": sum(counts.values()),
                "most_common": [
                    {"count": n, "ref": self.first[source, name, key], "sha256": key}
                    for key, n in counts.most_common(400)
                ],
            }
            for (source, name), counts in sorted(self.counts.items())
        ]
