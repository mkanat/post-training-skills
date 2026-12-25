"""Independently read explicit single-word requirements out of the actual prompts."""

import re
from collections import Counter

FREQ = re.compile(r'Use the word "([A-Za-z]+)" (at least|less than) (\d+) times\.')
ONCE = re.compile(r'Use the word "([A-Za-z]+)" at least once\.')
TERMS = re.compile(
    r"(?:Include the keywords|Be sure to mention|Your answer must (?:include the keywords|contain the terms)) "
    r'((?:"[A-Za-z]+"(?:, )?)+)\.'
)
AVOID = re.compile(
    r"(?:Do not use any of the forbidden words|Do not include the words|Avoid using the forbidden words|"
    r'Make sure none of these words appear:) ((?:"[A-Za-z]+"(?:, )?)+)\.'
)
LETTER = re.compile(r'Ensure the letter "([A-Za-z])" appears (at least|less than) (\d+) times\.')


def rules(prompt, answer):
    result = {}
    words = Counter(re.findall(r"\b\w+\b", answer.casefold()))
    for m in ONCE.finditer(prompt):
        result["if.word_count.v1"] = (
            result.get("if.word_count.v1", True) and words[m[1].casefold()] >= 1
        )
    for m in FREQ.finditer(prompt):
        term, rel, n = m.groups()
        result["if.word_count.v1"] = result.get("if.word_count.v1", True) and (
            words[term.casefold()] >= int(n)
        ) == (rel == "at least")
    for m in LETTER.finditer(prompt):
        term, rel, n = m.groups()
        result["if.letter_count.v1"] = result.get("if.letter_count.v1", True) and (
            answer.casefold().count(term.casefold()) >= int(n)
        ) == (rel == "at least")
    for name, expr, required in [("include", TERMS, True), ("exclude", AVOID, False)]:
        vals = [
            w for m in expr.finditer(prompt) for w in re.findall(r'"([a-z]+)"', m[1].casefold())
        ]
        if vals:
            result[f"if.{name}.v1"] = all((words[w] > 0) == required for w in vals)
    return result
