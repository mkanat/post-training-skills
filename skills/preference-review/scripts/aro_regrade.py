"""Additional checks for saved v2 dev answers. Never execute candidate code on the host."""

import json
import operator
import re


def check_text(kind, prompt, answer):
    """Read the public instructions without consulting the pair labels or project grader."""
    lead, body = prompt.split("\n", 1)
    if kind in ("inline", "lines"):
        return answer == body
    if kind in ("outputs", "paragraphs"):
        marker = lead.split("Separate them with ")[1].split()[0]
        a, b = body.split("\n")
        return answer.split("\n") == [a, marker, b]
    if kind == "prefix":
        label = lead.split(". Copy the identifier")[0].split()[-1]
        return answer == label + " " + body
    if kind == "kv":
        return answer.split("\n") == body.split(", ")
    if kind == "stars":
        label = lead.split("Start with ")[1].split()[0]
        n = int(lead.split("Give exactly ")[1].split()[0])
        entries = answer.split("\n")
        return (
            entries[0] == label
            and len(entries) == n + 1
            and all(x.startswith("* ") for x in entries[1:])
            and [x[2:] for x in entries[1:]] == body.split("; ")
        )
    if kind in ("minimum", "maximum"):
        bound = int(lead.split(" whitespace-separated")[0].split()[-1])
        words = answer.split()
        if not (len(words) >= bound if kind == "minimum" else len(words) <= bound):
            return False
        facts = body.split()
        tail = words[len(facts) :]
        if tail[:2] != ["Registration", "is"] or words[: len(facts)] != facts:
            return False
        remainder = tail[2:]
        if remainder and remainder[0] in ("now", "currently", "also"):
            remainder = remainder[1:]
        return remainder == ["open", "for", "all", "visitors."]
    raise ValueError("unsupported v2 task")


def python_calls(prompt):
    """Derive the requested calculation from the public task, adding new boundary cases."""
    question, *examples = prompt.splitlines()
    spec = re.search(
        r"Return the (sum|count) of list entries x where x (<=?|>=?) (\d+)\.", question
    )
    calls = [
        re.fullmatch(r"assert (\w+)\((\[[\d, -]*\])(?:, (\d+))?\) == (-?\d+)", s)
        for s in examples
    ]
    if not spec or len(calls) != 3 or not all(calls):
        raise ValueError("unknown dev Python prompt format")
    name = calls[0][1]
    sized = calls[0][3] is not None
    public = []
    for call in calls:
        xs = json.loads(call[2])
        if call[1] != name or call[3] != (str(len(xs)) if sized else None):
            raise ValueError("inconsistent function or size in dev examples")
        public.append(xs)
    operation, comparison, limit = spec.groups()
    threshold = int(limit)
    keep = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}[
        comparison
    ]
    inputs = [
        *public,
        [],
        [threshold],
        [-7, threshold + 7],
        [threshold] * 3,
        [threshold + 1],
        [threshold - 1],
        [-19, 0, 4, threshold, threshold + 3, 181, -1, 181],
        [threshold - 3, threshold + 1, threshold - 3, threshold + 1, threshold],
    ]
    args, outputs = [], []
    for xs in inputs:
        selected = [x for x in xs if keep(x, threshold)]
        outputs.append(len(selected) if operation == "count" else sum(selected))
        args.append((xs, len(xs)) if sized else (xs,))
    if outputs[: len(calls)] != [int(c[4]) for c in calls]:
        raise ValueError("public examples disagree with the requested computation")
    return name, tuple(args), tuple(outputs)


def check_content(case, answer, backend):
    if not case.function:
        return check_text(case.kind, case.prompt, answer)
    from aro.train.posttrain_sandbox import SandboxJob, verify_one

    function, args, outputs = python_calls(case.prompt)
    fences = re.findall(r"```[a-zA-Z0-9_+-]*\n(.*?)```", answer, re.DOTALL)
    if len(fences) > 1 or not answer.strip():
        return False
    verdict = verify_one(
        SandboxJob(
            job_id="secondary-check",
            language="python",
            code=fences[0] if fences else answer,
            function_name=function,
            case_args=args,
            expected_outputs=outputs,
        ),
        backend,
    )
    if verdict.infra_error:
        raise ValueError("independent code verification unavailable")
    return verdict.reward == 1


def grade_saved(case, row, backend):
    """Grade only visible content, preserving stop failures as a separate observation."""
    from preference_metrics import integer, text

    if "independent_passed" in row:
        raise ValueError(
            "use original observations without previous independent grades"
        )
    if not isinstance(row.get("generated"), str) or any(
        type(row.get(key)) is not bool for key in ("valid_stop", "passed")
    ):
        raise ValueError("need visible generation and Boolean grade and stop status")
    if (text(row, "stop_reason") == "im_end") != row["valid_stop"]:
        raise ValueError("stop reason and valid_stop disagree")
    return not integer(row, "tool_calls") and check_content(
        case, row["generated"], backend
    )
