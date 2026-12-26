"""Build independent, byte-aligned evidence for published v5 training rows."""

import ast
import hashlib
import json
import re
import warnings
from collections import Counter, defaultdict

from .bundle import digest, load, pack, require
from .if_patterns import rules
from .oracles import (
    BOX,
    grounded,
    independent_math,
    independent_python_task,
    simple_code,
    tools,
    word_problem,
)
from .overlap import panel_hits, panel_index
from .patterns import Templates, probes


def norm(text):
    return digest(" ".join(text.lower().split()).encode())


def plain(ms):
    last_tool = None
    for msg in ms:
        role = msg["role"]
        if role == "tool":
            if last_tool:
                continue
            yield (role, "")
        else:
            yield role, msg["content"]
        last_tool = role == "tool"


def exclusion(ms, fps):
    pairs = list(plain(ms))
    user = "\n".join(t for r, t in pairs if r == "user")
    model = "\n".join(t for r, t in pairs if r == "assistant")
    both = "\n".join(t for r, t in pairs if r in ("assistant", "user"))
    rendered = "\n---\n".join(r + ":" + t for r, t in pairs if r != "assistant")
    return any(h in fps for h in (norm(user), norm(model), norm(both), digest(rendered.encode())))


def status(v):
    return "unknown" if v is None else "pass" if v else "fail"


def assess(r):
    s = r["source"]
    ms = r["messages"]
    a = ms[-1]["content"]
    q = next(m["content"] for m in ms if m["role"] == "user")
    result = {}
    candidates = []
    if s in ("local_math", "local_math_prim", "local_math_word"):
        ans = word_problem(q) if s == "local_math_word" else independent_math(q)
        result["math.box.v1"] = BOX.findall(a) == [str(ans)] if ans is not None else None
        if "inside a think block" in q:
            result["math.requested_trace.v1"] = bool(ms[-1].get("reasoning", "").strip())
    if s == "local_grounded":
        result["records.active.v1"] = grounded(q, a)
    if s == "local_tools":
        result["warehouse.transcript.v1"] = tools(ms)
        if re.search(r"budget limit is -\d+", q):
            candidates.append("negative_budget")
    if s == "local_python_tool":
        ans = independent_python_task(q)
        last = json.loads(ms[-2]["content"])
        result["tool.answer.v1"] = (
            (
                last["ok"] is True
                and last["stdout"].strip() == str(ans)
                and BOX.findall(a) == [str(ans)]
            )
            if ans is not None
            else None
        )
        parses = []
        for i in range(2, len(ms) - 1, 2):
            [call] = ms[i]["tool_calls"]
            observed = json.loads(ms[i + 1]["content"])
            if observed.get("ok") is False and "tool.failed_action" not in candidates:
                candidates.append("tool.failed_action")
            try:
                ast.parse(call["arguments"]["code"])
                ok = not (observed.get("error") or "").startswith("SyntaxError")
            except (ValueError, SyntaxError):
                ok = (observed.get("error") or "").startswith("SyntaxError")
            parses.append(
                ok and call["name"] == "run_python" and call["id"] == ms[i + 1]["tool_call_id"]
            )
        result["tool.parse_outcomes.v1"] = bool(parses) and all(parses)
    if s == "local_if":
        for k, v in rules(q, a).items():
            if k == "if.include.v1" and not v:
                candidates.append("keyword_boundaries")
                result[k] = None
            else:
                result[k] = v
    if r["domain"] == "code":
        fence = chr(96) * 3
        header = fence + "python\n"
        if a.startswith(header) and a.endswith(fence) and a.count(fence) == 2:
            try:
                body = ast.parse(a[len(header) : -len(fence)])
            except RecursionError:
                result["python.parse.v1"] = None
            except (SyntaxError, ValueError):
                result["python.parse.v1"] = False
            else:
                result["python.parse.v1"] = True
                if s == "local_code":
                    result["python.simple_contract.v1"] = simple_code(q, body)
        elif a.startswith(header):
            candidates.append("mixed_python_fences")
    if s == "openmathinstruct2":
        if "gram" in a.lower() and "liter" in a.lower() and re.search(r"\b1,?000\b", a):
            candidates.append("mass_volume")
        if ("%" in q or "percent" in q.lower()) and re.search(
            r"round|fraction|whole|nearest", a, re.I
        ):
            candidates.append("percent_round")
        if re.search(
            r"\b\d+\.\d+\s+(?:students?|people|sheep|children|employees|participants|attendees|teachers|workers|tickets|members|boys|girls|customers|books|cars|bikes|passengers|dogs|cats|visitors|apples|oranges|competitions|games)\b",
            a,
            re.I,
        ):
            candidates.append("fraction_count")
    return result, candidates


def build(bundle, train, out, verified, expected_sha):
    """Keep discovery counts, independent checks and whole-record decisions distinct."""
    fps = set(load(bundle.build / "eval_exclusions.json")["fingerprints"])
    panels = panel_index(train.parent / "held", verified.get("capability_panel_sha256"))
    file_hash = hashlib.sha256()
    stats = defaultdict(Counter)
    counts = defaultdict(Counter)
    templates = Templates()
    n = 0
    with (
        train.open("rb") as stream,
        (out / "checks.jsonl").open("xb") as checks,
        (out / "candidates.jsonl").open("xb") as flags,
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore", SyntaxWarning)
        for n, raw in enumerate(stream, 1):
            file_hash.update(raw)
            r = json.loads(raw)
            ref = f"1:{n}"
            templates.add(r, ref)
            try:
                tests, patterns = assess(r)
                patterns.extend(probes(r))
                hits = panel_hits(panels, r["messages"])
                if hits:
                    patterns.append("capability_overlap")
                    patterns.extend(hits)
            except (
                ArithmeticError,
                IndexError,
                KeyError,
                TypeError,
                ValueError,
                StopIteration,
            ) as exc:
                # Refuse to certify a changed template that breaks an oracle.
                raise ValueError(f"check needs adaptation at {ref}") from exc
            if exclusion(r["messages"], fps):
                patterns.append("frozen_exclusion")
            ruleset = {}
            for key, result in tests.items():
                verdict = status(result)
                stats[key][verdict] += 1
                ruleset[key] = {"status": verdict}
                if result is not True:
                    patterns.append(f"{verdict}.{key}")
            checks.write(pack({"sha256": digest(raw), "checks": ruleset}))
            if patterns:
                scheduled = r["window"] < verified["scheduled_windows"]
                scored = r["scored_tokens"]
                for key in sorted(set(patterns)):
                    counts[key].update(
                        rows=1,
                        scored=scored,
                        scheduled=int(scheduled),
                        scheduled_scored=scored * scheduled,
                    )
                flags.write(
                    pack(
                        {
                            "ref": ref,
                            "window": r["window"],
                            "index": r["index"],
                            "source": r["source"],
                            "scored_tokens": scored,
                            "scheduled": scheduled,
                            "flags": sorted(set(patterns)),
                        }
                    )
                )
    require(
        n == verified["total_records"] and file_hash.hexdigest() == expected_sha,
        "training view changed before reference checks",
    )
    return {"checks": stats, "probes": counts}, templates.describe()
