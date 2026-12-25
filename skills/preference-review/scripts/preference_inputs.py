"""Read bounded local preference exports. Never load weights or project code."""

import csv
import gzip
import hashlib
import io
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

from audit_preferences import finite_float, unique_keys

ROLES = (
    "train",
    "heldout",
    "prior",
    "updates",
    "schedule",
    "roster",
    "parent",
    "candidates",
    "reference",
)
PATTERNS = {
    "prior": r"(?:prior|sft|parent)_(?:user_turns|prompts)|sft(?:_train)?",
    "train": r"train(?:ing)?|(?:train_)?(?:preferences?|prefs|pairs|comparisons|dpo|simpo)(?:_pairs|_train)?|(?:dpo|simpo)_train_pairs",
    "heldout": r"(?:dev|val|valid|validation)(?:_pairs|_preferences|_comparisons|_prefs)?|(?:pairs|preferences|prefs|comparisons|dpo|simpo)_(?:dev|val|valid|validation)",
    "updates": r"(?:train_)?(?:attempts|updates|telemetry|trainer_state|steps|metrics|training_log)",
    "schedule": r"(?:pair_|train_)?schedule",
    "roster": r"(?:dev_|eval_|panel_)?roster|dev_cases",
    "parent": r"(?:parent|before|baseline|initial|step_0+)(?:_scores|_results|_generations)?",
    "candidates": r"(?:candidate|final|selected|after|last|best|child|(?:checkpoint|step)_\d+)(?:_scores|_results|_generations)?",
    "reference": r"reference(?:_scores)?",
}
SKIP = {
    "node_modules",
    "__pycache__",
    "dist",
    "build",
    "target",
    "site-packages",
    "vendor",
    "venv",
    "env",
    "checkpoints",
    "fixtures",
    "testdata",
    "examples",
    "cache",
    "artifacts_cache",
}
PROTECTED = re.compile(
    r"(?:^|[_.-])(?:locked|blind|tests?|confirmation|secrets?|credentials?|private|hidden|sealed|keys?|holdout)(?:[_.-]|$)",
    re.I,
)
EXT = re.compile(r"\.(jsonl|ndjson|json|csv|tsv|parquet)(?:\.gz)?$", re.I)
SHARD = re.compile(r"(.+?)[_-](\d+)[_-]of[_-](\d+)$")


def discover(root, roles):
    """Find likely exports by name. Do not open unknown files or follow links."""
    matches = defaultdict(list)
    hints, errors = [], []
    for n, (directory, dirs, files) in enumerate(
        os.walk(
            root,
            onerror=lambda _: errors.append("Unreadable directory during inventory."),
        )
    ):
        if n >= 1500:
            errors.append(
                "Directory scan limit reached. Narrow the project root or bind files explicitly."
            )
            break
        folder = Path(directory)
        dirs[:] = sorted(
            d
            for d in dirs
            if not d.startswith((".", "bazel-"))
            and d.lower() not in SKIP
            and not PROTECTED.search(d)
            and not (folder / d).is_symlink()
        )
        for name in sorted(files):
            ext = EXT.search(name)
            if not ext or name.startswith(".") or PROTECTED.search(name):
                continue
            path = folder / name
            if path.is_symlink() or not path.is_file():
                continue
            stem = name[: ext.start()].lower()
            shard = SHARD.fullmatch(stem)
            base = (shard[1] if shard else stem).replace("-", "_")
            role = next(
                (k for k, pat in PATTERNS.items() if re.fullmatch(pat, base)), None
            )
            rel = str(path.relative_to(root))
            if role in roles:
                matches[role].append(rel)
            elif (
                role is None
                and len(hints) < 30
                and re.search(
                    r"preference|dpo|simpo|comparisons|pair|scores|generation|feedback|eval_report",
                    rel,
                    re.I,
                )
            ):
                hints.append(rel)
    if errors:
        return {}, hints, {"inventory": errors[0]}
    plan, ambiguous = {}, {}
    for role, paths in matches.items():
        if role == "candidates":
            # A set of explicitly numbered checkpoints from one directory is ordered.
            # Multiple selected/final names may belong to unrelated runs.
            steps = [
                re.match(r"(?:checkpoint|step)[_-](\d+)", Path(p).name, re.I)
                for p in paths
            ]
            if len(paths) == 1:
                plan[role] = paths
            elif (
                all(steps)
                and len({int(m[1]) for m in steps}) == len(paths)
                and len({Path(p).parent for p in paths}) == 1
            ):
                plan[role] = [
                    p
                    for _, p in sorted(
                        (int(m[1]), p) for m, p in zip(steps, paths, strict=True)
                    )
                ]
            else:
                ambiguous[role] = paths
        elif len(paths) == 1:
            plan[role] = paths[0]
        elif role in ("train", "heldout", "prior") and is_single_set(paths):
            plan[role] = sorted(
                paths, key=lambda p: int(SHARD.fullmatch(EXT.sub("", Path(p).name))[2])
            )
        else:
            ambiguous[role] = paths
    return plan, hints, ambiguous


def is_single_set(paths):
    parts = [SHARD.fullmatch(EXT.sub("", Path(p).name)) for p in paths]
    return (
        all(parts)
        and len(
            {
                (Path(p).parent, m[1], int(m[3]))
                for p, m in zip(paths, parts, strict=True)
            }
        )
        == 1
    )


def check_shards(paths):
    """Fail even for a single file labeled 00000-of-00002."""
    groups = defaultdict(list)
    for path in paths:
        parsed = SHARD.fullmatch(EXT.sub("", Path(path).name))
        if parsed:
            groups[(Path(path).parent, parsed[1], int(parsed[3]))].append(
                int(parsed[2])
            )
    for (_, _, total), indices in groups.items():
        if total != len(indices) or sorted(indices) != list(range(len(indices))):
            raise ValueError(
                f"incomplete or duplicate shards, found {len(indices)} of {total}"
            )


def loads(s):
    return json.loads(
        s,
        object_pairs_hook=unique_keys,
        parse_float=finite_float,
        parse_constant=finite_float,
    )


def records(raw, fmt, role):
    data = raw.decode("utf-8-sig")
    if fmt in ("jsonl", "ndjson"):
        return [loads(line) for line in io.StringIO(data, newline=None)]
    if fmt in ("csv", "tsv"):
        reader = csv.DictReader(
            io.StringIO(data, newline=""), delimiter="," if fmt == "csv" else "\t"
        )
        names = reader.fieldnames or []
        if not names or len(set(names)) != len(names) or "" in names:
            raise ValueError("empty or duplicate column name")
        rows = list(reader)
        if any(None in row or None in row.values() for row in rows):
            raise ValueError("ragged delimited file")
        return rows
    obj = loads(data)
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        if role == "updates" and "log_history" in obj:
            return obj["log_history"]
        keys = [
            k
            for k in (
                "data",
                "rows",
                "examples",
                "pairs",
                "comparisons",
                "cases",
                "results",
                "predictions",
                role,
            )
            if isinstance(obj.get(k), list)
        ]
        if len(keys) == 1:
            return obj[keys[0]]
        if not keys:
            return [obj]
    raise ValueError("need one unambiguous array of records")


def read_file(root, relative, role, budget):
    if (
        not isinstance(relative, str)
        or Path(relative).is_absolute()
        or ".." in Path(relative).parts
    ):
        raise ValueError("use a project-relative path")
    path = root
    for part in Path(relative).parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("choose the original file, not a symbolic link")
    ext = EXT.search(path.name)
    if not ext or not path.is_file():
        raise ValueError("expected a local JSON, JSONL, CSV, TSV or Parquet file")
    fmt = ext[1].lower()
    left = budget["bytes"]
    if path.stat().st_size > left:
        raise ValueError("input size limit exceeded, use a bounded or streaming export")
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rb") as f:
        raw = f.read(left + 1)
    if len(raw) > left:
        raise ValueError("decompressed input exceeds the size limit")
    size = len(raw)
    if fmt == "parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ValueError(
                "use the project's trusted PyArrow environment or export the Parquet rows locally"
            ) from exc
        table = pq.ParquetFile(io.BytesIO(raw))
        md = table.metadata
        size = max(
            size, sum(md.row_group(i).total_byte_size for i in range(md.num_row_groups))
        )
        if size > left or md.num_rows > budget["rows"]:
            raise ValueError("Parquet exceeds review bounds, use a bounded export")
        rows = table.read(use_threads=False).to_pylist()
    else:
        try:
            rows = records(raw, fmt, role)
        except csv.Error as e:
            raise ValueError(
                "malformed delimited input or field larger than the CSV reader permits"
            ) from e
    if (
        not isinstance(rows, list)
        or not rows
        or not all(isinstance(r, dict) for r in rows)
    ):
        raise ValueError("need a nonempty sequence of objects")
    budget["bytes"] -= size
    budget["rows"] -= len(rows)
    if budget["rows"] < 0:
        raise ValueError("too many rows, use a bounded or streaming export")
    return rows, {
        "path": relative,
        "rows": len(rows),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "format": fmt,
    }


# Only names with known units are aliases. In particular "logps" might be a sum,
# mean or reward. Never promote it to a log-probability sum automatically.
ALIASES = {
    "id": ("pair_id", "case_id", "example_id", "sample_id"),
    "prompt": ("instruction", "question", "request"),
    "chosen": ("preferred", "chosen_response", "response_chosen", "accepted"),
    "rejected": ("dispreferred", "rejected_response", "response_rejected", "declined"),
    "chosen_score": ("score_chosen",),
    "rejected_score": ("score_rejected",),
    "chosen_tokens": ("chosen_token_count", "chosen_scored_tokens"),
    "rejected_tokens": ("rejected_token_count", "rejected_scored_tokens"),
    "chosen_sum": ("chosen_logp_sum", "chosen_logprob_sum", "chosen_logps_sum"),
    "rejected_sum": ("rejected_logp_sum", "rejected_logprob_sum", "rejected_logps_sum"),
    "panel": ("panel_id", "panel_sha256"),
    "protocol": ("protocol_id", "protocol_sha256"),
    "checkpoint": ("checkpoint_id", "checkpoint_sha256"),
    "generated": ("generated_text", "output_text"),
    "output_tokens": ("output_token_count", "num_generated_tokens"),
    "pair_count": ("num_pairs",),
}
META = {"source", "domain", "family", "group_id", "id"}
COUNTS = {"chosen_tokens", "rejected_tokens"}
PAIRS = (
    META
    | COUNTS
    | {
        "prompt",
        "chosen",
        "rejected",
        "chosen_score",
        "rejected_score",
        "votes",
        "features",
    }
)
ROSTER = META | COUNTS | {"panel", "case_hash", "chosen", "rejected"}
RANK = COUNTS | {"chosen_sum", "rejected_sum"}
GEN = {"passed", "valid_stop", "output_tokens"}
SCORE = (
    META
    | RANK
    | GEN
    | {
        "panel",
        "protocol",
        "checkpoint",
        "case_hash",
        "generated",
        "independent_passed",
        "stop_at_end",
        "stop_before_end",
        "entropy",
        "chosen_next_logp",
        "rejected_next_logp",
    }
)
LOG = {
    "step",
    "stepped",
    "skipped_reason",
    "pair_count",
    "scored_tokens",
    "consumed_tokens",
    "chosen_nll",
    "rejected_nll",
    "margin",
    "loss",
    "lr",
    "win_rate",
    "grad_norm",
}
FIELDS = {
    "train": PAIRS,
    "heldout": PAIRS,
    "prior": {"prompt", "messages", "user_turns"},
    "updates": LOG,
    "schedule": {"id", "source", "step"} | COUNTS,
    "roster": ROSTER,
    "scores": SCORE,
}


def field(row, key, names):
    options = [names[key]] if key in names else [key, *ALIASES.get(key, ())]
    hits = [n for n in options if n in row]
    if not hits:
        if key in names:
            raise ValueError(f"mapped field for {key} is absent")
        return None
    value = row[hits[0]]
    if any(row[n] != value for n in hits[1:]):
        raise ValueError(f"conflicting aliases for {key}")
    return value


def messages(value, kind):
    if not isinstance(value, list) or not value:
        raise ValueError(f"empty or unsupported {kind} messages")
    for msg in value:
        if (
            not isinstance(msg, dict)
            or set(msg) != {"role", "content"}
            or not isinstance(msg["content"], str)
            or not isinstance(msg["role"], str)
        ):
            raise ValueError(
                "messages need project rendering for tools, metadata or non-text content"
            )
    return value


def canonical(obj):
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )


def prior_turns(item):
    """Ignore assistant responses and retain every complete user turn."""
    if len(item) != 1:
        raise ValueError("need exactly one prior prompt, messages or user_turns field")
    field, value = next(iter(item.items()))
    if field == "messages" or (field == "prompt" and isinstance(value, list)):
        value = [m["content"] for m in messages(value, "prior") if m["role"] == "user"]
    elif field == "prompt":
        value = [value]
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(s, str) and s.strip() for s in value)
    ):
        raise ValueError("need at least one nonempty prior user turn")
    return value


class BlankPair(ValueError):
    """Oriented, fully identified example with an explicitly empty text field."""


def pair_text(item, context):
    """Preserve common chat context. Single assistant replies may use an explicit prompt."""
    p = item.get("prompt")
    a, b = item.get("chosen"), item.get("rejected")
    if context is not None and context != a:
        if p is not None and context != p:
            raise ValueError("messages and explicit context disagree")
        p = messages(context, "context")
    if isinstance(a, dict) and isinstance(b, dict):
        a, b = [a], [b]
    if isinstance(a, list) or isinstance(b, list):
        a, b = messages(a, "chosen"), messages(b, "rejected")
        if (
            a[:-1] != b[:-1]
            or a[-1]["role"] != "assistant"
            or b[-1]["role"] != "assistant"
        ):
            raise ValueError(
                "chat branches must have the same prefix and end in assistant turns"
            )
        if a[:-1]:
            repeated_user = a[-2]["role"] == "user" and p == a[-2]["content"]
            if p is not None and p != a[:-1] and not repeated_user:
                raise ValueError("explicit and embedded chat prompts disagree")
            p = a[:-1]
        a, b = a[-1]["content"], b[-1]["content"]
    if isinstance(p, list):
        chat = messages(p, "prompt")
        turns = [m["content"] for m in chat if m["role"] == "user"]
        if turns and all(s.strip() for s in turns):
            item["user_turns"] = turns
        p = (
            chat[0]["content"]
            if len(chat) == 1 and chat[0]["role"] == "user"
            else canonical(chat)
        )
    if p is None and isinstance(a, str) and isinstance(b, str):
        # Legacy full-dialogue text. Only split on an identical final role boundary.
        turn = "\n\nAssistant:"
        head, mark, answer = a.rpartition(turn)
        other, _, rejection = b.rpartition(turn)
        if mark and head == other and head.lstrip().startswith("Human:"):
            p, a, b = head + mark, answer, rejection
    if any(not isinstance(v, str) for v in (p, a, b)):
        raise ValueError("need the complete prompt, chosen and rejected answers")
    blank = [
        key
        for key, value in (("prompt", p), ("chosen", a), ("rejected", b))
        if not value.strip()
    ]
    if blank:
        raise BlankPair(*blank)
    item.update(prompt=p, chosen=a, rejected=b)


def convert(row, kind, fields, constants, csv_row, occurrences):
    item = {}
    for name in sorted(FIELDS[kind]):
        value = field(row, name, fields)
        if value is None:
            continue
        if (
            name in {"id", "group_id", "checkpoint", "panel", "protocol"}
            and type(value) is int
        ):
            value = str(value)
        if csv_row and name not in META | {
            "prompt",
            "chosen",
            "rejected",
            "generated",
            "protocol",
            "checkpoint",
            "case_hash",
            "panel",
            "skipped_reason",
        }:
            if value == "":
                continue
            value = loads(
                value.lower()
                if name in {"stepped", "passed", "valid_stop", "independent_passed"}
                else value
            )
        if csv_row and name == "skipped_reason" and value == "":
            continue
        item[name] = value
    for key, v in constants.items():
        if key in item and item[key] != v:
            raise ValueError(f"supplied {key} conflicts with row")
        item[key] = v
    if kind in ("train", "heldout", "prior"):
        if any(
            row.get(n) and n not in fields.values()
            for n in ("input", "system", "context", "history", "tools")
        ):
            raise ValueError(
                "additional context needs the project's full prompt renderer"
            )
        if kind == "prior":
            return {"user_turns": prior_turns(item)}
        if (
            "chosen" not in item
            and "rejected" not in item
            and {"response_a", "response_b", "winner"} <= row.keys()
        ):
            side = row["winner"]
            if side not in ("A", "B", "response_a", "response_b"):
                raise ValueError(
                    "winner is not an explicit A or B choice, account for ties and ambiguous labels separately"
                )
            a, b = row["response_a"], row["response_b"]
            item["chosen"], item["rejected"] = (
                (a, b) if side in ("A", "response_a") else (b, a)
            )
        pair_text(item, row.get("messages"))
        if "id" not in item:
            key = hashlib.sha256(
                canonical([item[k] for k in ("prompt", "chosen", "rejected")]).encode()
            ).hexdigest()
            occurrences[key] += 1
            item["id"] = f"local-{key}-{occurrences[key]}"
    return item


def prepare(root, spec, kind, destination, inventory, limits):
    """Write a private, transient normalized export. Keep source-to-line offsets."""
    config = spec if isinstance(spec, dict) else {"path": spec}
    if set(config) - {"path", "columns", "constants"} or "path" not in config:
        raise ValueError(
            "a binding takes path, optional columns and optional identity constants"
        )
    paths = config["path"]
    paths = paths if isinstance(paths, list) else [paths]
    if (
        not paths
        or not all(isinstance(p, str) and p for p in paths)
        or len(paths) != len(set(paths))
    ):
        raise ValueError("need distinct file paths")
    check_shards(paths)
    fields = config.get("columns", {})
    constants = config.get("constants", {})
    if (
        not isinstance(fields, dict)
        or set(fields) - FIELDS[kind]
        or not all(isinstance(v, str) for v in fields.values())
    ):
        raise ValueError("invalid target field or source column")
    if (
        not isinstance(constants, dict)
        or set(constants)
        - (
            FIELDS[kind]
            & {"source", "domain", "family", "checkpoint", "protocol", "panel"}
        )
        or not all(isinstance(v, str) and v.strip() for v in constants.values())
    ):
        raise ValueError("only verified string identities can be supplied as constants")
    budget = limits.copy()
    occurrence = Counter()
    answers = (
        {branch: Counter() for branch in ("chosen", "rejected")}
        if kind in ("train", "heldout")
        else {}
    )
    common = None
    line = 0
    with destination.open("x", encoding="utf-8") as stream:
        for path in paths:
            rows, info = read_file(root, path, kind, budget)
            info.update(first_line=line + 1)
            inventory.append(info)
            for i, row in enumerate(rows, 1):
                try:
                    clean = convert(
                        row,
                        kind,
                        fields,
                        constants,
                        info["format"] in ("csv", "tsv"),
                        occurrence,
                    )
                    if (
                        kind in ("train", "heldout")
                        and ("chosen_score" in clean or "rejected_score" in clean)
                        and "source" not in clean
                    ):
                        clean["source"] = (
                            f"(unidentified source, file {len(inventory)})"
                        )
                    for branch, counts in answers.items():
                        counts[hashlib.sha256(clean[branch].encode()).digest()] += 1
                    print(canonical(clean), file=stream)
                except BlankPair as error:
                    info.setdefault("blank_rows", []).append(
                        {"row": i, "fields": list(error.args)}
                    )
                    continue
                except (ValueError, TypeError) as error:
                    raise ValueError(
                        f"file {len(inventory)} row {i}: {error}"
                    ) from error
                line += 1
                common = set(clean) if common is None else common.intersection(clean)
            if (
                kind == "updates"
                and not all("stepped" in r for r in rows)
                and "stepped" not in fields
            ):
                # Summarize recorded intervals without treating them as individual updates.
                logged = {}
                for key in (
                    "loss",
                    "eval_loss",
                    "learning_rate",
                    "rewards/accuracies",
                    "eval_rewards/accuracies",
                    "rewards/margins",
                ):
                    values = [r[key] for r in rows if type(r.get(key)) in (int, float)]
                    if values:
                        logged[key] = dict(
                            records=len(values), first=values[0], last=values[-1]
                        )
                if logged:
                    info["reported_intervals"] = logged
    if not line:
        raise ValueError(
            "all pairs have blank text fields, see blank_rows for source locations"
        )
    return {
        "common": common,
        "diversity": {
            name: {"distinct": len(counts), "most_frequent": max(counts.values())}
            for name, counts in answers.items()
        },
        "count": line,
        "local_ids": sum(occurrence.values()),
    }
