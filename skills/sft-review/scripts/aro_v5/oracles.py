"""Independent checks for the prompt grammars used by ARO v5. No task-generator imports."""

import ast
import json
import math
import operator
import re
from fractions import Fraction as Q

BOX = re.compile(r"\\boxed\{([^{}]*)\}")


def independent_math(q):
    # Strip only the known formatting instructions. A second arithmetic
    # instruction would change the question and must not silently disappear.
    p = q.strip().removesuffix(r" Write the final answer inside \boxed{...}.")
    p = p.removesuffix(
        r" Check your work inside a think block, then write the final answer inside \boxed{...}."
    )
    p = p.removesuffix(r" inside \boxed{...}.").removesuffix(".")
    if m := re.fullmatch(r"Compute (-?\d+) \* (-?\d+) - (\d+)", p):
        a, b, c = map(int, m.groups())
        return str(a * b - c)
    if m := re.fullmatch(r"Express (\d+/\d+) \+ (\d+/\d+) as a reduced fraction or integer", p):
        return str(Q(m[1]) + Q(m[2]))
    if m := re.fullmatch(r"Solve for x: (\d+)x ([-+]) (\d+) = (-?\d+)", p):
        return str(Q(int(m[4]) - int(m[2] + m[3]), int(m[1])))
    if m := re.fullmatch(r"Compute (-?\d+) ([-+*/]) (\(-?\d+\)|-?\d+)", p):
        return str(
            {"+": operator.add, "-": operator.sub, "/": operator.truediv, "*": operator.mul}[m[2]](
                Q(m[1]), Q(m[3].strip("()"))
            )
        )
    if m := re.fullmatch(r"Compute gcd\((\d+), (\d+)\)", p):
        return str(math.gcd(int(m[1]), int(m[2])))
    if m := re.fullmatch(r"Reduce the fraction (\d+/\d+) to lowest terms", p):
        return str(Q(m[1]))
    if m := re.fullmatch(r"Is (-?\d+) (<=|==|>) (-?\d+)\? Answer true or false", p):
        return str(
            {"<=": operator.le, "==": operator.eq, ">": operator.gt}[m[2]](int(m[1]), int(m[3]))
        ).lower()
    if m := re.fullmatch(
        r"What is the (integer quotient|remainder) when (\d+) is divided by (\d+)\?", p
    ):
        return str(divmod(int(m[2]), int(m[3]))[int(m[1] == "remainder")])
    return None


def word_problem(q):
    p = q.split(" Write the final")[0].split(" Check your work")[0]
    a = [Q(x) for x in re.findall(r"\d+(?:\.\d+)?", p)]
    if " works from " in p or "seminar runs from" in p:
        h, m, hh, mm, pause = a
        return 60 * (hh - h) + mm - m - pause
    if p.startswith("A bicycle is priced"):
        price, gift, amount, weeks = a
        return price - amount * weeks - gift
    if " saves $" in p and "bicycle costs" in p:
        amount, weeks, gift, total = a
        return total - weeks * amount - gift
    if " pays with " in p:
        x, u, y, v, paid = a
        return (paid - x * u - y * v) * (100 if "cents" in p else 1)
    if " hands a cashier " in p:
        paid, x, u, y, v = a
        return paid - x * u - y * v
    if p.startswith("At a kiosk"):
        x, u, y, v = a
        return (x * u + y * v) * 100
    if " collected " in p:
        x, y, z = a
        plus = [1 if t == "more" else -1 for t in re.findall(r"\b(more|fewer)\b", p)]
        b = x + plus[0] * y
        return x + b + b + plus[1] * z
    if p.startswith("Each gift box"):
        size, n, k, display = a
        return (n * k - display) // size
    if p.startswith("A bakery"):
        n, k, display, size = a
        return (n * k - display) // size
    if " stacks " in p or p.startswith("Team A"):
        x, u, y, v = a
        return abs(x * u - y * v)
    if p.startswith(("During an afternoon", "A workshop")):
        x, u, y, v = a
        return x * u + y * v
    if p.startswith("In room "):
        room, _age, n, k, extra, _distractor, repeat = a
        if room != repeat:
            return None
        return n * k + extra
    if " in locker " in p:
        _other, _locker, n, k, extra = a
        return n * k + extra
    if p.startswith("A pack of"):
        n, price, desired = a
        return desired * price / n
    if " wants to buy " in p:
        desired, n, price = a
        return desired * price / n
    if " who has " in p or " owns " in p:
        diff = [1 if t == "more" else -1 for t in re.findall(r"\b(more|fewer)\b", p)]
        if " who has " in p:
            d, e, x = a
        else:
            x, d, e = a
        return x + d * diff[0] + e * diff[1]
    if "marbles" in p:
        if p.startswith("There are "):
            g, b, r = a
        else:
            r, b, g = a
        return r + 2 * b * r - g
    if p.startswith(("A store started", "A store has")):
        n, units, removed = a
        return n * units - removed
    if p.startswith(("After selling", "A shop sells")):
        removed, n, units = a
        return n * units - removed
    if " parts)" in p or " in the ratio " in p:
        total, x, y = a
        names = re.findall(r"\b[A-Z][a-z]+\b", p)
        if " parts)" in p:
            owners = re.findall(r"([A-Z][a-z]+) \(\d+ parts?\)", p)
            match = re.search(r"go to ([A-Z][a-z]+)", p)
        else:
            owners = names[:2]
            match = re.search(r"does ([A-Z][a-z]+) receive", p)
        if not match:
            return None
        want = match[1]
        if len(owners) != 2 or owners[0] == owners[1] or want not in owners:
            return None
        return total * (x, y)[owners.index(want)] / (x + y)
    if p.startswith("Out of ") or " gives away " in p:
        total, num, den, num2, den2 = a
        return total * (1 - num / den) * (1 - num2 / den2)
    if "%" in p:
        change, after = a
        sign = -1 if ("discount" in p or "reduction" in p) else 1
        return after * 100 / (100 + sign * change)
    return None


def grounded(q, answer):
    target = re.search(r"for Project (\w+) led by (.*?) at hub (\w+)\. Reply with JSON", q)
    if not target:
        return None
    project, _leader, hub = target.groups()
    prices = []
    owners = []
    units = []
    for line in q.splitlines():
        if not line.startswith("[DOC-"):
            continue
        key, body = line[1:].split("] ", 1)
        if body.startswith("Legacy memo:"):
            continue
        if m := re.fullmatch(
            r"Current unit cost for Project (\w+) at hub (\w+) is (\d+) credits\.", body
        ):
            if (m[1], m[2]) == (project, hub):
                prices.append((key, int(m[3])))
        elif m := re.fullmatch(r"Project (\w+) is assigned to lead (.*?) at hub (\w+)\.", body):
            if m.groups() == target.groups():
                owners.append(key)
        elif m := re.fullmatch(r"Hub (\w+) authorized (\d+) units for Project (\w+)\.", body):
            if (m[1], m[3]) == (hub, project):
                units.append((key, int(m[2])))
        else:
            return None
    if any(len(x) > 1 for x in (prices, owners, units)):
        return None
    expected = "INSUFFICIENT_EVIDENCE"
    refs = []
    if owners and prices and units:
        expected = prices[0][1] * units[0][1]
        refs = [owners[0], prices[0][0], units[0][0]]
    try:
        r = json.loads(answer)
        return (
            set(r) == {"answer", "evidence_ids"}
            and type(r["answer"]) is type(expected)
            and r["answer"] == expected
            and sorted(r["evidence_ids"]) == sorted(refs)
        )
    except (ValueError, TypeError, KeyError):
        return False


def tools(ms):
    """Check each action's arguments and compare the final claim to recorded observations."""
    q = ms[1]["content"]
    m = re.match(
        r"(?:Order|We need a quote for) (\d+) units of (SKU-\d+)\. "
        r"Our total budget limit is (-?\d+) credits\.",
        q,
    )
    if not m:
        return None
    count, sku, budget = int(m[1]), m[2], int(m[3])
    try:

        def step(i, name, args):
            [call] = ms[i]["tool_calls"]
            result = ms[i + 1]
            if (
                call["name"] != name
                or call["arguments"] != args
                or result["name"] != name
                or result["tool_call_id"] != call["id"]
            ):
                raise ValueError("wrong action")
            return json.loads(result["content"])

        inventory = step(2, "lookup_inventory", {"sku": sku})
        if inventory["sku"] != sku or inventory["stock"] < count:
            return False
        house = inventory["primary_warehouse"]
        i = 4
        visited = set()
        while i < len(ms) - 1:
            if house in visited:
                return False
            visited.add(house)
            state = step(i, "check_warehouse", {"warehouse": house})
            i += 2
            if state["warehouse"] != house:
                return False
            if state["status"] == "online":
                break
            if state["status"] != "offline":
                return False
            house = state["next_fallback"]
        else:
            return False
        quote = step(i, "quote_shipment", {"warehouse": house, "quantity": count})
        if (
            quote["handling_fee"] != state["handling_fee"]
            or quote["warehouse"] != house
            or quote["quantity"] != count
            or len(ms) != i + 3
        ):
            return False
        total = inventory["unit_price"] * count + quote["shipping_cost"] + quote["handling_fee"]
        r = json.loads(ms[-1]["content"])
        return (
            type(r["total_cost"]) is int
            and type(r["within_budget"]) is bool
            and r == {"total_cost": total, "within_budget": total <= budget, "warehouse": house}
        )
    except (KeyError, ValueError, TypeError, IndexError):
        return False


def prime_sum(start, last):
    if not 0 <= start <= last < 100000:
        return None
    table = bytearray([1]) * (last + 1)
    table[:2] = b"\x00\x00"
    for n in range(2, math.isqrt(last) + 1):
        if table[n]:
            for p in range(n * n, last + 1, n):
                table[p] = 0
    return sum(n for n in range(start, last + 1) if table[n])


def independent_python_task(q):
    if q.startswith("Find the sum of all prime"):
        lo, hi = map(int, re.findall(r"\d+", q))
        return prime_sum(lo, hi)
    if q.startswith("Given records"):
        match = re.search(r"dept == '(\w+)'", q)
        if not match:
            return None
        department = match[1]
        rows = re.findall(
            r"\{'dept': '(\w+)', 'active': (True|False), 'units': (\d+), 'rate': (\d+)\}", q
        )
        if not rows or len(rows) != q.count("'units':"):
            return None
        return sum(
            int(x) * int(y)
            for dept, active, x, y in rows
            if dept == department and active == "True"
        )
    if q.startswith("Given order records"):
        match = re.search(r"qty >= (\d+)", q)
        if not match:
            return None
        cutoff = int(match[1])
        rows = re.findall(r"\('\w+', (\d+), (\d+)\)", q)
        if not rows or len(rows) != q.count("('"):
            return None
        return sum(int(qty) * int(price) for qty, price in rows if int(qty) >= cutoff)
    if q.startswith("Compute the sum of"):
        a, b, m, lo, hi = map(int, re.findall(r"\d+", q))
        if not 0 <= lo <= hi <= 100000:
            return None
        return sum((x * a + b) % m for x in range(lo, hi + 1))
    if q.startswith("For the lowercase string"):
        text = q.split(chr(96))[1]
        description = q.split("over characters that are ")[1].split(". ")[0]
        group = {
            "letters in a-m": "abcdefghijklm",
            "letters in n-z": "nopqrstuvwxyz",
            "letters in r, s, t, l, n, e": "rstlne",
            "vowels (a, e, i, o, u)": "aeiou",
        }[description]
        return sum(i * (ord(ch) - 96) for i, ch in enumerate(text, 1) if ch in group)
    if q.startswith("The snippet below"):
        expected = q.split(chr(96))[1]
        values = list(map(int, re.findall(r"\d+", expected)))
        start, end, plus, div, mod = values[-5:]
        if plus != 1 or not 0 <= start <= end <= 100000 or div <= 0:
            return None
        terms = range(start + (mod - start) % div, end + 1, div)
        if "i * i " in expected:
            return sum(n * n for n in terms)
        return sum(values[0] * n + values[1] for n in terms)
    if q.startswith("A distributor"):
        qty, num, price, ship, sold, rate = map(int, re.findall(r"\d+", q))
        return sold * rate - qty * num * price - ship
    if q.startswith("[DOC-"):
        match = re.search(r"for Project (\w+) at hub (\w+), and write", q)
        if not match:
            return None
        name, city = match.groups()
        facts = re.search(
            rf"Project {name} is assigned to lead .*? at hub {city} with (\d+) authorized units", q
        )
        quote = re.search(
            rf"Active unit cost for Project {name} at hub {city} is (\d+) credits, with a flat hub surcharge of (\d+) credits",
            q,
        )
        if not facts or not quote:
            return None
        return int(facts[1]) * int(quote[1]) + int(quote[2])
    return None


def simple_code(prompt, body):
    """Validate the entire return expression against a restricted arithmetic grammar."""
    prefix = (
        "Write a Python function "
        + chr(96)
        + "solve(nums: list[int]) -> int"
        + chr(96)
        + " returning "
    )
    if not prompt.startswith(prefix):
        return None
    p = prompt[len(prefix) :].replace(chr(96), "")
    if m := re.fullmatch(r"the (sum|count) of elements x with (-?\d+ <[=]? x <[=]? -?\d+)\.", p):
        expr = "1" if m[1] == "count" else "x"
        test = m[2]
    elif m := re.fullmatch(r"the sum of \((x [+-] \d+)\) over all elements (x >=? -?\d+)\.", p):
        expr, test = m.groups()
    elif m := re.fullmatch(
        r"(\d+) times the sum of elements (greater than or equal to|strictly greater than) (-?\d+)\.",
        p,
    ):
        expr = "x * " + m[1]
        test = "x " + (">=" if m[2].endswith("to") else ">") + " " + m[3]
    elif m := re.fullmatch(
        r"the sum of elements (x >=? -?\d+) that are not divisible by (\d+)\.", p
    ):
        expr = "x"
        test = m[1] + " and x % " + m[2] + " != 0"
    else:
        return None
    # Parse syntax only. Both pattern and candidate remain inert.
    required = ast.parse(
        f"def solve(nums: list[int]) -> int:\n    return sum({expr} for x in nums if {test})"
    )
    return True if ast.dump(required) == ast.dump(body) else None
