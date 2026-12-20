"""Anonymous interval counts. Each scan is a record, including missed intervals."""

PASS, FAIL, UNKNOWN = "pass", "fail", "unknown"
FACTS = ("service", "demand", "shade", "space")


def outcome(facts):
    values = [facts.get(k, UNKNOWN) for k in FACTS]
    if not set(values) <= {PASS, FAIL, UNKNOWN}:
        raise ValueError("Invalid state")
    return (
        FAIL if FAIL in values else PASS if all(v == PASS for v in values) else UNKNOWN
    )


def space(tree, trellis):
    return (
        PASS
        if PASS in (tree, trellis)
        else FAIL
        if tree == trellis == FAIL
        else UNKNOWN
    )


def usable(s):
    return s["visible"] and not s["interrupted"]


def waiting(s):
    return sum(s[k] for k in ("sun", "shade", "uncertain"))


def exposure(scans):
    observed = [s for s in scans if usable(s)]
    duration = sum(s["minutes"] for s in observed)
    lost = sum(s["minutes"] for s in scans) - duration
    for s in scans:
        if s["minutes"] <= 0 or (s.get("positions") is not None and s["positions"] < 0):
            raise ValueError("Invalid duration or capacity")
        if usable(s) and any(
            s[k] is None or s[k] < 0 for k in ("sun", "shade", "uncertain")
        ):
            raise ValueError("Missing or negative count")
    total = sum(s["minutes"] * waiting(s) for s in observed)
    low = sum(s["minutes"] * s["sun"] for s in observed)
    high = low + sum(s["minutes"] * s["uncertain"] for s in observed)
    return dict(
        minutes=duration,
        lost=lost,
        waiting=total if duration else None,
        lower=low if duration else None,
        upper=high if duration else None,
        share=low / total if total else None,
        share_upper=high / total if total else None,
        demand_rate=total * 60 / duration if duration else None,
        lower_rate=low * 60 / duration if duration else None,
        upper_rate=high * 60 / duration if duration else None,
    )


def assessable(s):
    return (
        s.get("assessable", True)
        and s.get("weather", "clear") == "clear"
        and s["positions"] is not None
    )


def review(scans, service, tree, trellis, disputed=()):
    totals = exposure(scans)
    occupied = [s for s in scans if usable(s) and waiting(s)]
    complete = bool(scans) and totals["lost"] == 0
    demand = PASS if occupied else FAIL if complete else UNKNOWN
    deficit = any(
        s["sun"] > 0 and assessable(s) and s["positions"] < waiting(s) for s in occupied
    )
    adequate = (
        complete
        and occupied
        and all(assessable(s) and s["positions"] >= waiting(s) for s in occupied)
    )
    facts = dict(
        service=service,
        demand=demand,
        shade=PASS if deficit else FAIL if adequate else UNKNOWN,
        space=space(tree, trellis),
    )
    for fact in disputed:
        facts[fact] = UNKNOWN
    return facts


def shared_rates(library):
    # Keys include date, start and duration. The caller separates service and weather strata.
    if not library:
        return {}
    aligned = {}
    for site, rows in library.items():
        by_time = {(s["date"], s["start"], s["minutes"]): s for s in rows}
        if len(rows) != len(by_time):
            raise ValueError("Duplicate scans at a boarding point")
        aligned[site] = {k: s for k, s in by_time.items() if usable(s)}
    slots = set.intersection(*(set(s) for s in aligned.values()))
    rates = {}
    for i, scans in aligned.items():
        matched = exposure([scans[t] for t in sorted(slots)])
        whole = exposure(library[i])
        rates[i] = dict(
            matched,
            scheduled=whole["minutes"] + whole["lost"],
            lost=whole["lost"],
            interrupted=sum(r["minutes"] for r in library[i] if r["interrupted"]),
            obscured=sum(
                r["minutes"]
                for r in library[i]
                if not r["visible"] and not r["interrupted"]
            ),
            unmatched_visible=whole["minutes"] - matched["minutes"],
        )
    return rates


def practice_agreement(a, b):
    if set(a) != set(b) or not a:
        raise ValueError("Pair practice observations by interval")
    return {
        key: sum(
            abs(a[t][key] - b[t][key])
            if key in ("waiting", "sun")
            else int(a[t][key] == b[t][key])
            for t in a
        )
        / len(a)
        for key in ("waiting", "sun", "service", "shade", "space")
    }
