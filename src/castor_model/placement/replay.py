"""One-crew replay. Only the purchase callback can access concealed records."""

from itertools import product

from castor_model.placement.exposure import (
    FACTS,
    FAIL,
    PASS,
    UNKNOWN,
    outcome,
    shared_rates,
)

POLICIES = ("heat", "conventional", "routine", "castor", "cost")
BASE = "origin"


def order(sites, rates, heat_only=False, upper=False, reverse_ties=False):
    key = "upper_rate" if upper else "lower_rate"

    def available(k):
        return bool(sites) and all(rates.get(i, {}).get(k) is not None for i in sites)

    demand = not heat_only and available("demand_rate")
    exposure = demand and available(key)

    def priority(i):
        heat = sites[i]["heat"]
        return (
            heat is None,
            -rates[i][key] if exposure else 0,
            -rates[i]["demand_rate"] if demand else 0,
            -heat if heat is not None else 0,
            -i if reverse_ties else i,
        )

    return sorted(sites, key=priority), (
        "exposure" if exposure else "demand" if demand else "heat"
    )


def move(action, clock, location, travel, minutes=None):
    dest = action.get("location") or location
    transit = travel[location, dest]
    start = clock + transit
    if action.get("start") is not None:
        if start > action["start"]:
            return None
        start = action["start"]
        cost = action["end"] - start
    else:
        cost = action["minutes"]
    # A longer realized action can overrun a slot. An early finish cannot release a booked crew.
    duration = (
        cost
        if minutes is None
        else max(cost, minutes)
        if action.get("start") is not None
        else minutes
    )
    if duration <= 0 or transit < 0:
        raise ValueError("Invalid cost")
    return start + duration, dest, transit, start - clock - transit


def feasible(facts, actions, clock, location, travel, deadline):
    """Yield each first action that permits a same-site completion and return."""
    for a in actions:
        missing = [f for f in a["facts"] if facts[f] == UNKNOWN]
        if not missing or any(facts[k] != PASS for k in a.get("requires", ())):
            continue
        step = move(a, clock, location, travel)
        if step is None:
            continue
        finish, dest, _, _ = step
        if finish + travel[dest, BASE] > deadline:
            continue
        assumed = dict(facts, **{k: PASS for k in missing})
        rest = [b for b in actions if b["slot"] != a["slot"]]
        if outcome(assumed) == PASS or next(
            feasible(assumed, rest, finish, dest, travel, deadline), None
        ):
            yield a, step


def provisional(priority, state, cap):
    return (
        [i for i in priority if outcome(state[i]) == PASS]
        + [i for i in priority if outcome(state[i]) == UNKNOWN]
    )[:cap]


def changes(action, priority, state, cap):
    i = action["id"]
    missing = [k for k in action["facts"] if state[i][k] == UNKNOWN]
    choices = set()
    for vals in product((PASS, FAIL), repeat=len(missing)):
        test = {**state, i: {**state[i], **dict(zip(missing, vals))}}
        choices.add(tuple(sorted(provisional(priority, test, cap))))
    return sorted(choices)


def validate_booking(action, scans):
    if action.get("start") is None:
        return  # Remote evidence review has no crew booking.
    expected = action["start"]
    for s in sorted(scans, key=lambda x: x["start"]):

        def minute(t):
            h, m = map(int, t.split(":"))
            return 60 * h + m

        if (s["site"], s["direction"], s["date"], minute(s["start"])) != (
            action["id"],
            action["direction"],
            action["date"],
            expected,
        ):
            raise ValueError("Observation does not match booking")
        expected += s["minutes"]
        if minute(s["end"]) != expected:
            raise ValueError("Scan duration mismatch")
    if expected != action["end"]:
        raise ValueError("Incomplete observation ledger")


def replay(
    policy,
    sites,
    actions,
    buy,
    travel,
    budget,
    cap,
    crew=1,
    start=0,
    setup=0,
    upper=False,
    reverse_ties=False,
):
    if policy not in POLICIES or min(crew, cap) <= 0 or setup < 0 or setup > budget:
        raise ValueError("Invalid policy or capacity")
    if len({(s["site"], s["direction"]) for s in sites.values()}) != len(sites):
        raise ValueError("Merge aliases before replay")
    pending = {a["slot"]: a for a in actions}
    if len(pending) != len(actions):
        raise ValueError("Repeated slot identifier")
    state = {
        i: {k: s["facts"].get(k, UNKNOWN) for k in FACTS} for i, s in sites.items()
    }
    initial = {i: s.get("rates", {}) for i, s in sites.items()}
    priority, mode = order(sites, initial, policy == "heat", upper, reverse_ties)
    location, clock, deadline = BASE, start + setup / crew, start + budget / crew
    ledger, blocks, visible = [], {}, []
    attempts, failures, transit, wait = 0, 0, 0, 0
    reason = "no_completion"
    while True:
        active = {i: sites[i] for i in priority if outcome(state[i]) != FAIL}
        if (
            policy in ("routine", "castor")
            and active
            and all(i in blocks for i in active)
        ):
            rates = shared_rates({i: blocks[i] for i in active})
            if all(r["minutes"] for r in rates.values()):
                priority, mode = order(active, rates, False, upper, reverse_ties)
        passed = [i for i in priority if outcome(state[i]) == PASS]
        if len(passed) >= cap:
            reason = "capacity"
            break
        options = []
        for i in priority:
            if outcome(state[i]) == UNKNOWN:
                menu = [a for a in pending.values() if a["id"] == i]
                options.extend(
                    feasible(state[i], menu, clock, location, travel, deadline)
                )
        if not options:
            reason = (
                "time"
                if clock + travel[location, BASE] >= deadline
                else "no_completion"
            )
            break
        possible = [
            i for i in priority if i in passed or any(a["id"] == i for a, _ in options)
        ]
        short = provisional(possible, state, cap)
        effects = {a["slot"]: changes(a, possible, state, cap) for a, _ in options}
        relevant = [o for o in options if len(effects[o[0]["slot"]]) > 1]
        fallback = policy == "castor" and not relevant

        def select(option, priority=priority, clock=clock, fallback=fallback):
            a, (end, _, _, _) = option
            idx = priority.index(a["id"])
            standard = min(
                FACTS.index(f) for f in a["facts"] if state[a["id"]][f] == UNKNOWN
            )
            key = (
                ((end - clock) * crew, idx)
                if policy in ("cost", "castor") and not fallback
                else (idx, standard)
            )
            return (*key, a["action"], end, a["slot"])

        act, planned = min(
            relevant if policy == "castor" and relevant else options, key=select
        )
        i, slot = act["id"], act["slot"]
        del pending[slot]
        prior = list(visible)
        result = buy(slot)
        finish, dest, ride, waiting = move(
            act, clock, location, travel, result.get("actual")
        )
        transit += ride
        wait += waiting
        attempts += int(act.get("location") is not None and dest != location)
        over = finish + travel[dest, BASE] > deadline
        revealed = {}
        if not over:
            visible.append(result["evidence"])
            if result.get("failed"):
                failures += 1
            else:
                revealed = result["facts"]
                if not set(revealed) <= set(act["facts"]):
                    raise ValueError("Check revealed unregistered facts")
                for key, value in revealed.items():
                    old = state[i][key]
                    if value != UNKNOWN:
                        state[i][key] = value if old in (UNKNOWN, value) else UNKNOWN
                if "scans" in result:
                    validate_booking(act, result["scans"])
                    if (
                        any(s.get("boarding", 0) for s in result["scans"])
                        and revealed.get("service") != PASS
                    ):
                        raise ValueError("Observed boarding must reveal service")
                    if not {"shade", "demand"} <= set(act["facts"]):
                        raise ValueError("Unregistered exposure disclosure")
                    blocks[i] = result["scans"]
        ledger.append(
            dict(
                step=len(ledger) + 1,
                crew=crew,
                clock=clock,
                location=location,
                visible=prior,
                priority=priority,
                mode=mode,
                provisional=short,
                changes=effects,
                slot=slot,
                action=act["action"],
                id=i,
                fallback=fallback,
                expected=planned[0],
                finish=finish,
                travel=ride * crew,
                wait=waiting * crew,
                revealed=revealed,
                evidence=None if over else result["evidence"],
                failed=None if over else bool(result.get("failed")),
                cost=(finish - clock) * crew,
                remaining=budget - (finish - start + travel[dest, BASE]) * crew,
            )
        )
        location, clock = dest, finish
        if over:
            reason = "overrun_withheld"
            break
    back = travel[location, BASE]
    spent = (clock - start + back) * crew
    return dict(
        policy=policy,
        locked=[i for i in priority if outcome(state[i]) == PASS][:cap],
        unresolved=sorted(i for i in state if outcome(state[i]) == UNKNOWN),
        facts=state,
        reason=reason,
        mode=mode,
        missing_heat=sum(s["heat"] is None for s in sites.values()),
        cost=spent,
        unused=max(0, budget - spent),
        overrun=max(0, spent - budget),
        setup=setup,
        travel=(transit + back) * crew,
        return_cost=back * crew,
        waiting=wait * crew,
        checks=len(ledger),
        failed=failures,
        visits=attempts,
        trace=ledger,
    )


def score(run, labels, cap, rates):
    selected = run["locked"]
    passed = [i for i in selected if labels.get(i, UNKNOWN) == PASS]
    covered = [i for i in passed if rates.get(i, {}).get("lower_rate") is not None]
    return dict(
        confirmed=len(passed),
        confirmed_ids=passed,
        unknown=[i for i in selected if labels.get(i, UNKNOWN) == UNKNOWN],
        rejected=[i for i in selected if labels.get(i) == FAIL],
        empty=cap - len(selected),
        per_confirmed=run["cost"] / len(passed) if passed else None,
        burden=sum(rates[i]["lower_rate"] for i in covered) if covered else None,
        covered=len(covered),
        missing_burden=len(passed) - len(covered),
    )


def superiority(scores, independent):
    pairs = [
        paired(scores["castor"], s) for key, s in scores.items() if key != "castor"
    ]
    return bool(
        independent
        and pairs
        and all(p["difference"] > 0 and p["lower"] > 0 for p in pairs)
    )


def paired(a, b):
    diff = a["confirmed"] - b["confirmed"]
    return dict(
        difference=diff,
        lower=diff - len(set(b["unknown"]) - set(a["unknown"])),
        upper=diff + len(set(a["unknown"]) - set(b["unknown"])),
    )
