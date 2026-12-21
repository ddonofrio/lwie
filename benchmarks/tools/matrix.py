"""Fixed cases and reciprocal process schedules, independent of engine adapters."""

SWEEP = tuple(range(10_000, 110_001, 10_000))
INPUTS = sorted({128, 512, 2048, 8192, 16384, 32768, 65536, *SWEEP})
OUTPUTS = (128, 512, 1024)
CONCURRENCY = (1, 2, 4, 8)
MODES = ("greedy", "sampled")
CONTENT = ("code", "prose", "conversation")
ARMS = ("llama", "lwie", "llama-mtp", "lwie-mtp")


def standard():
    """Case skeletons. Supply the actual lane fixtures and digests before freezing."""

    def case(n, c, kind, subsets, arms):
        key = f"{kind}-{n}-1024-x{c}"
        return dict(
            case_id=key,
            workload_id=key,
            comparison_group="standard-v1",
            dataset_id=f"{kind}-v1",
            content_class=kind,
            input_tokens=n,
            output_tokens=1024,
            concurrency=c,
            context_capacity=131072,
            decoding="greedy",
            subsets=subsets,
            arms=list(arms),
            lanes=[],
        )

    rows = []
    for n in SWEEP:
        groups = ["sweep"]
        arms = list(ARMS)
        if n == 10_000:
            groups.extend(["scaling", "mtp"])
        if n == 50_000:
            groups.append("parallel")
        if n == 100_000:
            groups.append("history")
            arms.append("lwie-previous")
        rows.append(case(n, 1, "code", groups, arms))
    rows.append(case(50_000, 2, "code", ["parallel"], ARMS))
    rows.extend(case(10_000, c, "code", ["scaling"], ARMS) for c in (2, 4, 8))
    rows.extend(
        case(10_000, 1, k, ["mtp"], ARMS[2:]) for k in ("prose", "conversation")
    )
    return rows


def rotations(arms, count):
    arms = list(arms)
    if not arms:
        return []
    if len(arms) == 5 and count == 8:
        # Keep the four engine modes in their original mirrored order as the
        # fifth build moves from the start to the end of the block.
        first = rotations(arms[:4], 4)
        for i, order in enumerate(first):
            order.insert(i, arms[4])
        return first + [order[::-1] for order in first]
    cycle = [arms[i:] + arms[:i] for i in range(len(arms))]
    cycle += [r[::-1] for r in cycle]
    return [cycle[i % len(cycle)] for i in range(count)]


def _events(manifest):
    p = manifest["protocol"]
    for index, c in enumerate(manifest["cases"]):

        def event(phase, iteration, order, arm, index=index, c=c):
            pair = f"case{index}-{phase}-{iteration}"
            return dict(
                case_id=c["case_id"],
                phase=phase,
                iteration=iteration,
                order=order,
                engine=arm,
                trial_id=f"{pair}-{order}",
                pair_id=pair,
                warmup=phase == "warmup",
            )

        ok = []
        for i, k in enumerate(c["arms"]):
            if c["case_id"] in manifest["engines"][k]["unsupported"]:
                yield event("measure", 0, i + 1, k)
            else:
                ok.append(k)
        if not ok:
            continue
        if c["case_id"] == p["default_check"]:
            for i in (1, 2):
                yield event("default-check", 1, i, manifest["candidate"])
        # Two copies of the same reference binary, in ABBA BAAB order.
        ref = manifest["baseline"] if manifest["baseline"] in ok else ok[0]
        for j in range(p["aa_blocks"]):
            for i, _ in enumerate("ABBABAAB"):
                yield event("aa", j + 1, i + 1, ref)
        for j, order in enumerate(rotations(ok, p["warmups"])):
            for i, arm in enumerate(order):
                yield event("warmup", j + 1, i + 1, arm)
        for j, order in enumerate(rotations(ok, p["repetitions"])):
            for i, arm in enumerate(order):
                yield event("measure", j + 1, i + 1, arm)


def plan(manifest):
    """Check defaults across the campaign before launching any scored case."""
    events = list(_events(manifest))
    return iter(
        sorted(
            events, key=lambda x: (x["iteration"] != 0, x["phase"] != "default-check")
        )
    )
