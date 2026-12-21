"""Frozen comparisons at an equal per-lane capacity, including the control."""

from dataclasses import dataclass

from tools.matrix import ARMS, standard


@dataclass(frozen=True)
class Shape:
    group: str
    length: int
    capacity: int
    counts: tuple[int, ...]

    @property
    def name(self):
        return f"m5-omnicoder-v2-{self.group}-{self.capacity}"


PAIR = Shape("parallel", 50000, 51200, (1, 2))
SCALE = Shape("scaling", 10000, 12288, (1, 2, 4, 8))
SHAPES = {"pair": PAIR, "scale": SCALE}


def cases_for(shape):
    return [
        dict(row, comparison_group=shape.name, context_capacity=shape.capacity,
             subsets=[shape.group])
        for row in standard() if shape.group in row["subsets"]
    ]


def check_schedule(shape, rows):
    expected = [(n, shape.length, 1024, shape.capacity, ARMS) for n in shape.counts]
    got = [(x["concurrency"], x["input_tokens"], x["output_tokens"],
            x["context_capacity"], tuple(x["arms"])) for x in rows]
    if got != expected or any(
        c["content_class"] != "code" or c["decoding"] != "greedy"
        or c["comparison_group"] != shape.name or c["subsets"] != [shape.group]
        or c["case_id"] != f"code-{shape.length}-1024-x{c['concurrency']}"
        for c in rows
    ):
        raise ValueError(f"{shape.name} requires its full matched matrix")


def admit(shape, available):
    # Apply the original allocation floor and two-GiB safety margin to this
    # manifest's exact per-sequence capacity. Check the maximum before starting.
    needs = {
        str(n): 9527501120 + n * (shape.capacity * 32768 + 52690944) + 2 * 1024**3
        for n in shape.counts
    }
    return dict(available=available, required=needs,
                admitted=[int(k) for k, v in needs.items() if v <= min(available, 20426260000)])


def verify_batch(shape, n, rows, mtp):
    if (n not in shape.counts or len(rows) != n
            or len({r["arrival_ns"] for r in rows}) != 1
            or max(r["first_token_ns"] for r in rows) >= min(r["last_token_ns"] for r in rows)):
        raise ValueError("Check simultaneous arrival and active generation overlap")
    for i, r in enumerate(rows):
        stamps = r["token_times_ns"]
        if (r["request_id"] != f"r{i}" or r["actual_input"] != shape.length
                or r["context_capacity"] != shape.capacity or r["actual_output"] != 1024
                or r["cache_hits"] != 0 or len(stamps) != 1024
                or r["first_token_ns"] != stamps[0] or r["last_token_ns"] != stamps[-1]
                or any(a > b for a, b in zip(stamps, stamps[1:]))
                or not r["arrival_ns"] <= r["prefill_start_ns"] < r["prefill_end_ns"] <= stamps[0]
                or bool(r.get("mtp_steps")) != mtp):
            raise ValueError(f"Check lane {i} identity, clocks and decoding")
    if n > 1 and max(r["token_times_ns"][1] for r in rows) >= min(
            r["token_times_ns"][-2] for r in rows):
        raise ValueError("Require interleaved work beyond the first and last tokens")
