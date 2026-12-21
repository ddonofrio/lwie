"""Qualify paired native execution at 51,200 positions per lane in a separate archive."""

import argparse
import csv
import io
import os
import platform
import subprocess
import time
from pathlib import Path
from uuid import uuid4

from campaign import CURRENT
from inputs import REVISION
from measure import exclusion
from preflight import MODULE
from tools.aggregate import comparison, describe, draws, span
from tools.matrix import rotations
from tools.metrics import NS, require
from tools.runner import clock, identity, snapshot
from tools.validate import HOME, checksum, digest, lines, read, tokens, utc, write

CACHE = "LWIE_FIRST_PROJECTION_CACHE"
SCREEN = "LWIE_PAIRED_SAMPLING"
ARMS = {
    "plain": {CACHE: "0", SCREEN: "0"},
    "cache": {SCREEN: "0"},
    "screen": {CACHE: "0"},
    "default": {},
}
VISITS = ("first", "reset")
INPUT, OUTPUT, CAPACITY = 10_000, 1_024, 51_200
EOG = (248044, 248046, 248063, 248064, 248065)
BUDGET, REST, TIMEOUT = 4 * NS, 30, 1400
BOOTSTRAP, SEED = 10_000, 424242
METRICS = ("first_ns", "decode_ns", "total_ns")
CONTRASTS = (
    "plain-cache",
    "plain-screen",
    "plain-default",
    "cache-default",
    "screen-default",
)
EXPECTED = {
    **MODULE,
    "context": CAPACITY,
    "input_tokens": [INPUT] * 2,
    "output_limit": OUTPUT,
    "output_tokens": [OUTPUT] * 2,
    "mode": "recommended",
    "eos": 248046,
    "sampling": {
        "temperature": 0.6,
        "top_k": 20,
        "top_p": 0.95,
        "min_p": 0,
        "presence_penalty": 0,
        "frequency_penalty": 0,
        "repeat_penalty": 1,
        "penalty_last_n": 64,
        "seed": 20261219,
    },
}


def schedule():
    events = []

    def add(phase, number, order, arm, label=""):
        events.append(
            {
                "trial": len(events) + 1,
                "phase": phase,
                "round": number,
                "order": order,
                "arm": arm,
                "label": label,
            }
        )

    for i, label in enumerate("ABBABAAB", 1):
        add("aa", 1, i, "plain", label)
    for i, arm in enumerate(ARMS, 1):
        add("warmup", 1, i, arm)
    for n, order in enumerate(rotations(ARMS, 8), 1):
        for i, arm in enumerate(order, 1):
            add("measure", n, i, arm)
    return events


def protocol():
    return {
        "id": "OMNI-M5-PAIR-01",
        "scope": "Two native code lanes with one resident OmniCoder-9B Q8_0. Separate from #9 standard comparisons.",
        "hypothesis": "Reusing first-layer projections and screening vocabulary rows at five bits each reduce joint decode time, separately and together, with identical sampled token IDs.",
        "reference": "First visit of the first unscored plain process. Require both lanes and both visits to match on every process.",
        "stopping": "Stop on any failed process, host exclusion, early EOG, ID difference, route or reset error, or A/A range above budget on either visit.",
        "host": "Require AC power, normal memory pressure, clear thermal and performance reports, positive elapsed time and absolute host clock drift change at most 100 ms.",
        "clock": "Native monotonic nanoseconds. Prompt processing runs in lane order. Joint decoding covers 1,023 paired steps after both first IDs. Loaded total includes native reset on the second visit.",
        "inference": "Report first and reset separately. Compare the eight matched rounds with signed control minus candidate savings and 95% paired bootstrap intervals. Confirmation requires positive savings every round and noise within budget and one fifth of median savings.",
        "contrasts": list(CONTRASTS),
        "metrics": list(METRICS),
        "noise_budget_ns": BUDGET,
        "bootstrap_samples": BOOTSTRAP,
        "bootstrap_seed": SEED,
        "rest_s": REST,
        "timeout_s": TIMEOUT,
        "setup": EXPECTED,
        "eog": list(EOG),
        "switches": ARMS,
        "schedule": schedule(),
        "corpus": REVISION,
    }


def environment(arm):
    return {
        k: os.environ[k] for k in ("PATH", "TMPDIR", "HOME", "LANG") if k in os.environ
    } | ARMS[arm]


def cache_counts(ids):
    """Replay the four-way replacement policy over the inputs to each joint step."""
    sets = [[(-1, None)] * 4 for _ in range(64)]
    hits = 0
    for step, pair in enumerate(zip(ids[0][:-1], ids[1][:-1], strict=True)):
        hit = True
        for token in dict.fromkeys(pair):
            group = sets[((token * 0x9E3779B9) & 0xFFFFFFFF) >> 26]
            slot = next((i for i, (_, key) in enumerate(group) if key == token), None)
            if slot is None:
                hit = False
                # Protect a partner that is already resident in this set.
                available = [i for i, (_, key) in enumerate(group) if key not in pair]
                slot = min(available, key=lambda i: group[i][0])
            group[slot] = (step, token)
        hits += hit
    return hits, len(ids[0]) - 1 - hits


def check_ids(ids, reference):
    require(len(ids) == 2, "Two output lanes")
    for lane, actual in enumerate(ids):
        require(
            tokens(actual) and len(actual) == OUTPUT and max(actual) < 248320,
            f"Lane {lane + 1} output budget and vocabulary",
        )
        require(set(actual[:-1]).isdisjoint(EOG), f"Lane {lane + 1} early EOG")
        if reference is not None and actual != reference[lane]:
            for i, (wanted, got) in enumerate(
                zip(reference[lane], actual, strict=True)
            ):
                require(
                    wanted == got,
                    f"Lane {lane + 1} token {i} expected {wanted}, received {got}",
                )


def check_route(arm, raw):
    cache, screen = CACHE not in ARMS[arm], SCREEN not in ARMS[arm]
    require(
        raw["first_projection_cache"] is cache and raw["five_bit_vocabulary"] is screen,
        f"{arm} effective switches",
    )
    steps = OUTPUT - 1
    require(
        raw["paired_steps"] == steps
        and raw["filtered_passes"] == (steps if screen else 0),
        f"{arm} five-bit passes",
    )
    counts = cache_counts(raw["ids"]) if cache else (0, 0)
    require(not cache or min(counts) > 0, "Prompt exercises saves and restores")
    require(
        (raw["cache_restores"], raw["cache_saves"]) == counts,
        f"{arm} projection cache replay {counts}",
    )


def check_range(values, visit, key):
    require(len(values) == 8, "Eight A/A observations")
    spread = span(values)
    require(spread <= BUDGET, f"A/A {visit} {key} spread {spread} exceeds {BUDGET}")
    return spread


def calibration(rows):
    return {
        v: {
            k: check_range(
                [r[k] for r in rows if r["visit"] == v and r["phase"] == "aa"], v, k
            )
            for k in METRICS
        }
        for v in VISITS
    }


def analyze(rows):
    samples = draws(8, BOOTSTRAP, SEED)
    summary = {"aa_ranges_ns": calibration(rows)}
    for visit in VISITS:
        rounds = {
            (r["round"], r["arm"]): r
            for r in rows
            if r["phase"] == "measure" and r["visit"] == visit
        }
        require(len(rounds) == 32, "Eight complete four-arm rounds")
        series = {
            arm: {
                k: [rounds[n, arm][k] for n in range(1, 9)]
                for k in (*METRICS, "joint_tps")
            }
            for arm in ARMS
        }
        stats = {
            arm: {k: describe(values, samples) for k, values in fields.items()}
            for arm, fields in series.items()
        }
        paired = {}
        for contrast in CONTRASTS:
            base, candidate = contrast.split("-")
            paired[contrast] = {}
            for k in METRICS:
                result = comparison(series[base][k], series[candidate][k], BUDGET)
                result["paired_ns"] = describe(result["differences"], samples)
                paired[contrast][k] = result
        summary[visit] = {"arms": stats, "comparisons": paired}
    return summary


def validate_pair(folder, event, reference):
    """Both the live gate and offline replay read the original child output."""
    start, end = read(folder / "start.json"), read(folder / "end.json")
    require(
        start["event"] == event and start["switches"] == ARMS[event["arm"]],
        "Frozen trial and switches",
    )
    require(end["exit_code"] == 0, f"Paired adapter exited with {end['exit_code']}")
    reason = exclusion(start["host"], end["host"])
    require(reason is None, f"Host exclusion {reason}")
    raw = list(lines(folder / "stdout.jsonl"))
    require(tuple(r["visit"] for r in raw) == VISITS, "First and reset visits")
    rows = []
    for r in raw:
        visit = r["visit"]
        for k, expected in EXPECTED.items():
            require(
                r[k] == expected,
                f"{visit} effective {k} expected {expected}, observed {r[k]}",
            )
        check_ids(r["ids"], reference)
        check_route(event["arm"], r)
        if reference is None:
            reference = r["ids"]
        if visit == "first":
            require(r["setup_ns"] > 0 and r["reset_ns"] == 0, "One initial model setup")
        else:
            require(
                r["setup_ns"] is None and r["reset_ns"] > 0, "Resident reset charged"
            )
        first, second = r["first_token_ns"]
        require(
            r["reset_ns"] < first < second == r["first_ns"] < r["total_ns"]
            and r["last_token_ns"] == [r["total_ns"]] * 2
            and r["decode_ns"] == r["total_ns"] - second,
            "Ordered first outputs and joint decode boundaries",
        )
        for key in ("ready_metal_bytes", "metal_bytes"):
            require(r[key] == raw[0][key] > 0, "Stable resident " + key)
        row = {
            **event,
            "run_id": f"{start['id']}-{visit}",
            "first_lane_ns": first,
            "joint_tps": 2 * (OUTPUT - 1) * NS / r["decode_ns"],
        }
        for k in (
            "visit",
            "first_projection_cache",
            "five_bit_vocabulary",
            "setup_ns",
            "reset_ns",
            *METRICS,
            "ready_metal_bytes",
            "metal_bytes",
            "paired_steps",
            "cache_saves",
            "cache_restores",
            "filtered_passes",
        ):
            row[k] = r[k]
        for lane, ids in enumerate(r["ids"], 1):
            row[f"lane{lane}_tokens"] = len(ids)
            row[f"lane{lane}_eog"] = ids[-1] in EOG
            row[f"lane{lane}_sha256"] = checksum(ids)
        rows.append(row)
    return rows, reference


def source_digests():
    return {
        name: digest(Path(__file__).with_name(name))
        for name in ("paired.rs", "qualify_pairs.py", "inputs.py")
    }


def check_source_pins(manifest):
    require(manifest["candidate"] == CURRENT, "Candidate revision")
    require(
        manifest["sources"] == source_digests(), "Exact qualification source digests"
    )


def model_digest():
    return read(HOME / "results/omnicoder-mtp-identity.json")["files"][
        "omnicoder-9b-q8_0.gguf"
    ]["sha256"]


def check_inputs(root, pins):
    require(
        len(pins) == 2 and pins[0]["sha256"] != pins[1]["sha256"],
        "Two independent inputs",
    )
    for lane, pin in enumerate(pins, 1):
        path = root / "inputs" / f"code-10000-lane{lane}.txt"
        ids = list(map(int, path.read_text().split()))
        require(
            path.relative_to(root).as_posix() == pin["path"]
            and digest(path) == pin["sha256"]
            and checksum(ids) == pin["json_sha256"]
            and len(ids) == INPUT
            and min(ids) >= 0
            and max(ids) < 248320,
            f"Lane {lane} input identity",
        )


def freeze(root, model, binary, inputs):
    # Pin the complete files once and check their stat identities around each process.
    stamps = [identity({"path": str(f)}) for f in (model, binary)]
    require(
        model.is_symlink() and digest(model) == model_digest(),
        "Verified OmniCoder Q8_0 model link",
    )
    metadata = read(inputs.parent.parent / "inputs.json")
    require(metadata["source"] == REVISION, "Frozen input corpus revision")
    pins = []
    (root / "inputs").mkdir()
    for lane in (1, 2):
        name = f"code-10000-lane{lane}"
        source = inputs / (name + ".json")
        sha = digest(source)
        require(sha == metadata["cases"][name]["tokens"]["sha256"], "Pinned input JSON")
        path = root / "inputs" / (name + ".txt")
        path.write_text(" ".join(map(str, read(source))) + "\n")
        pins.append(
            {
                "path": str(path.relative_to(root)),
                "sha256": digest(path),
                "json_sha256": sha,
            }
        )
    check_inputs(root, pins)
    cpu = subprocess.check_output(
        ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
    ).strip()
    require(cpu == "Apple M5 Pro", "Apple M5 Pro measurement host")
    manifest = {
        "created_at": utc(),
        "cpu": cpu,
        "os": platform.platform(),
        "protocol": protocol(),
        "model_sha256": model_digest(),
        "binary_sha256": digest(binary),
        "inputs": pins,
        "command": [
            "BINARY",
            "MODEL",
            str(CAPACITY),
            *[pin["path"] for pin in pins],
            str(OUTPUT),
            "recommended",
        ],
        "candidate": CURRENT,
        "sources": source_digests(),
    }
    write(root / "manifest.json", manifest, "xb")
    sha = checksum(manifest)
    (root / "manifest.sha256").write_text(sha + "\n")
    print(utc(), "Frozen paired qualification", sha, flush=True)
    return stamps, manifest


def evidence(folder):
    return {f.name: digest(f) for f in folder.iterdir() if f.is_file()}


def attempt(root, manifest, event, files, stamps, base, reference):
    model, binary = files
    folder = root / "evidence" / f"{event['trial']:02d}"
    time.sleep(REST)
    start = {
        "id": str(uuid4()),
        "manifest": checksum(manifest),
        "at": utc(),
        "event": event,
        "switches": ARMS[event["arm"]],
        "host": snapshot(base),
    }
    write(folder / "start.json", start, "xb")
    print(utc(), event["trial"], event["phase"], event["arm"], flush=True)
    error = None
    code = None

    def pinned():
        require(
            [identity({"path": str(f)}) for f in files] == stamps,
            "Stable model and binary identities",
        )
        check_inputs(root, manifest["inputs"])

    try:
        try:
            pinned()
            require(
                start["host"]["pressure"] == "1"
                and "AC Power" in start["host"]["power"],
                "AC power and normal memory pressure",
            )
            command = [binary, model, *manifest["command"][2:]]
            with (
                (folder / "stdout.jsonl").open("xb") as out,
                (folder / "stderr.txt").open("xb") as err,
            ):
                code = subprocess.run(
                    command,
                    check=False,
                    cwd=root,
                    stdout=out,
                    stderr=err,
                    env=environment(event["arm"]),
                    timeout=TIMEOUT,
                ).returncode
        finally:
            write(
                folder / "end.json",
                {"at": utc(), "exit_code": code, "host": snapshot(base)},
                "xb",
            )
        pinned()
        return validate_pair(folder, event, reference)
    except BaseException as exc:
        error = repr(exc)
        raise
    finally:
        write(
            root / "processes.jsonl",
            {
                "trial": event["trial"],
                "id": start["id"],
                "error": error,
                "evidence": evidence(folder),
            },
            "ab",
        )


def table(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def verify(root):
    """Reconstruct every visit and statistic using the local text archive alone."""
    manifest = read(root / "manifest.json")
    sha = digest(root / "manifest.json")
    require(
        sha == (root / "manifest.sha256").read_text().strip()
        and manifest["protocol"] == protocol(),
        "Frozen qualification protocol",
    )
    require(
        manifest["model_sha256"] == model_digest()
        and manifest["cpu"] == "Apple M5 Pro",
        "Target identity",
    )
    check_source_pins(manifest)
    check_inputs(root, manifest["inputs"])
    records = list(lines(root / "processes.jsonl"))
    require(
        len(records) == len(schedule()) == len({r["id"] for r in records}),
        "Complete unique processes",
    )
    rows = []
    reference = None
    previous = None
    for event, record in zip(schedule(), records, strict=True):
        folder = root / "evidence" / f"{event['trial']:02d}"
        require(
            record["trial"] == event["trial"]
            and record["error"] is None
            and record["evidence"] == evidence(folder),
            "Complete process evidence",
        )
        start = read(folder / "start.json")
        require(
            start["id"] == record["id"] and start["manifest"] == sha, "Trial identity"
        )
        if previous is not None:
            require(
                start["host"]["monotonic_ns"] - previous >= REST * NS,
                "Predeclared rest period",
            )
        previous = read(folder / "end.json")["host"]["monotonic_ns"]
        pair, reference = validate_pair(folder, event, reference)
        rows.extend(pair)
    require(
        rows == list(lines(root / "visits.jsonl"))
        and table(rows) == (root / "visits.csv").read_text(),
        "Visit and CSV replay",
    )
    require(analyze(rows) == read(root / "summary.json"), "Paired analysis replay")
    print("Verified 44 processes, 88 visits and 8 matched rounds per visit", flush=True)


def run(root, model, binary, inputs):
    root.mkdir(parents=True)
    try:
        stamps, manifest = freeze(root, model, binary, inputs)
        rows = []
        reference = None
        base = clock(), time.time_ns()
        for event in manifest["protocol"]["schedule"]:
            pair, reference = attempt(
                root, manifest, event, (model, binary), stamps, base, reference
            )
            for row in pair:
                write(root / "visits.jsonl", row, "ab")
            rows.extend(pair)
            (root / "visits.csv").write_text(table(rows))
            if event["trial"] == 8:
                print(utc(), "A/A passed", calibration(rows), flush=True)
            print(utc(), event["trial"], "both visits verified", flush=True)
        write(root / "summary.json", analyze(rows), "xb")
        verify(root)
    except BaseException as exc:
        write(root / "failure.json", {"at": utc(), "error": repr(exc)}, "xb")
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    execute = commands.add_parser("run")
    for arg in ("work", "model", "binary", "inputs"):
        execute.add_argument(arg, type=Path)
    commands.add_parser("verify").add_argument("work", type=Path)
    args = cli.parse_args()
    root = args.work.absolute() / "qualification"
    if args.action == "run":
        run(root, args.model.absolute(), args.binary.absolute(), args.inputs.absolute())
    else:
        verify(root)
