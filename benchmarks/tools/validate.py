"""Offline verification. Check the original observations against the frozen protocol."""

import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from functools import cache
from pathlib import Path
from uuid import UUID

from jsonschema import Draft202012Validator, FormatChecker, validators

from tools.matrix import plan
from tools.metrics import integrate, mtp_totals, require, windows

HOME = Path(__file__).resolve().parents[1]
PHASES = ("full", "generation", "prefill")
MEMORY = (
    "resident_bytes",
    "peak_bytes",
    "generation_peak_bytes",
    "gpu_allocated_bytes",
)


def utc():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def encode(data):
    return (
        json.dumps(
            data,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
            ensure_ascii=False,
        )
        + "\n"
    ).encode()


def parse(raw):
    def pairs(fields):
        result = dict(fields)
        require(len(fields) == len(result), "Duplicate JSON key")
        return result

    obj = json.loads(raw, object_pairs_hook=pairs)
    encode(obj)  # require finite numeric observations, including exponents
    return obj


def read(path):
    return parse(path.read_bytes())


def write(path, data, mode="wb"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(mode) as f:
        f.write(encode(data))
        f.flush()
        os.fsync(f.fileno())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checksum(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


def inside(root, name):
    path = (root / name).resolve()
    require(
        path.is_relative_to(root.resolve()) and path.is_file(), f"Evidence file {name}"
    )
    return path


def checked(root, ref):
    p = inside(root, ref["path"])
    require(digest(p) == ref["sha256"], f"Evidence digest {p}")
    return read(p)


@cache
def validator(name):
    schema = read(HOME / "schemas" / f"{name}-v1.json")
    Draft202012Validator.check_schema(schema)
    checker = Draft202012Validator.TYPE_CHECKER.redefine(
        "integer", lambda checker, value: type(value) is int
    )
    return validators.extend(Draft202012Validator, type_checker=checker)(
        schema, format_checker=FormatChecker()
    )


def check(name, data):
    for key in ("created_at", "started_at", "ended_at", "revision_utc"):
        if key in data:
            require(
                isinstance(data[key], str)
                and "T" in data[key]
                and datetime.fromisoformat(data[key]).tzinfo == timezone.utc,
                "UTC date-time",
            )
    if name == "experiment":
        for arm in data.get("engines", {}).values():
            require(
                datetime.fromisoformat(arm["revision_utc"]).tzinfo == timezone.utc,
                "Revision timestamp",
            )
    err = next(validator(name).iter_errors(data), None)
    if err:
        raise ValueError(f"{name} {err.json_path}: {err.message[:240]}")


def lines(path):
    if path.exists():
        with path.open("rb") as fh:
            for line in fh:
                require(line.endswith(b"\n"), "Incomplete ledger line")
                yield parse(line)


def tokens(ids):
    return isinstance(ids, list) and all(type(x) is int and x >= 0 for x in ids)


def mismatch(index, expected, actual, unit):
    for i in range(max(len(actual), len(expected))):
        if expected[i : i + 1] != actual[i : i + 1]:
            return dict(
                lane=index,
                index=i,
                unit=unit,
                expected=list(expected[max(0, i - 4) : i + 5]),
                actual=list(actual[max(0, i - 4) : i + 5]),
            )


def verify_energy(row, obs):
    bounds = windows(row)
    for k, item in row["energy"].items():
        if item is None:
            continue
        interval = [item["start_ns"], item["end_ns"]]
        require(bounds[k] == interval, "Energy phase")
        trace = obs["traces"][item["trace"]]
        if item["method"] == "integrated":
            amount = integrate(trace, *interval)
        else:
            require([t for t, v in trace] == interval, "Counter endpoints")
            amount = trace[-1][1] - trace[0][1]
        duration = interval[1] - interval[0]
        require(
            duration > 0
            and abs(item["average_power_mw"] * duration - amount * 1_000_000)
            <= 500_000,
            "Average power and energy",
        )
        require(item["peak_power_mw"] >= item["average_power_mw"], "Peak power")
        if item["basis"] == "net":
            amount -= round(
                item["idle_power_mw"] * (interval[1] - interval[0]) / 1_000_000
            )
        require(amount == item["energy_uj"], "Energy reconciliation")
    samples = obs["rss"]
    if samples:
        require(
            all(a[0] < b[0] for a, b in zip(samples, samples[1:]))
            and all(type(v) is int and v >= 0 for t, v in samples),
            "RSS samples",
        )
    perf = bounds["generation"]
    peak = max(
        (v for t, v in samples if perf and perf[0] <= t <= perf[1]), default=None
    )
    require(row["memory"]["generation_peak_bytes"] == peak, "Generation RSS samples")
    if peak:
        require(row["memory"]["peak_bytes"] >= peak, "Process RSS peak")


def ref_id(row):
    return row["trial_id"], row["visit"]


def start_keys():
    return ("run_id", "started_at", "trial_id", "visit", "manifest_sha256")


class Bundle:
    def __init__(self, root):
        self.root = root
        self.sha = digest(root / "experiment.json")
        require(
            (root / "manifest.sha256").read_text().strip() == self.sha,
            "Manifest digest",
        )
        m = self.m = read(root / "experiment.json")
        check("experiment", m)
        require(m["experiment_id"] != m["parent"], "Distinct parent ID")
        self.figures = checked(root, m["figures"])
        require(
            self.figures == read(HOME / "schemas/figures-v1.json"), "Figure definitions"
        )
        self.p = p = m["protocol"]
        self.cases = {c["case_id"]: c for c in m["cases"]}
        require(len(self.cases) == len(m["cases"]), "Duplicate case")
        require(
            {m["baseline"], m["candidate"]} <= m["engines"].keys()
            and m["baseline"] != m["candidate"],
            "Control and candidate",
        )
        self.refs = {}
        for k, e in m["engines"].items():
            require(e["mtp"] == (e["draft_depth"] > 0), "MTP depth")
            require(e["unsupported"].keys() <= self.cases.keys(), "Capability cases")
            require(e["command"][0] == e["binary"]["path"], "Command and binary")
        if p["default_check"]:
            case = self.cases[p["default_check"]]
            require(
                m["candidate"] in case["arms"]
                and case["case_id"] not in m["engines"][m["candidate"]]["unsupported"],
                "Default qualification case",
            )
        for key, c in self.cases.items():
            require(
                len(c["lanes"])
                == c["concurrency"]
                == len({l["tokens"]["sha256"] for l in c["lanes"]}),
                "Independent lanes",
            )
            depths = set()
            for a in c["arms"]:
                e = m["engines"][a]
                if key not in e["unsupported"]:
                    require(
                        c["input_tokens"] + c["output_tokens"] <= c["context_capacity"],
                        "Insufficient context requires a capability reason",
                    )
                    if e["mtp"]:
                        depths.add(e["draft_depth"])
            require(len(depths) <= 1, "Matched MTP depths")
            for i, lane in enumerate(c["lanes"]):
                ids = checked(root, lane["tokens"])
                require(tokens(ids) and len(ids) == c["input_tokens"], "Frozen prompt")
                ref = checked(root, lane["reference"])
                if all(
                    key in m["engines"][a]["unsupported"] for a in c["arms"]
                ) and set(ref) == {"unavailable"}:
                    require(
                        isinstance(ref["unavailable"], str) and ref["unavailable"],
                        "Reference availability reason",
                    )
                    continue
                require(
                    tokens(ref["ids"]) and len(ref["ids"]) == c["output_tokens"],
                    "Reference length",
                )
                bytes.fromhex(ref["bytes_hex"])
                self.refs[key, i] = ref
        self.events = {e["trial_id"]: e for e in plan(m)}

    def directory(self, s):
        require(str(UUID(s["run_id"])) == s["run_id"], "Canonical run UUID")
        return self.root / "evidence" / s["run_id"]

    def base(self, s):
        require(
            s["manifest_sha256"] == self.sha and s["visit"] in self.p["visits"],
            "Start marker",
        )
        ev = self.events[s["trial_id"]]
        m = self.m
        c = self.cases[ev["case_id"]]
        e = m["engines"][ev["engine"]]
        return dict(
            ev,
            **{k: s[k] for k in start_keys() if k != "trial_id"},
            schema_version=1,
            experiment_id=m["experiment_id"],
            scope=m["scope"],
            batch_id="batch-" + s["run_id"],
            requested_concurrency=c["concurrency"],
            launch_policy=self.p["launch_policy"],
            clock_id=self.p["clock"],
            content_class=c["content_class"],
            fixture_ids=[l["fixture_id"] for l in c["lanes"]],
            workload_id=c["workload_id"],
            comparison_group=c["comparison_group"],
            revision=e["commit"],
            revision_utc=e["revision_utc"],
            build_sha256=e["binary"]["sha256"],
            workload={
                k: c[k]
                for k in (
                    "input_tokens",
                    "output_tokens",
                    "context_capacity",
                    "decoding",
                )
            },
            mtp_requested=e["mtp"],
            draft_depth=e["draft_depth"],
            draft_model=e["draft_model"],
            excluded=False,
            exclusion_reason=None,
        )

    def record(self, s, obs=None, status="completed", error=None):
        row = self.base(s)
        c = self.cases[row["case_id"]]
        e = self.m["engines"][row["engine"]]
        reason = e["unsupported"].get(c["case_id"])
        require(
            (status == "unsupported" and error == reason)
            if reason
            else status != "unsupported",
            "Predeclared capability",
        )
        check_result = dict(
            output_tokens_match=None,
            output_bytes_match=None,
            first_mismatch=None,
            sampler_match=None,
        )
        if obs is None:
            require(
                error and status in ("unsupported", "interrupted", "failed", "timeout"),
                "Terminal error",
            )
            row.update(
                batch_start_ns=None,
                batch_end_ns=None,
                requests=[],
                actual_concurrency=0,
                request_ids=[],
                clock_origin="Unavailable",
                load_ns=None,
                reset_ns=None,
                mtp_enabled=None,
                memory=dict(
                    dict.fromkeys(MEMORY), scope="process", method="Unavailable"
                ),
                energy=dict.fromkeys(PHASES),
                observed={},
                missing_reasons={
                    key: error
                    for key in [
                        "batch_start_ns",
                        "batch_end_ns",
                        "load_ns",
                        "reset_ns",
                        "mtp_enabled",
                        "validation",
                        "memory",
                        "energy",
                    ]
                },
            )
        else:
            require(reason is None, "Unsupported launch")
            for key in (
                "batch_start_ns",
                "batch_end_ns",
                "requests",
                "clock_origin",
                "load_ns",
                "reset_ns",
                "mtp_enabled",
                "memory",
                "energy",
                "observed",
                "missing_reasons",
            ):
                row[key] = obs[key]
            requests = obs["requests"]
            row.update(
                request_ids=[x["request_id"] for x in requests],
                actual_concurrency=len(requests),
            )
            require(
                0 < len(requests) == len(obs["outputs"]) <= c["concurrency"],
                "Observed lanes",
            )
            missing = row["missing_reasons"]
            for prefix, values in (
                ("", {k: row[k] for k in ("load_ns", "reset_ns")}),
                ("memory.", row["memory"]),
                ("energy.", row["energy"]),
            ):
                for key, value in values.items():
                    if value is None:
                        require(
                            prefix + key in missing,
                            "Missing reason for " + prefix + key,
                        )
            settings = row["observed"]
            require(
                settings["configuration"] == self.m["configuration"]
                and settings["options"] == e["options"],
                "Effective dispatch",
            )
            require(
                settings["decoding"] == c["decoding"]
                and settings["generation"] == self.m["generation"],
                "Effective sampler",
            )
            require(
                settings["draft_model"] == e["draft_model"]
                and settings["draft_depth"] == e["draft_depth"]
                and row["mtp_enabled"] == e["mtp"],
                "MTP fallback",
            )
            require(settings["clock"] == self.p["clock"], "Clock source")
            if e["adapter"] == "lwie":
                dispatch = settings["dispatch"]
                require(
                    settings["settings"]["context"] == c["context_capacity"]
                    and settings["settings"]["max_tokens"] == c["output_tokens"],
                    "SDK capacity and budget",
                )
                for name in (
                    "cache_precision",
                    "prefix_reuse",
                    "lookup",
                    "speculation",
                ):
                    require(
                        dispatch[name] == self.m["configuration"][name],
                        "SDK dispatch " + name,
                    )
                require(dispatch["prefill"] == e["options"]["prefill"], "SDK prefill")
            if e["adapter"] == "llama":
                require(
                    settings["dispatch"]["threads_batch"]
                    == self.m["configuration"]["threads"]
                    and settings["dispatch"]["sequences"] == c["concurrency"],
                    "Stock batch dispatch",
                )
            require(
                settings["selection"]
                == (
                    "explicit"
                    if row["phase"] == "default-check" and row["order"] == 2
                    else "automatic"
                ),
                "Engine selection",
            )
            if row["visit"] == "reset":
                require(row["reset_ns"] is not None, "Charge reset")
            same_ids = same_bytes = True
            first = None
            complete = len(requests) == c["concurrency"]
            for i, (r, o) in enumerate(zip(requests, obs["outputs"])):
                require(
                    r["context_capacity"] == c["context_capacity"]
                    and r["actual_input"] == c["input_tokens"]
                    and r["cache_hits"] == 0,
                    "Workload identity",
                )
                require(
                    settings["input_sha256"][i] == c["lanes"][i]["tokens"]["sha256"],
                    "Input ID hash",
                )
                if r["prefill_start_ns"] is None:
                    require("prefill" in missing, "Pure prefill reason")
                require(
                    tokens(o["ids"]) and len(o["ids"]) == r["actual_output"],
                    "Output count",
                )
                complete &= len(o["ids"]) == c["output_tokens"]
                target = self.refs[c["case_id"], i]
                matches = mismatch(i, target["ids"], o["ids"], "token")
                byte_diff = mismatch(
                    i,
                    bytes.fromhex(target["bytes_hex"]),
                    bytes.fromhex(o["bytes_hex"]),
                    "byte",
                )
                same_ids &= matches is None
                same_bytes &= byte_diff is None
                first = first or matches or byte_diff
                steps = r["mtp"]["steps"]
                require(bool(steps) == e["mtp"], "Silent MTP fallback")
                if steps:
                    counts = mtp_totals(steps, e["draft_depth"], c["output_tokens"] - 1)
                    require(
                        sum(
                            counts[k]
                            for k in (
                                "draft_tokens_accepted",
                                "fallback_tokens",
                                "bonus_tokens",
                            )
                        )
                        <= r["actual_output"],
                        "Draft outputs",
                    )
                else:
                    counts = mtp_totals([], 0)
                for k, v in counts.items():
                    if k not in ("accepted_per_verification", "acceptance_fraction"):
                        require(r["mtp"][k] == v, "MTP counters")
            check_result = dict(
                output_tokens_match=same_ids,
                output_bytes_match=same_bytes,
                first_mismatch=first,
                sampler_match=True,
            )
            if not complete:
                status, error = "partial", "Incomplete batch or output budget"
            elif first:
                status, error = "mismatch", "Output differs from pinned replay"
            verify_energy(row, obs)
        row.update(status=status, error=error, validation=check_result)
        return row


def validate(b):
    seen = set()
    ids = {}
    for row in lines(b.root / "runs.jsonl"):
        check("run", row)
        d = b.directory(row)
        key = ref_id(row)
        require(key not in seen and row["run_id"] not in ids, "Duplicate terminal")
        seen.add(key)
        ids[row["run_id"]] = row
        for path, sha in row["evidence"].items():
            require(digest(inside(d, path)) == sha, "Evidence digest " + path)
        require(
            {"start.json", "host.json"} <= row["evidence"].keys(),
            "Start and host evidence",
        )
        require(
            {"thermal", "pressure", "power", "drift"} <= read(d / "host.json").keys(),
            "Host diagnostics",
        )
        start = read(d / "start.json")
        require(
            set(start) == set(start_keys()) and start["run_id"] == row["run_id"],
            "Start identity",
        )
        if row["status"] in ("completed", "partial", "mismatch"):
            require("observation.json" in row["evidence"], "Observation link")
            rebuilt = b.record(start, read(d / "observation.json"))
        else:
            rebuilt = b.record(start, status=row["status"], error=row["error"])
        require(
            datetime.fromisoformat(row["ended_at"])
            >= datetime.fromisoformat(start["started_at"]),
            "UTC order",
        )
        require(
            dict(rebuilt, ended_at=row["ended_at"], evidence=row["evidence"]) == row,
            "Observation disagrees with ledger",
        )
    markers = {f.parent.name for f in (b.root / "evidence").glob("*/start.json")}
    require(markers == ids.keys(), "Unfinished markers. Run recover.")
    trials = {r["trial_id"]: r for r in ids.values() if r["visit"] == "first"}
    if not b.m["synthetic"]:
        for r in ids.values():
            if r["status"] not in ("completed", "partial", "mismatch"):
                continue
            first = trials[r["trial_id"]]
            source = b.directory(first)
            require(
                {"pins.json", "job.json", "stdout.jsonl", "rss.json"}
                <= first["evidence"].keys(),
                "Missing process evidence",
            )
            pinned = read(source / "pins.json")
            e = b.m["engines"][r["engine"]]
            require(
                pinned["command"] == e["command"]
                and all(
                    item in pinned["verified"]
                    for item in [b.m["model"]["gguf"], e["binary"], *e["libraries"]]
                ),
                "Process identities",
            )
            raw = parse(
                (source / "stdout.jsonl")
                .read_bytes()
                .splitlines()[int(r["visit"] == "reset")]
            )
            require(
                raw["visit"] == r["visit"]
                and raw["outputs"]
                == read(b.directory(r) / "observation.json")["outputs"],
                "Raw adapter outputs",
            )
    visits = Counter(k[0] for k in seen)
    require(all(v == 2 for v in visits.values()), "Incomplete visit pair")
    head = None
    for decision in lines(b.root / "decisions.jsonl"):
        require(
            decision["previous"] == head
            and decision["reason"]
            and decision["manifest_sha256"] == b.sha,
            "Decision chain",
        )
        r = ids[decision["run_id"]]
        rule = decision["rule"]
        require(rule is None or rule in b.p["exclusion_rules"], "Predeclared rule")
        r.update(excluded=rule is not None, exclusion_reason=rule)
        head = checksum(decision)
    return list(ids.values())
