"""Fully synthetic observations for exercising the offline protocol."""

import shutil
import uuid
from itertools import count

from tools.artifacts import checksum, digest, write
from tools.ledger import Ledger
from tools.matrix import standard
from tools.metrics import mtp_totals
from tools.validate import HOME, Bundle

FIXED = "2026-01-03T00:00:00Z"


def prepare(root, small=False):
    root.mkdir(exist_ok=True, parents=True)

    def asset(name, data):
        write(root / name, data)
        return dict(path=name, sha256=digest(root / name))

    def fake(name):
        return dict(path=name, sha256=checksum(name))

    def engine(name, i, mtp=False):
        binary = fake(f"sample/{i}")
        return dict(
            name=name,
            color="#006a96" if name == "llama.cpp" else "#b74b09",
            adapter="synthetic",
            version="fixture",
            commit=str(i) * 40,
            revision_utc=f"2026-01-0{i}T00:00:00Z",
            compiler="fixture",
            flags=[],
            build_path=f"fixture/{i}",
            binary=binary,
            libraries=[],
            command=[binary["path"]],
            options=dict(dispatch="fixture"),
            mtp=mtp,
            draft_depth=4 if mtp else 0,
            draft_model=fake("mock-draft") if mtp else None,
            unsupported={},
        )

    engines = {
        "llama": engine("llama.cpp", 1),
        "lwie": engine("LWIE", 3),
        "llama-mtp": engine("llama.cpp", 1, True),
        "lwie-mtp": engine("LWIE", 3, True),
        "lwie-previous": engine("LWIE", 2),
    }
    cases = [
        c
        for c in standard()
        if c["input_tokens"] in [10000, 50000, 100000] and c["concurrency"] <= 2
    ]
    if small:
        cases = cases[:1]
        cases[0].update(arms=["llama", "lwie"], input_tokens=8, output_tokens=5)
    else:
        engines["llama-mtp"]["unsupported"][cases[3]["case_id"]] = (
            "Synthetic capacity limit"
        )
    for c in cases:
        for i in range(c["concurrency"]):
            key = c["case_id"] + "-" + str(i)
            lane = dict(
                fixture_id=key,
                source_sha256=checksum(key),
                tokens=asset(f"inputs/{key}.json", [8 + i] * c["input_tokens"]),
                reference=asset(
                    f"inputs/{key}-ref.json",
                    dict(
                        ids=[7] * c["output_tokens"],
                        bytes_hex="61" * c["output_tokens"],
                    ),
                ),
            )
            c["lanes"].append(lane)
    shutil.copyfile(HOME / "schemas/figures-v1.json", root / "figures-v1.json")
    m = dict(
        schema_version=1,
        experiment_id="offline-v1",
        created_at=FIXED,
        parent=None,
        synthetic=True,
        hypothesis_id="fixture",
        objective="Verify offline analysis",
        baseline="llama",
        candidate="lwie",
        scope="loaded",
        review_link="fixture",
        hardware=dict(
            manufacturer="Synthetic",
            device="Mock device",
            cpu="fixture",
            gpu="fixture",
            memory_bytes=2**34,
            limits="fixture",
        ),
        environment=dict(
            os="fixture",
            driver="fixture",
            runtime="fixture",
            power_policy="fixture",
            tools=dict(clock="synthetic"),
        ),
        model=dict(
            name="Synthetic fixture",
            architecture="fixture",
            parameters=1,
            quantization="Q8",
            tokenizer="fixture",
            chat_template="fixture",
            gguf=fake("synthetic.gguf"),
        ),
        engines=engines,
        configuration=dict(
            batch=2048,
            microbatch=512,
            threads=1,
            cache_precision="f16",
            prefill="uncached",
            lookup=False,
            speculation="off",
            prefix_reuse=False,
        ),
        generation=dict(
            profile="fixture",
            sampler_order=["greedy"],
            parameters=dict(temperature=0),
            seed=42,
            stopping="budget",
        ),
        protocol=dict(
            aa_blocks=1,
            repetitions=2,
            warmups=1,
            order="mirrored-v1",
            visits=["first", "reset"],
            reset="native",
            exclusion_rules=dict(drift="Thermal drift"),
            stopping_rule="Fixed rounds",
            noise_budget_ns=500000,
            confidence="paired-bootstrap-95",
            bootstrap_samples=250,
            bootstrap_seed=42,
            timeout_s=2,
            rest_s=0,
            launch_policy="simultaneous",
            clock="synthetic",
            energy="synthetic",
            history_case=cases[-1 if small else 2]["case_id"],
            default_check=cases[0]["case_id"],
            declared_differences=["Synthetic engine speed"],
        ),
        validation=dict(
            checks=["ids", "bytes"],
            tolerances="exact",
            thresholds="exact",
            reference="synthetic",
        ),
        cases=cases,
        figures=dict(path="figures-v1.json", sha256=digest(root / "figures-v1.json")),
    )
    write(root / "experiment.json", m)
    (root / "manifest.sha256").write_text(digest(root / "experiment.json") + "\n")


def observe(b, s):
    row = b.base(s)
    c = b.cases[row["case_id"]]
    e = b.m["engines"][row["engine"]]
    factor = {
        "llama": 1000,
        "lwie": 800,
        "lwie-previous": 900,
        "llama-mtp": 700,
        "lwie-mtp": 600,
    }[row["engine"]]
    reset = 1000000 if s["visit"] == "reset" else 0
    pre = reset + c["input_tokens"] * factor
    first = pre + 1000
    n = c["output_tokens"]
    times = [first + j * factor * 1000 for j in range(n)]
    end = times[-1] + 1000 + row["iteration"] * 100
    requests = []
    outputs = []
    for i, lane in enumerate(c["lanes"]):
        steps = []
        if e["mtp"]:
            accepted = {"code": 3, "prose": 2, "conversation": 1}[c["content_class"]]
            remain = n - 1
            while remain:
                ok = remain - 1 if remain <= 4 else accepted
                depth = min(remain, 4)
                steps.append(
                    dict(
                        depth=depth,
                        proposed=depth,
                        accepted=ok,
                        rejected=depth - ok,
                        bonus=0,
                        fallback=1,
                        draft_ns=1,
                        verify_ns=2,
                    )
                )
                remain -= ok + 1
        counts = mtp_totals(steps, e["draft_depth"])
        counts.pop("accepted_per_verification")
        counts.pop("acceptance_fraction")
        requests.append(
            dict(
                request_id=f"r{i}",
                clock_id="synthetic",
                arrival_ns=0,
                prefill_start_ns=reset,
                prefill_end_ns=pre,
                first_token_ns=first,
                last_token_ns=times[-1],
                delivery_end_ns=end,
                actual_input=c["input_tokens"],
                actual_output=n,
                context_capacity=c["context_capacity"],
                occupied_at_first=c["input_tokens"],
                cache_hits=0,
                token_times_ns=times,
                mtp=dict(steps=steps, **counts),
            )
        )
        outputs.append(dict(ids=[7] * n, bytes_hex="61" * n))

    def energy(a, z):
        return dict(
            start_ns=a,
            end_ns=z,
            energy_uj=round((z - a) / 100),
            average_power_mw=10000,
            peak_power_mw=10000,
            idle_power_mw=1000,
            measurement_scope="system",
            measurement_source="synthetic",
            sampling_interval_ns=1000000,
            basis="gross",
            method="integrated",
            idle_procedure="fixture",
            trace="watts",
            uncertainty="fixture",
        )

    settings = dict(
        configuration=b.m["configuration"].copy(),
        options=e["options"],
        generation=b.m["generation"].copy(),
        decoding=c["decoding"],
        draft_model=e["draft_model"],
        draft_depth=e["draft_depth"],
        clock="synthetic",
        input_sha256=[l["tokens"]["sha256"] for l in c["lanes"]],
        selection="explicit"
        if row["phase"] == "default-check" and row["order"] == 2
        else "automatic",
    )
    return dict(
        batch_start_ns=0,
        batch_end_ns=end,
        requests=requests,
        outputs=outputs,
        clock_origin="fixture",
        load_ns=1000000 if not reset else None,
        reset_ns=reset,
        mtp_enabled=e["mtp"],
        memory=dict(
            resident_bytes=2**30,
            peak_bytes=3 * 2**30,
            generation_peak_bytes=2**31,
            gpu_allocated_bytes=1,
            method="synthetic",
            scope="process",
        ),
        rss=[[0, 3 * 2**30], [first, 2**31]],
        energy=dict(
            full=energy(0, end),
            prefill=energy(reset, pre),
            generation=energy(first, times[-1]),
        ),
        traces=dict(watts=[[0, 10000], [end, 10000]]),
        observed=settings,
        missing_reasons={"load_ns": "Resident"} if reset else {},
    )


def generate(root):
    prepare(root)
    b = Bundle(root)
    serial = count(1)
    with Ledger(b, lambda: FIXED, lambda: uuid.UUID(int=next(serial))) as log:
        for ev in b.events.values():
            for s in log.begin(ev):
                reason = b.m["engines"][ev["engine"]]["unsupported"].get(ev["case_id"])
                if reason:
                    log.finish(s, status="unsupported", error=reason)
                else:
                    log.finish(s, observe(b, s))
    (root / ".lock").unlink()
