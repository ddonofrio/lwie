"""Pin stock reference outputs once per distinct runnable lane before scoring."""

import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

from tools.runner import capture, clock, snapshot
from tools.validate import digest, lines, read, utc, write


def capabilities():
    text = subprocess.check_output(["vm_stat"], text=True)
    page = int(re.search(r"page size of (\d+)", text)[1])
    pages = {
        k: int(re.search(k + r":\s+(\d+)", text)[1])
        for k in ("Pages free", "Pages inactive", "Pages speculative")
    }
    available = page * sum(pages.values())
    needs = {
        str(c): 9527501120 + c * (131072 * 32768 + 52690944) + 2 * 1024**3
        for c in (1, 2, 4, 8)
    }
    return dict(
        pages=pages,
        page_size=page,
        available=available,
        required=needs,
        admitted=[int(k) for k, v in needs.items() if v <= min(available, 20426260000)],
    )


def wait_for_capacity(work, key):
    """Wait for released pages to return to the available set before launch."""
    deadline = clock() + 900_000_000_000
    while True:
        state = capabilities()
        write(work / "admission.jsonl", dict(at=utc(), key=key, **state), "ab")
        if 1 in state["admitted"]:
            return
        if clock() >= deadline:
            raise TimeoutError("Resident capacity still below the frozen minimum")
        time.sleep(5)


def instrumentation():
    t0 = clock()
    stamps = [clock() for _ in range(10000)]
    end = clock()
    from tools.runner import sample

    t = clock()
    for _ in range(1000):
        sample(os.getpid())
    return dict(
        clock_cost_ns=(end - t0) / 10000,
        resolution_ns=round(time.clock_getres(time.CLOCK_MONOTONIC) * 1e9),
        minimum_step_ns=min(b - a for a, b in zip(stamps, stamps[1:]) if b > a),
        rss_poll_ns=(clock() - t) / 1000,
        energy="Gross whole-system meter unavailable",
    )


CONFIG = dict(
    batch=2048,
    microbatch=512,
    threads=6,
    cache_precision="f16",
    prefill="uncached",
    lookup=False,
    speculation="off",
    prefix_reuse=False,
)
GEN = dict(
    profile="omnicoder-9b",
    sampler_order=["greedy"],
    parameters=dict(temperature=0.0),
    seed=0,
    stopping="eog-or-budget",
)
STOCK = dict(gpu_layers=999, flash_attention=True)
MODULE = dict(
    prefill="fp16",
    prefill_attention="auto",
    prefill_width=0,
    attention="chunked",
    attention_matrix="auto",
    chunked_reader="auto",
    kv_sharing="auto",
)


def run(work, diagnostics=False):
    folder = work / ("preflight-d" if diagnostics else "preflight")
    source = work / ("diagnostics.json" if diagnostics else "inputs.json")
    folder.mkdir(exist_ok=True)
    base = (clock(), time.time_ns())
    plan = folder / "plan.json"
    if not plan.exists():
        devices = capabilities()
        lengths = [
            100000,
            10000,
            20000,
            30000,
            40000,
            50000,
            60000,
            70000,
            80000,
            90000,
            110000,
        ]
        keys = [f"code-{n}-lane1" for n in lengths]
        if 2 in devices["admitted"]:
            keys += ["code-50000-lane2", "code-10000-lane2"]
        if diagnostics:
            keys = ["prose-10000-lane1", "conversation-10000-lane1"]
        write(
            plan,
            dict(
                created_at=utc(),
                hardware=devices,
                checks=instrumentation(),
                cases=keys,
                identities=(work / "pins").read_text().splitlines(),
                inputs=read(source)["cases"],
                configuration=CONFIG,
                generation=GEN,
                capacity=131072,
                outputs=1024,
                options=STOCK,
                rest=5,
                timeout=1400,
                objective="Check full output length, ID and byte repeatability before scored runs",
                rule="One unscored stock process per independent input, both visits. Stop on failure or short output. Start a child protocol for changed inputs.",
            ),
        )
    spec = read(plan)
    assert 1 in spec["hardware"]["admitted"]
    assert spec["identities"] == (work / "pins").read_text().splitlines()
    for name in spec["cases"]:
        target = work / "source" / "inputs" / (name + "-ref.json")
        if target.exists():
            first = next(
                x
                for x in lines(folder / "attempts.jsonl")
                if x["name"] == name and x["visit"] == "first"
            )
            assert first["reference_sha256"] == digest(target)
            continue
        d = folder / name
        d.mkdir()
        t = work / "source" / spec["inputs"][name]["tokens"]["path"]
        assert digest(t) == spec["inputs"][name]["tokens"]["sha256"]
        args = dict(
            model=str(work / "model.gguf"),
            input_files=[str(t)],
            libraries=[str(x) for x in sorted((work / "stock").glob("*.1.dylib"))],
            configuration=CONFIG,
            generation=GEN,
            options=STOCK,
            explicit=False,
            decoding="greedy",
            concurrency=1,
            context_capacity=131072,
            input_tokens=spec["inputs"][name]["input_ids"],
            output_tokens=1024,
            mtp=False,
            draft_depth=0,
            draft_model=None,
        )
        write(d / "job.json", args)
        time.sleep(spec["rest"])
        wait_for_capacity(work, name)
        start = dict(
            name=name,
            manifest_sha256=digest(plan),
            started_at=utc(),
            first=str(uuid.uuid4()),
            reset=str(uuid.uuid4()),
            host=snapshot(base),
            memory=capabilities(),
        )
        write(d / "start.json", start)
        print(name, start["started_at"], start["memory"]["available"], flush=True)
        status = "failed"
        issue = None
        raw = []
        try:
            assert (
                start["host"]["pressure"] == "1"
                and "AC Power" in start["host"]["power"]
            )
            assert 1 in start["memory"]["admitted"]
            code = capture([str(work / "stock" / "adapter")], d, spec["timeout"])
            assert code == 0, ("Stock exit", code)
            raw = list(lines(d / "stdout.jsonl"))
            assert len(raw) == 2
            for i, r in enumerate(raw):
                x = r["requests"][0]
                assert (
                    r["visit"] == ["first", "reset"][i]
                    and r["observed"]["configuration"] == CONFIG
                    and r["observed"]["options"] == STOCK
                )
                assert (
                    x["context_capacity"] == 131072
                    and x["actual_input"] == args["input_tokens"]
                )
                assert x["actual_output"] == 1024, ("Early stop", x["actual_output"])
                assert len(r["outputs"][0]["ids"]) == 1024
            assert raw[0]["outputs"] == raw[1]["outputs"], "Reference divergence"
            write(target, raw[0]["outputs"][0])
            status = "completed"
        except BaseException as e:
            issue = repr(e)
            raise
        finally:
            write(d / "after.json", snapshot(base))
            files = {p.name: digest(p) for p in d.iterdir()}
            for i, visit in enumerate(["first", "reset"]):
                write(
                    folder / "attempts.jsonl",
                    dict(
                        name=name,
                        visit=visit,
                        run_id=start[visit],
                        started_at=start["started_at"],
                        ended_at=utc(),
                        status=status,
                        error=issue,
                        manifest_sha256=start["manifest_sha256"],
                        evidence=files,
                        reference_sha256=digest(target) if target.exists() else None,
                    ),
                    "ab",
                )
            print(status, issue, utc(), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2:] == ["diagnostic"])
