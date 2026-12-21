"""Freeze the OmniCoder case definitions and execute the unscored adapter checks."""

import shutil
import sys
import time
from pathlib import Path

from preflight import CONFIG, GEN, MODULE, STOCK, wait_for_capacity
from tools.ledger import Ledger
from tools.matrix import standard
from tools.metrics import require
from tools.runner import clock, freeze, launch, pins
from tools.validate import HOME, digest, read, utc, validate, write

RUNNER = "a8eb13d0255e0100f3be0251149dcc1d5dc3f376"
CURRENT = "a8eb13d0255e0100f3be0251149dcc1d5dc3f376"
PREVIOUS = "b2ce914ba8efe926723bb76070576975bec55ff0"
STOCK_REV = "7b923e60af99239b876f33c192b736623ab573cf"
DATES = {
    CURRENT: "2026-12-21T06:13:45Z",
    PREVIOUS: "2026-12-20T23:20:07Z",
    STOCK_REV: "2026-12-16T10:23:06Z",
}
ID = "m5-omnicoder-v2"
DEFAULT = "code-100000-1024-x1"
SHORT = "code-10000-1024-x1"
REVIEW = "https://github.com/ddonofrio/lwie/issues/9"
ENERGY = "Whole-system gross power requires a synchronized calibrated meter. This device exposes component counters only."


def create(w, experiment, cases, parent, diagnostic):
    source = w / "source"
    dest = source / (experiment + ".json")
    if dest.exists():
        return freeze(dest, w / "experiments")
    frozen = {
        row.split()[1]: row.split()[0]
        for row in (w / "final-pins").read_text().splitlines()
    }

    def pin(name):
        return dict(path=str(w / name), sha256=frozen[name])

    def local(name):
        return dict(path=name, sha256=digest(source / name))

    meta = read(w / "inputs.json")
    if not diagnostic:
        extra = read(w / "diagnostics.json")
        require(extra["parent"] == digest(w / "inputs.json"), "Block D parent")
        meta["cases"].update(extra["cases"])
        cases = [
            dict(c, dataset_id=c["content_class"] + "-d1")
            if c["content_class"] != "code"
            else c
            for c in cases
        ]
    cap = read(w / "preflight/plan.json")["hardware"]

    def arm(k):
        stock = k.startswith("llama")
        mtp = k.endswith("-mtp")
        commit = STOCK_REV if stock else PREVIOUS if k == "lwie-previous" else CURRENT
        if stock:
            build = "draft"
            binary = pin("draft/adapter")
            libraries = [
                pin(x)
                for x in sorted(frozen)
                if x.startswith("draft/") and x.endswith(".dylib")
            ]
            flags = [
                "-O3",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "CMake Release",
                "GGML_METAL=ON",
                "GGML_NATIVE=ON",
                "GGML_BLAS=ON",
            ]
        else:
            build = "mtp/release" if mtp else commit + "/target/release"
            binary = pin(build + "/examples/benchmark")
            libraries = [pin(build + "/liblwie_module_qwen35.dylib")]
            flags = ["--release", "--locked"] + (
                ["--features", "lwie-module-qwen35/bench-mtp"] if mtp else []
            )
        reasons = {}
        for c in cases:
            if k not in c["arms"]:
                continue
            n = c["concurrency"]
            if n > 1 and not stock:
                reasons[c["case_id"]] = (
                    "The public embedded adapter serves one active sequence per resident instance."
                )
            elif n not in cap["admitted"]:
                reasons[c["case_id"]] = (
                    f"Capacity screen needs at least {cap['required'][str(n)]} B with reserve for {n} sequences. Available {cap['available']} B."
                )
        return dict(
            name="llama.cpp" if stock else "LWIE",
            color="#006a96" if stock else "#b74b09",
            adapter="llama" if stock else "lwie",
            version="v1.2.0" if stock else "0.0.1",
            commit=commit,
            revision_utc=DATES[commit],
            compiler="Apple clang 21.0.0 (clang-2100.4.1.1)"
            if stock
            else "rustc 1.100.1 (20ddd0171), LLVM 23.1.5",
            flags=flags,
            build_path=str(w / build),
            binary=binary,
            libraries=libraries,
            command=[binary["path"]],
            options=STOCK if stock else MODULE,
            mtp=mtp,
            draft_depth=4 if mtp else 0,
            draft_model=pin("draft/combined.gguf" if stock else "draft/head.gguf")
            if mtp
            else None,
            unsupported=reasons,
        )

    engines = {
        k: arm(k)
        for k in sorted({k for c in cases for k in c["arms"]} | {"llama", "lwie"})
    }
    for c in cases:
        for i in range(c["concurrency"]):
            key = f"{c['content_class']}-{c['input_tokens']}-lane{i + 1}"
            record = meta["cases"][key]
            ref = f"inputs/{key}-ref.json"
            if not (source / ref).exists() and all(
                c["case_id"] in engines[k]["unsupported"] for k in c["arms"]
            ):
                write(
                    source / ref,
                    dict(unavailable="Sequence capacity or adapter concurrency limit"),
                )
            c["lanes"].append(
                dict(
                    fixture_id=key,
                    source_sha256=record["source_sha256"],
                    tokens=record["tokens"],
                    reference=local(ref),
                )
            )
    shutil.copyfile(HOME / "schemas/figures-v1.json", source / "figures-v1.json")
    m = dict(
        schema_version=1,
        experiment_id=experiment,
        parent=parent,
        synthetic=False,
        created_at=utc(),
        hypothesis_id="OMNI-M5-02",
        objective="Verify dispatch and exact outputs on unscored inputs"
        if diagnostic
        else "Measure matched loaded requests for four target and draft paths",
        baseline="llama",
        candidate="lwie",
        scope="loaded",
        review_link=REVIEW,
        hardware=dict(
            manufacturer="Apple",
            device="Mac mini Mac17,16 · M5 Pro",
            cpu="Apple M5 Pro, 15 cores",
            gpu="Apple M5 Pro, 16 cores",
            memory_bytes=25769803776,
            limits=f"Metal reports 20426.26 MB. Admission budget {cap['available']} B.",
        ),
        environment=dict(
            os="macOS 27.2.1 (26B131)",
            driver="Apple Metal 4 (26B131)",
            runtime="aarch64 Darwin",
            power_policy="AC, caffeinate -i, system power defaults",
            tools=dict(
                clock="CLOCK_MONOTONIC, 1000 ns resolution",
                memory="proc_pidinfo at 50 ms target cadence",
                host="vm_stat, sysctl, pmset",
                runner=CURRENT if diagnostic else RUNNER,
                python=sys.version.split()[0],
            ),
        ),
        model=dict(
            name="OmniCoder-9B",
            architecture="qwen35",
            parameters=8953803264,
            quantization="Q8_0",
            tokenizer="GGUF qwen35 gpt2, 248320 tokens",
            chat_template="OmniCoder user plus assistant prefix. See inputs.json and diagnostics.json for the prefixes and token references.",
            gguf=pin("model.gguf"),
        ),
        engines=engines,
        configuration=CONFIG,
        generation=GEN,
        protocol=dict(
            aa_blocks=1,
            repetitions=8,
            warmups=1,
            order="mirrored-v1",
            visits=["first", "reset"],
            reset="Native state reset and full prompt replay in the same process",
            exclusion_rules=dict(
                power="AC change",
                thermal="OS thermal warning or throttle",
                pressure="Pressure state above normal",
                clock="Host monotonic clock discontinuity or drift change over 100 ms"
                if not diagnostic
                else "Host monotonic clock discontinuity",
            ),
            stopping_rule="Unscored default and explicit checks plus one unscored four-arm smoke round at 10K"
            if diagnostic
            else "Stop failed calibration. Preserve all eight paired rounds for admitted cases. Preserve incomplete visits.",
            noise_budget_ns=4_000_000_000,
            confidence="paired-bootstrap-95",
            bootstrap_samples=10000,
            bootstrap_seed=424242,
            timeout_s=1400,
            rest_s=5 if diagnostic else 30,
            launch_policy="One isolated process at a time, equal-length simultaneous lane launch",
            clock="CLOCK_MONOTONIC",
            energy=ENERGY,
            history_case=DEFAULT,
            default_check=DEFAULT if diagnostic else None,
            declared_differences=[
                "Stock controls batch, microbatch and six CPU threads. LWIE uses module-selected Metal dispatch and one host thread.",
                "Stock prompt ends at synchronized logits. LWIE prompt includes the fused greedy selection.",
                "Stock MTP reads the verified combined container. LWIE reads the verified standalone block. Both retain identical target tensors.",
                "Stock MTP feeds the prompt. LWIE selects automatic head context and 16384-row context vocabulary.",
                "Every enabled full step proposes four tokens. Lookup and additional speculative policies stay off.",
            ],
        ),
        validation=dict(
            checks=[
                "SHA-256",
                "greedy token ID equality",
                "byte equality",
                "fixed output count",
                "observed settings",
                "host monotonic event order",
                "MTP step reconciliation",
            ],
            tolerances="Exact IDs and decoded bytes",
            thresholds="Same direction across all pairs. Noise within 4 s and at most one fifth of the effect.",
            reference="Two matching stock greedy visits at the named capacity before measurement",
        ),
        cases=cases,
        figures=local("figures-v1.json"),
    )
    write(dest, m)
    return freeze(dest, w / "experiments")


def pilot(w):
    b = create(
        w,
        ID + "-pilot",
        [c for c in standard() if c["case_id"] in (DEFAULT, SHORT)],
        "m5-omnicoder-v1",
        True,
    )
    with Ledger(b) as log:
        log.recover()
        before = validate(b)
        require(
            all(x["status"] == "completed" for x in before),
            "Prior pilot error. Review the attempt.",
        )
        refs = pins(b)
        base = clock(), time.time_ns()
        for ev in b.events.values():
            if ev["phase"] != "default-check" and not (
                ev["phase"] == "warmup" and ev["case_id"] == SHORT
            ):
                continue
            if (ev["trial_id"], "first") in log.started:
                continue
            print(utc(), ev, flush=True)
            time.sleep(b.p["rest_s"])
            wait_for_capacity(w, ev["trial_id"])
            result = launch(b, log, ev, refs, base)
            print(
                utc(),
                [
                    (r["status"], r["error"], r["validation"]["first_mismatch"])
                    for r in result
                ],
                flush=True,
            )
            require(all(r["status"] == "completed" for r in result), "Pilot parity")
    rows = validate(b)
    require(len(rows) == 12, "Pilot count")
    write(
        w / "pilot-complete.json",
        dict(manifest=b.sha, run_ids=[r["run_id"] for r in rows], at=utc()),
    )


if __name__ == "__main__":
    pilot(Path(sys.argv[1]))
