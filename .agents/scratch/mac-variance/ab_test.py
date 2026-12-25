#!/usr/bin/env python3
"""A/B test: do the v0.0.1 binaries of 21 Dec and the ones rebuilt on 24 Dec read a prompt at the
same speed, and how much does the process that ran just before change it?

Needs the Mac alone (no Splash, no lwied, no other measurement). About 35 minutes. Standard library only.

  caffeinate -i python3 -B ab_test.py --out /private/tmp/lwie-mac-variance

Trial = one benchmark process at 10K input, 128 output tokens, two visits (first, reset).
Arms: old (built 21 Dec) and new (rebuilt 24 Dec), MTP off.
Conditions: cold (180 s idle before), hot5 (5 s after a GPU-heavy 1,024-token run), hot30 (30 s after one).
Order is mirrored (old new new old) inside each condition, two blocks.
"""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path

OLD = Path("/private/tmp/lwie-v2.3oFTsJzO/a8eb13d0255e0100f3be0251149dcc1d5dc3f376/target/release")
NEW = Path("/private/var/tmp/lwie.ho00N44R/past/plain")
WORK = Path("/private/var/tmp/lwie.ho00N44R")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sh(*c):
    try:
        return subprocess.check_output(c, timeout=10, stderr=subprocess.STDOUT, text=True).strip()
    except Exception as e:  # a missing sensor must not stop the test
        return f"unavailable: {e}"


def host():
    return dict(at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), load=os.getloadavg(),
                therm=sh("pmset", "-g", "therm"), vm=sh("vm_stat"), pressure=sh("sysctl", "-n", "kern.memorystatus_vm_pressure_level"))


def find_job():
    for p in sorted((WORK / "experiments").glob("*/evidence/*/job.json")):
        j = json.loads(p.read_text())
        if j["input_tokens"] == 10000 and not j["mtp"] and j["concurrency"] == 1 and "past/plain" in j["libraries"][0]:
            return j
    sys.exit("No 10K job of the rebuilt v0.0.1 found under " + str(WORK))


def run(arm, job, folder, tokens):
    folder.mkdir(parents=True)
    binary, lib = arm
    j = dict(job, libraries=[str(lib)], output_tokens=tokens)
    (folder / "job.json").write_text(json.dumps(j))
    before = host()
    env = {k: os.environ[k] for k in ("PATH", "TMPDIR", "HOME", "LANG") if k in os.environ}
    with open(folder / "job.json", "rb") as i, open(folder / "stdout.jsonl", "wb") as o, open(folder / "stderr.txt", "wb") as e:
        code = subprocess.call([str(binary)], stdin=i, stdout=o, stderr=e, env=env, start_new_session=True, timeout=600)
    rows = [json.loads(l) for l in (folder / "stdout.jsonl").read_text().splitlines() if l.strip()]
    out = []
    for r in rows:
        q = r["requests"][0]
        out.append(dict(visit=r["visit"], prefill_tps=q["actual_input"] / ((q["first_token_ns"] - q["arrival_ns"]) / 1e9),
                        gen_tps=(q["actual_output"] - 1) / ((q["last_token_ns"] - q["first_token_ns"]) / 1e9)))
    return dict(code=code, visits=out, before=before, after=host())


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--old", type=Path, default=OLD, help="folder with examples/benchmark and the dylib of 21 Dec")
    cli.add_argument("--blocks", type=int, default=2)
    a = cli.parse_args()
    a.out.mkdir(parents=True)
    arms = {"old": (a.old / "examples/benchmark", a.old / "liblwie_module_qwen35.dylib"),
            "new": (NEW / "benchmark", NEW / "liblwie_module_qwen35.dylib")}
    ident = {k: {p.name: dict(path=str(p), sha256=sha(p), bytes=p.stat().st_size) for p in v} for k, v in arms.items()}
    (a.out / "identity.json").write_text(json.dumps(ident, indent=1))
    print(json.dumps(ident, indent=1), flush=True)
    job = find_job()
    log = (a.out / "trials.jsonl").open("a")
    n = 0
    for block in range(a.blocks):
        for cond, idle, rest in (("cold", 180, 0), ("hot5", 0, 5), ("hot30", 0, 30)):
            order = ["old", "new", "new", "old"] if block % 2 == 0 else ["new", "old", "old", "new"]
            for name in order[:2] if a.blocks > 1 else order:  # two blocks give the mirrored four
                n += 1
                if idle:
                    time.sleep(idle)
                else:  # the heater is always the rebuilt binary, so both arms follow the same process
                    run(arms["new"], job, a.out / f"{n:02d}-heater", 1024)
                    time.sleep(rest)
                r = run(arms[name], job, a.out / f"{n:02d}-{cond}-{name}", 128)
                r.update(n=n, block=block, condition=cond, arm=name)
                log.write(json.dumps(r) + "\n"); log.flush()
                print(n, cond, name, [(v["visit"], round(v["prefill_tps"], 1), round(v["gen_tps"], 1)) for v in r["visits"]],
                      "load", round(r["before"]["load"][0], 2), flush=True)
    rows = [json.loads(l) for l in (a.out / "trials.jsonl").read_text().splitlines()]
    print("\nmean prefill tokens/s, first visit / reset visit")
    for cond in ("cold", "hot5", "hot30"):
        for name in ("old", "new"):
            x = [r for r in rows if r["condition"] == cond and r["arm"] == name]
            f = [v["prefill_tps"] for r in x for v in r["visits"] if v["visit"] == "first"]
            s = [v["prefill_tps"] for r in x for v in r["visits"] if v["visit"] != "first"]
            print(f"{cond:6} {name:4} n={len(x)} first {sum(f) / max(len(f), 1):8.1f}  reset {sum(s) / max(len(s), 1):8.1f}")


if __name__ == "__main__":
    main()
