"""Exercise the whole offline path on altered observations of the first study, marked synthetic."""

import json
import sys
import tarfile
from pathlib import Path
from uuid import UUID, uuid5

from study import BASE, CANDIDATE, ID, ROUNDS, SERVED, STUDIES, VISITS, Study, manifest, round_events
from release import restore_records
from run import inputs, shape_of
from tools.ledger import Ledger
from tools.metrics import require
from tools.validate import HOME, checksum, digest, lines, read, validate, write

SOURCES = {"individual": ("data", "m5-omnicoder-v2"), "pair": ("parallel-data", "m5-omnicoder-v2-parallel-51200"),
           "scale": ("parallel-data", "m5-omnicoder-v2-scaling-12288")}
BROKEN, SLOW = "code-20000-1024-x1", "first: the GPU ran under its limit"
FASTER = 0.8


def observations(work):
    """One published observation per case, arm and visit."""
    chosen = {}
    for study, (package, name) in SOURCES.items():
        for experiment in (name, name + "-short") if study == "individual" else (name,):
            ledger = work / f"{experiment}.jsonl"
            restore_records(BASE / package / "evidence" / experiment / "runs.jsonl.gz", ledger)
            for row in lines(ledger):
                if row["phase"] == "measure" and row["status"] in ("completed", "mismatch"):
                    chosen.setdefault((study, row["case_id"], row["engine"], row["visit"]),
                                      f"experiments/{experiment}/evidence/{row['run_id']}/observation.json")
    wanted = {name: key for key, name in chosen.items()}
    found = {}
    for package in ("data", "parallel-data"):
        for volume in sorted((BASE / package / "evidence").glob("traces-*.tar.xz")):
            with tarfile.open(volume, "r:xz") as archive:
                for info in archive:
                    if info.name in wanted:
                        found[wanted[info.name]] = archive.extractfile(info).read()
    require(found.keys() == chosen.keys(), "Published observations")
    return found


def scaled(obs, factor):
    start = obs["batch_start_ns"]

    def walk(x, key=""):
        if isinstance(x, dict):
            return {k: walk(v, k) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v, key) for v in x]
        if key in ("reset_ns", "draft_ns", "verify_ns", "draft_time_ns", "verification_time_ns"):
            return int(x * factor)
        if type(x) is int and (key.endswith("_ns") or key == "rss") and x >= start:
            return start + int((x - start) * factor)
        return x

    out = walk(obs)
    for request in out["requests"]:
        steps = request["mtp"]["steps"]
        request["mtp"].update(draft_time_ns=sum(s["draft_ns"] for s in steps),
                              verification_time_ns=sum(s["verify_ns"] for s in steps))
    return out


def build(work):
    lanes = inputs(work)
    raw = observations(work)
    out = {}
    for study, name in STUDIES.items():
        package, source = SOURCES["individual" if study == "served" else study]
        base = read(BASE / package / "evidence" / source / "experiment.json")
        builds = {arm: dict(base["engines"][old], commit="0" * 40, version="0.0.0-rehearsal",
                            revision_utc="2026-12-22T00:00:00Z")
                  for arm, old in ((CANDIDATE, "lwie"), (CANDIDATE + "-mtp", "lwie-mtp"), (SERVED, "lwie"))}
        chosen = {k: v for k, v in lanes.items() if k[0] == study}
        m = manifest(study, base, builds, chosen, "2026-12-22T00:00:00Z")
        m["synthetic"] = True
        root = work / "experiments" / name
        for lane in {l["fixture_id"]: l for l in chosen.values()}.values():
            for ref in (lane["tokens"], lane["reference"]):
                (root / ref["path"]).parent.mkdir(parents=True, exist_ok=True)
                (root / ref["path"]).write_bytes((work / "source" / study / ref["path"]).read_bytes())
        (root / "figures-v1.json").write_bytes((HOME / "schemas/figures-v1.json").read_bytes())
        write(root / "experiment.json", m)
        (root / "manifest.sha256").write_text(digest(root / "experiment.json") + "\n")
        out[study] = b = Study(root)
        slow = set()
        count = iter(range(10**6))
        space = UUID(checksum(name)[:32])
        stamp = "2026-12-22T00:00:00Z"
        with Ledger(b, clock=lambda: stamp, identity=lambda: uuid5(space, str(next(count)))) as ledger:
            # The second round of one case breaks the measuring rule, so it runs again in its own order.
            for iteration, only in ((1, None), (2, None), (4, [("individual", BROKEN)])):
                for owner, ev in round_events(iteration, only):
                    if owner != study:
                        continue
                    arm = ev["engine"]
                    old = "lwie" if arm == SERVED else arm
                    factor = (FASTER if arm.startswith(CANDIDATE) else 1) * (1 + 0.004 * ((iteration - 1) % ROUNDS))
                    for start in ledger.begin(ev):
                        obs = scaled(json.loads(raw["individual" if study == "served" else study,
                                                    ev["case_id"], old, start["visit"]]), factor)
                        if study == "served":
                            obs["observed"]["configuration"] = m["configuration"]
                            obs["observed"]["dispatch"].update(lookup=True, speculation="adaptive")
                        ledger.finish(start, obs)
                        if (iteration, ev["case_id"], arm) == (2, BROKEN, CANDIDATE):
                            ledger.decide(start["run_id"], "conditions", SLOW)
                            slow.add(ev["trial_id"])
        for trial in {r["trial_id"] for r in validate(b)}:
            folder = work / "conditions" / name / trial
            folder.mkdir(parents=True)
            write(folder / "judged.json", dict(
                rule="conditions" if trial in slow else None, reason=SLOW if trial in slow else None, start=dict(gpu_c=60.0, busiest=[[1, 2.0, "program"]]),
                visits={v: dict(accepted=True, reasons=[], mhz=1600.0, clock_share=0.9, gpu_c_max=95.0, rpm_min=4890.0)
                        for v in VISITS}))
    require(shape_of("pair") == "parallel" and out["individual"].m["experiment_id"] == ID, "Study names")
    return out


def main(target):
    """Write a synthetic work folder and the series that `publish.py` makes from it."""
    from publish import LOOSE, package, report

    work, series = target / "work", target / "series"
    work.mkdir(parents=True)
    bundles = build(work)
    for name in LOOSE:
        (work / name).write_text("{}\n")
    write(work / "complete.json", dict(studies={
        k: dict(manifest=b.sha, visits=len(validate(b))) for k, b in bundles.items()}))
    package(work, series / "data")
    (series / "report.md").write_text(report(series), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
