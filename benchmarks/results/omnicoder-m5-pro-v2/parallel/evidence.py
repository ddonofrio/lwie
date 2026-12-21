"""Publish the parallel experiments independently of the 131,072-position study."""

import shutil
import sys
import tempfile
from pathlib import Path

from archive import pack, review, unpack
from campaign import ID
from descriptive import summarize_study
from reference import verify_references
from release import checksums, compress_records, inventory, restore_records, traces
from series import SHORT_SCOPE, load_short_plan, parent_cut, verify_all
from shapes import ARMS, SHAPES, check_schedule
from tools.metrics import require
from scope import panels, render_panel
from tools.validate import Bundle, digest, inside, read, validate, write


def validate_link(shape, m):
    check_schedule(shape, m["cases"])
    if (m["experiment_id"] != shape.name or m["parent"] != ID or m["synthetic"]
            or set(m["engines"]) != set(ARMS)
            or any(e["unsupported"] for e in m["engines"].values())):
        raise ValueError("Require four runnable arms and the frozen parent")
    lanes = m["cases"][-1]["lanes"]
    require(len(lanes) == max(shape.counts), "All reference lanes are present")
    for case in m["cases"]:
        if case["lanes"] != lanes[:case["concurrency"]]:
            raise ValueError("Use the identical prompt and reference for each shared lane")


def validate_reference_link(w, plan, m):
    require(plan["engine"] == m["engines"]["llama"]
            and plan["model"] == m["model"]["gguf"]
            and plan["configuration"] == m["configuration"]
            and plan["generation"] == m["generation"], "Match the graded reference settings")
    lanes = m["cases"][-1]["lanes"]
    require([lane["fixture_id"] for lane in lanes] == plan["cases"], "Match the reference lane order")
    for lane in lanes:
        key = lane["fixture_id"]
        record = plan["inputs"][key]
        reference = f"inputs/{key}-ref.json"
        require(lane["tokens"] == record["tokens"]
                and lane["source_sha256"] == record["source_sha256"]
                and lane["reference"] == dict(path=reference, sha256=digest(inside(w / "source", reference))),
                "Match the measured lane to its preflight evidence")


def validate_series(root, key, shape):
    w = root / key
    complete = read(w / "campaign-complete.json")
    b = load_short_plan(root, Bundle(root / "experiments" / shape.name))
    validate_link(shape, b.m)
    require(complete["scope"] == SHORT_SCOPE and complete["manifest"] == b.sha
            and complete["visits"] == 2 * len(b.events)
            and complete["short_plan_sha256"] == digest(b.root / "short-plan.json"),
            "Complete descriptive ledger")
    plan = read(w / "preflight/plan.json")
    require(plan["parent_sha256"] == parent_cut(root)["manifest"]
            and plan["parent_cut_sha256"] == digest(root / "parent-cut.json")
            and plan["pins_sha256"] == digest(root / "final-pins")
            and plan["instrumentation_sha256"] == digest(root / "instrumentation.sha256"),
            "Parent cut and instrumentation provenance")
    verify_references(w, shape)
    validate_reference_link(w, plan, b.m)
    rows = validate(b)
    verify_all(b, shape, rows)
    return b, rows


def generate(root, out):
    out.mkdir(parents=True)
    links = []
    for key, shape in SHAPES.items():
        b, _ = validate_series(root, key, shape)
        summary = summarize_study(b)
        require(summary["manifest_sha256"] == b.sha
                and len(summary["results"]) == len(shape.counts)*8, "Parallel result count")
        folder = out / key
        folder.mkdir()
        shutil.copyfile(b.root / "summary.json", folder / "summary.json")
        spec = b.figures
        for visit in b.p["visits"]:
            rows = [row for row in summary["results"] if row["visit"] == visit]
            for fig in spec["figures"]:
                if fig["subset"] != shape.group:
                    continue
                dest = folder / visit
                for panel in panels(fig):
                    render_panel(b, rows, panel, dest)
                    name = panel["output"]
                    coverage = dest / (name + ".missing.json")
                    links.append(dict(
                        figure=panel["number"], visit=visit, capacity=shape.capacity,
                        mtp=panel["mode"], stem=f"{key}/{visit}/{name}",
                        status=read(coverage)["status"], experiment_id=shape.name,
                        manifest_sha256=b.sha))
    require(sorted((x["figure"], x["visit"], x["mtp"]) for x in links) ==
            [(n, v, m) for n in (2, 5, 7) for v in ("first", "reset") for m in (False, True)],
            "Exact parallel figures")
    write(out / "coverage.json", links)

def package(root, dest):
    dest.mkdir()
    evidence = dest / "evidence"
    names = [s.name for s in SHAPES.values()]
    files = traces(root, names)
    files.extend(root / f for f in ("parent.json", "instrumentation.sha256"))
    for key, shape in SHAPES.items():
        w = root / key
        for part in ("source/inputs", "preflight"):
            files.extend(p for p in (w / part).rglob("*") if p.is_file() and not p.name.startswith("."))
        files.extend(w / p for p in ("admission.jsonl", "campaign-complete.json"))
        folder = root / "experiments" / shape.name
        files.append(folder / "short-plan.json")
        public = evidence / shape.name
        public.mkdir(parents=True)
        review(folder / "experiment.json")
        shutil.copyfile(folder / "experiment.json", public / "experiment.json")
        compress_records(folder / "runs.jsonl", public / "runs.jsonl.gz")
    pack(root, evidence, files)
    write(evidence / "release.json", dict(version=1, scope=SHORT_SCOPE, parent=ID, experiments=names))
    generate(root, dest / "results")
    (dest / "SHA256SUMS").write_text(checksums(dest))


def reproduce(source, dest):
    require(checksums(source) == (source / "SHA256SUMS").read_text(), "Release checksums")
    evidence = source / "evidence"
    names = [s.name for s in SHAPES.values()]
    require(read(evidence / "release.json") == dict(version=1, scope=SHORT_SCOPE, parent=ID, experiments=names),
            "Parallel evidence format")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        unpack(evidence, root)
        for name in names:
            folder = root / "experiments" / name
            public = evidence / name
            shutil.copyfile(public / "experiment.json", folder / "experiment.json")
            restore_records(public / "runs.jsonl.gz", folder / "runs.jsonl")
        generate(root, dest)
    expected, actual = inventory(source / "results"), inventory(dest)
    require(expected.keys() == actual.keys(), "Match the complete output tree")
    for path in expected:
        if path.endswith((".json", ".csv", ".md")):
            require(expected[path] == actual[path], "Numerical reproduction " + path)
    print(f"Verified the parallel bundle. {sum(expected[k]==actual[k] for k in expected)}"
          f" of {len(expected)} files are byte-identical.")


if __name__ == "__main__":
    action = {"package": package, "reproduce": reproduce}[sys.argv[1]]
    action(Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve())
