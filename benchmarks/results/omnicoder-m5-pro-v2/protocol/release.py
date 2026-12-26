"""Build or reproduce a self-contained, measured OmniCoder evidence release."""

import argparse
import gzip
import shutil
import tempfile
import sys
from pathlib import Path

from archive import pack, review, unpack
from campaign import ID
from measure import schedule, verify_references
from preview import load_pilot, preview
from tables import tables
from descriptive import summarize_study
from short import CHILD
from tools.metrics import require
from tools.validate import Bundle, digest, read, write

PILOT = ID + "-pilot"
DIAGNOSTIC = Path(__file__).resolve().parents[1] / "diagnostic"


def replay_reader(scores=False):
    sys.path.insert(0, str(DIAGNOSTIC))
    try:
        if scores:
            import verify_scores
            return verify_scores
        import verify_replay
        return verify_replay
    finally:
        sys.path.pop(0)
FILES = [
    "admission.jsonl",
    "inputs.json",
    "diagnostics.json",
    "pins",
    "final-pins",
    "pilot-complete.json",
    "parent-cut.json",
    "short-plan.json",
    "short-complete.json",
]


def traces(work, experiments):
    paths = [work / name for name in FILES if (work / name).is_file()]
    for part in ["preflight", "preflight-d", "source/inputs", "qualification"]:
        paths.extend(
            p
            for p in (work / part).rglob("*")
            if p.is_file() and not p.name.startswith(".")
        )
    for name in experiments:
        root = work / "experiments" / name
        for part in ["manifest.sha256", "figures-v1.json", "decisions.jsonl"]:
            if (root / part).exists():
                paths.append(root / part)
        for part in ["evidence", "inputs"]:
            paths.extend(
                p
                for p in (root / part).rglob("*")
                if p.is_file() and not p.name.startswith(".")
            )
    return paths


def compress_records(src, dest):
    review(src)
    with (
        src.open("rb") as f,
        dest.open("xb") as out,
        gzip.GzipFile(
            filename="", fileobj=out, mode="wb", mtime=0, compresslevel=6
        ) as stream,
    ):
        shutil.copyfileobj(f, stream)


def restore_records(src, dest):
    with gzip.open(src, "rb") as stream, dest.open("xb") as out:
        shutil.copyfileobj(stream, out)


RENDERED = (".png", ".svg", ".md")


def inventory(root):
    """Digests of the data. Charts and written tables are generated from it and stay out of the release."""
    return {
        p.relative_to(root).as_posix(): digest(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and not p.name.startswith(".") and p.name != "SHA256SUMS"
        and p.suffix not in RENDERED
    }


def checksums(root):
    return "".join(f"{sha}  {path}\n" for path, sha in inventory(root).items())


def short_bundles(work):
    from short import active_events, child_manifest, finished_processes
    from tools.validate import lines

    parent = Bundle(work / "experiments" / ID)
    child = Bundle(work / "experiments" / CHILD)
    cut_path, plan_path = work / "parent-cut.json", work / "short-plan.json"
    cut, plan = read(cut_path), read(plan_path)
    complete = read(work / "short-complete.json")
    require(cut["manifest"] == parent.sha and cut["scope"] == plan["scope"] == "short-v1"
            and cut["ledger_sha256"] == digest(parent.root / "runs.jsonl")
            and cut["visits"] == 228 == sum(1 for _ in lines(parent.root / "runs.jsonl"))
            and plan["parent_cut_sha256"] == digest(cut_path), "Preserved original ledger")
    events = active_events(parent, child)
    require(child_manifest(parent.m, child.m["created_at"]) == child.m
            and complete["manifest"] == plan["manifest"] == child.sha
            and complete["plan_sha256"] == digest(plan_path)
            and complete["ledger_sha256"] == digest(child.root / "runs.jsonl")
            and plan["events"] == list(events)
            and complete["visits"] == plan["visits"] == 82
            and complete["processes"] == plan["processes"] == 41
            and finished_processes(list(lines(child.root / "runs.jsonl")), events,
                                   child.p["visits"]) == len(events), "Complete short plan")
    return parent, child


def generate(work, out, *, pilot_only=False):
    pilot, _ = load_pilot(work)
    preview(work)
    shutil.copytree(work / "preview", out / "pilot")
    if pilot_only or not (work / "experiments" / ID).is_dir():
        return
    from qualify_pairs import verify

    verify(work / "qualification")
    paired = out / "qualification"
    paired.mkdir()
    for name in ("summary.json", "visits.csv", "manifest.json"):
        shutil.copyfile(work / "qualification" / name, paired / name)
    verify_references(work)
    bundle, child = short_bundles(work)
    write(out / "conversation-replay.json", dict(
        experiment=CHILD, scope="unscored", case_id="conversation-10000-1024-x1",
        runner_sha256=digest(DIAGNOSTIC / "conversation.py"),
        receipts=replay_reader().verify(work, DIAGNOSTIC / "conversation.py"),
        scores=replay_reader(True).verify_scores(work, DIAGNOSTIC / "conversation.py")))
    require(
        not bundle.m["synthetic"] and bundle.m["parent"] == pilot.m["experiment_id"],
        "Measured campaign lineage",
    )
    cells = schedule(bundle.m["cases"])
    summary = summarize_study(bundle, child=child)
    require(len(summary["results"]) == 2 * len(cells), "Two visits per cell")
    shutil.copyfile(bundle.root / "summary.json", out / "summary.json")
    from scope import individual_charts, published

    view = published(bundle)
    individual_charts(view, summary, out / "figures", child)
    tables(view, summary, out)
    require(
        len(list((out / "figures").glob("*/*.missing.json"))) == 2 * len(view.figures["figures"]),
        "Individual figures for both visits",
    )


def build(work, release, pilot_only):
    require(not release.exists(), "Fresh output directory")
    names = [PILOT] if pilot_only else [PILOT, ID, CHILD]
    load_pilot(work)
    if not pilot_only:
        verify_references(work)
        short_bundles(work)
    release.mkdir(parents=True)
    evidence = release / "evidence"
    for name in names:
        folder = work / "experiments" / name
        public = evidence / name
        public.mkdir(parents=True)
        review(folder / "experiment.json")
        shutil.copyfile(folder / "experiment.json", public / "experiment.json")
        compress_records(folder / "runs.jsonl", public / "runs.jsonl.gz")
    paths = traces(work, names)
    if not pilot_only:
        paths.extend(replay_reader().replay_files(work, DIAGNOSTIC / "conversation.py"))
        paths.extend(replay_reader(True).score_files(work, DIAGNOSTIC / "conversation.py"))
    if pilot_only:
        paths = [
            p
            for p in paths
            if p.relative_to(work).parts[0] == "experiments"
            or p.name in ("pilot-complete.json", "inputs.json", "final-pins")
        ]
    pack(work, evidence, paths)
    write(evidence / "release.json", dict(version=2, experiments=names, scope="short-v1"))
    generate(work, release / "results", pilot_only=pilot_only)
    (release / "SHA256SUMS").write_text(checksums(release))


def compare(published, rebuilt):
    """Require equal data files. A summary also names the digests of the tools that wrote it, which
    change with the repository, so those stay out of the comparison."""
    expected, actual = inventory(published), inventory(rebuilt)
    require(expected.keys() == actual.keys(), "Matching data paths")
    other = []
    for path in expected:
        if expected[path] == actual[path]:
            continue
        require(Path(path).name == "summary.json", "Numerical reproduction " + path)
        a, b = (read(root / path) for root in (published, rebuilt))
        require(a.pop("source_digests", None) != b.pop("source_digests", None) and a == b, "Numerical reproduction " + path)
        other.append(path)
    print(f"{len(expected) - len(other)} of {len(expected)} data files are byte-identical.")
    for path in other:
        print(f"{path} has equal values and other tool versions.")


def reproduce(release, destination):
    require(
        (release / "SHA256SUMS").read_text() == checksums(release), "Release checksums"
    )
    evidence = release / "evidence"
    manifest = read(evidence / "release.json")
    require(
        manifest["version"] == 2 and manifest["experiments"] in ([PILOT], [PILOT, ID, CHILD]) and manifest["scope"] == "short-v1",
        "Supported experiments",
    )
    require(not destination.exists(), "Fresh reproduction directory")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        unpack(evidence, work)
        for name in manifest["experiments"]:
            folder = work / "experiments" / name
            public = evidence / name
            shutil.copyfile(public / "experiment.json", folder / "experiment.json")
            restore_records(public / "runs.jsonl.gz", folder / "runs.jsonl")
        generate(work, destination)
    compare(release / "results", destination)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    packer = sub.add_parser("package")
    packer.add_argument("work", type=Path)
    packer.add_argument("--pilot-only", action="store_true")
    packer.add_argument("release", type=Path)
    reader = sub.add_parser("reproduce")
    reader.add_argument("release", type=Path)
    reader.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.action == "package":
        build(args.work, args.release, args.pilot_only)
    else:
        reproduce(args.release, args.output)
