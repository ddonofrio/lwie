"""Run a trusted local benchmark or reproduce a frozen bundle offline."""

import argparse
import json
import sys
import tarfile
from pathlib import Path

from tools.aggregate import aggregate
from tools.artifacts import digest
from tools.ledger import Ledger
from tools.matrix import standard
from tools.metrics import require
from tools.runner import execute, freeze
from tools.validate import HOME, Bundle, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=HOME / "experiments",
        help="Local evidence and summaries",
    )
    sub = parser.add_subparsers(dest="action", required=True)
    matrix = sub.add_parser("matrix", help="Print case skeletons")
    matrix.add_argument(
        "--subset", choices=["sweep", "parallel", "scaling", "mtp", "history"]
    )
    for op in ("run", "all"):
        p = sub.add_parser(
            op,
            help="Freeze and run a reviewed local manifest"
            + (" then reproduce all outputs" if op == "all" else ""),
        )
        p.add_argument("manifest", type=Path)
    for op in ("validate", "aggregate", "recover", "decide"):
        p = sub.add_parser(op)
        p.add_argument("experiment")
        if op == "decide":
            p.add_argument("run_id")
            p.add_argument("rule", help="Predeclared exclusion key or 'reinstate'")
            p.add_argument("reason")
    p = sub.add_parser(
        "plot", help="Validate and derive plots from original measurements"
    )
    p.add_argument("experiments", nargs="+")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument(
        "--view", choices=["standard", "occupied", "through-first"], default="standard"
    )
    sub.add_parser(
        "fixture", help="Extract and reproduce the supplied synthetic bundle"
    )
    args = parser.parse_args()
    action = args.action
    root = args.root.resolve()

    def load(name):
        require((root / name).resolve().parent == root, "Experiment ID")
        b = Bundle(root / name)
        require(b.m["experiment_id"] == name, "Experiment directory must match its ID")
        return b

    if action == "matrix":
        print(
            json.dumps(
                [
                    c
                    for c in standard()
                    if not args.subset or args.subset in c["subsets"]
                ],
                indent=2,
            )
        )
        return 0
    if action in ("run", "all"):
        b = freeze(args.manifest, root)
        success = execute(b)
        if action == "run":
            return 0 if success else 2
    elif action == "fixture":
        archive = HOME / "fixtures/offline-v1.tar.gz"
        require(
            digest(archive) == archive.with_suffix(".sha256").read_text().split()[0],
            "Fixture checksum",
        )
        if not (root / "offline-v1").exists():
            with tarfile.open(archive) as tar:
                tar.extractall(root, filter="data")
        b = load("offline-v1")
    elif action == "plot":
        bundles = [load(n) for n in args.experiments]
        b = bundles[0]
    else:
        b = load(args.experiment)
    if action in ("recover", "decide"):
        with Ledger(b) as log:
            if action == "recover":
                log.recover()
            else:
                validate(b)
                log.decide(
                    args.run_id,
                    None if args.rule == "reinstate" else args.rule,
                    args.reason,
                )
    if action in ("recover", "decide", "validate"):
        print(
            f"{b.m['experiment_id']}: {len(validate(b))}/{len(b.events) * 2} visits verified"
        )
        return 0
    summaries = []
    for src in bundles if action == "plot" else [b]:
        data = aggregate(src)
        print(src.root / "summary.json", data["attempts"], "visits", data["statuses"])
        summaries.append((src, data))
    if action != "aggregate":
        from tools.plot import plot

        view = getattr(args, "view", "standard")
        folder = b.root / ("history" if len(summaries) > 1 else "figures")
        if view != "standard":
            folder = folder / view
        plot(
            summaries,
            folder,
            synthetic=action == "fixture" or getattr(args, "synthetic", False),
            view=view,
        )
        print(folder)
    return 2 if action == "all" and not success else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, TypeError, KeyError, OSError) as exc:
        sys.exit(f"Benchmark validation failed: {exc}")
