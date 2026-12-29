"""Single writer with pre-launch identities, durable starts and replayable corrections."""

import fcntl
from uuid import uuid4

from tools.artifacts import checksum, digest, lines, read, write
from tools.metrics import require
from tools.validate import check, ref_id, utc


class Ledger:
    def __init__(self, bundle, clock=utc, identity=uuid4):
        self.b = bundle
        self.clock = clock
        self.identity = identity
        self.path = bundle.root / "runs.jsonl"

    def __enter__(self):
        self.lock = (self.b.root / ".lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.finished = {row["run_id"]: ref_id(row) for row in lines(self.path)}
            self.started = set(self.finished.values())
            for marker in (self.b.root / "evidence").glob("*/start.json"):
                self.started.add(ref_id(read(marker)))
        except BaseException:
            self.lock.close()
            raise
        return self

    def __exit__(self, *args):
        self.lock.close()

    def begin(self, event, host=None):
        require(event == self.b.events[event["trial_id"]], "Trial schedule")
        starts = []
        for visit in self.b.p["visits"]:
            s = dict(
                trial_id=event["trial_id"],
                visit=visit,
                run_id=str(self.identity()),
                started_at=self.clock(),
                manifest_sha256=self.b.sha,
            )
            require(ref_id(s) not in self.started, "Trial already started")
            d = self.b.directory(s)
            d.mkdir(parents=True)
            write(d / "start.json", s, "xb")
            write(
                d / "host.json",
                host
                or dict.fromkeys(
                    ("thermal", "pressure", "power", "drift"), "Synthetic fixture"
                ),
                "xb",
            )
            self.started.add(ref_id(s))
            starts.append(s)
        return starts

    def finish(self, s, observation=None, **outcome):
        d = self.b.directory(s)
        require(
            s["run_id"] not in self.finished and s == read(d / "start.json"),
            "Open attempt required",
        )
        if observation is not None:
            write(d / "observation.json", observation, "xb")
        row = self.b.record(s, observation, **outcome)
        row.update(
            ended_at=self.clock(),
            evidence={f.name: digest(f) for f in d.iterdir() if f.is_file()},
        )
        check("run", row)
        write(self.path, row, "ab")
        self.finished[row["run_id"]] = ref_id(s)
        return row

    def recover(self):
        for file in sorted(
            (self.b.root / "evidence").glob("*/start.json"),
            key=lambda f: ref_id(read(f)),
        ):
            s = read(file)
            if s["run_id"] in self.finished:
                continue
            if not (file.parent / "host.json").exists():
                write(
                    file.parent / "host.json",
                    dict.fromkeys(
                        ("thermal", "pressure", "power", "drift"),
                        "Interrupted before host snapshot",
                    ),
                )
            row = self.b.base(s)
            reason = self.b.m["engines"][row["engine"]]["unsupported"].get(
                row["case_id"]
            )
            self.finish(
                s,
                status="unsupported" if reason else "interrupted",
                error=reason or "Recovered unfinished visit",
            )
        # A stop while writing the pair of start markers also consumes that process.
        for trial, visit in list(self.started):
            if (trial, "reset") not in self.started:
                s = dict(
                    trial_id=trial,
                    visit="reset",
                    run_id=str(self.identity()),
                    started_at=self.clock(),
                    manifest_sha256=self.b.sha,
                )
                write(self.b.directory(s) / "start.json", s, "xb")
                self.started.add(ref_id(s))
                self.recover()
                break

    def decide(self, run_id, rule, reason):
        require(
            run_id in self.finished
            and (rule is None or rule in self.b.p["exclusion_rules"])
            and reason,
            "Decision rule",
        )
        path = self.b.root / "decisions.jsonl"
        head = None
        for decision in lines(path):
            require(head == decision["previous"], "Decision chain")
            head = checksum(decision)
        write(
            path,
            dict(
                run_id=run_id,
                manifest_sha256=self.b.sha,
                at=self.clock(),
                previous=head,
                rule=rule,
                reason=reason,
            ),
            "ab",
        )
