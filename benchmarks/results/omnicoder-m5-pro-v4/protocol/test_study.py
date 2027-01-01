"""Check the schedule, the resumable execution and the reported values without a device."""

import contextlib
import csv
import importlib.util
import io
import re
import subprocess
import tarfile
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run
from analyze import described, renew, named, Index, summarize_all, join, shared_prefix
from publish import SECTION, acceptance, front, replace_section, staged
from archive import unpack
from rehearse import BROKEN, FASTER, build
from study import (CANDIDATE, ROUNDS, SERIES, SERVED, STOCK, STUDIES, Study, attempts, groups, process_count,
                   round_events)
from tools.metrics import require
from tools.validate import HOME, read

SHORT = "code-10000-1024-x1"
ROOT = Path(__file__).resolve().parents[4]
RECORDED = (HOME / "results/omnicoder-m5-pro-v2/data/evidence/m5-omnicoder-v2/runs.jsonl.gz").is_file()


class Schedule(unittest.TestCase):
    def test_both_engines_run_at_every_point(self):
        seen = {(o, e["case_id"], e["engine"]) for o, e in round_events(1) if o != "served"}
        for o, case, arm in seen:
            other = arm.replace(CANDIDATE, STOCK) if arm.startswith(CANDIDATE) else arm.replace(STOCK, CANDIDATE)
            self.assertIn((o, case, other), seen)
        self.assertEqual(process_count(), 83)
        self.assertEqual({e["engine"] for _, e in round_events(1)},
                         {STOCK, CANDIDATE, STOCK + "-mtp", CANDIDATE + "-mtp", SERVED})

    def test_second_round_reverses_the_first(self):
        orders = []
        for i in (1, 2):
            found = {}
            for owner, e in round_events(i):
                key = "individual" if owner == "served" else owner, e["case_id"]
                found.setdefault(key, []).append(e["engine"])
            orders.append(found)
        self.assertEqual(orders[0], {k: v[::-1] for k, v in orders[1].items()})

    def test_engines_start_a_case_equally_often(self):
        first = Counter(e["engine"].startswith(STOCK) for i in (1, 2) for _, e in round_events(i) if e["order"] == 1)
        self.assertLessEqual(abs(first[True] - first[False]), 6)

    def test_a_spare_round_keeps_the_order_that_it_replaces(self):
        for first, spare in ((1, 3), (1, 5), (2, 4), (2, 6)):
            orders = [[(o, e["case_id"], e["engine"]) for o, e in round_events(i)] for i in (first, spare)]
            self.assertEqual(*orders)

    def test_trials_are_unique(self):
        ids = Counter((o, e["trial_id"]) for i in attempts() for o, e in round_events(i))
        self.assertEqual(set(ids.values()), {1})


class Bed(contextlib.nullcontext):
    """Stand in for the measuring tool. `broken` counts the processes that break its rule."""

    def __init__(self, broken=()):
        super().__init__(self)
        self.broken, self.count = set(broken), 0

    def before(self, label):
        self.count += 1
        return dict(label=label, gpu_c=60)

    @contextlib.contextmanager
    def during(self, label):
        yield self

    def verdict(self, windows):
        (start, end), = windows
        require(start < end, "One timed interval")
        return dict(accepted=self.count not in self.broken, reasons=["slow clock"] if self.count in self.broken else [])


class Host:
    """Stand in for the ledgers and the launcher. `fate` names the outcome of each process."""

    def __init__(self, fate=lambda owner, ev: "completed"):
        self.fate, self.rows, self.launched = fate, {k: [] for k in STUDIES}, []

    def ledger(self, bundle):
        host = self

        class Fake:
            started = {(r["trial_id"], r["visit"]): r for r in host.rows[bundle.key]}

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def recover(self):
                pass

            def decide(self, run_id, rule, reason):
                for row in host.rows[bundle.key]:
                    if row["run_id"] == run_id:
                        row.update(excluded=True, exclusion_reason=rule)
        return Fake()

    def launch(self, bundle, ledger, ev, refs, base):
        outcome = self.fate(bundle.key, ev)
        require(outcome != "stop", "Operator stop")
        self.launched.append((bundle.key, ev["case_id"], ev["engine"], ev["iteration"]))
        self.excluded = outcome == "noisy"
        pair = [dict(ev, run_id=f"{ev['trial_id']}-{v}", visit=v, excluded=False, exclusion_reason=None, error=None,
                     batch_start_ns=1, batch_end_ns=2,
                     status="completed" if outcome == "noisy" else outcome) for v in ("first", "reset")]
        self.rows[bundle.key] += [dict(r, excluded=self.excluded) for r in pair]
        return pair

    def execute(self, bed=None, root=None, stop=False):
        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()):
            root = root or Path(stack.enter_context(tempfile.TemporaryDirectory()))
            (root / "experiments").mkdir(exist_ok=True)
            if stop:
                (root / "stop").write_text("")
            bundles = {}
            for k in STUDIES:
                (root / k).mkdir(exist_ok=True)
                (root / k / "runs.jsonl").write_text("")
                for name in ("host.json", "after.json"):
                    (root / k / name).write_text("{}")
                bundles[k] = SimpleNamespace(key=k, sha=k, root=root / k, p=dict(exclusion_rules=dict(noise="Noise", conditions="Rule")),
                                             m=dict(experiment_id=k), cases={c: dict(concurrency=1) for _, c, _ in groups()},
                                             directory=lambda row, k=k: root / k)
            for name, fake in (("prepare", lambda work: bundles), ("Ledger", self.ledger),
                               ("validate", lambda b: list(self.rows[b.key])), ("pins", lambda b: {}),
                               ("room", lambda *a: None), ("launch", self.launch),
                               ("exclusion", lambda a, b: "noise" if self.excluded else None)):
                stack.enter_context(patch.object(run, name, fake))
            run.execute(root, lambda work: bed or Bed(), lambda: dict(rule="test"))
            return (root / "complete.json").exists()


class Identity(unittest.TestCase):
    def pin(self, **wrong):
        """Record the builds of a work folder whose files carry the published digests, but for the wrong ones."""
        known = {}
        for study in ("individual", "pair", "scale"):
            m = run.published(study)
            known["model.gguf"] = m["model"]["gguf"]["sha256"]
            for e in m["engines"].values():
                for item in [e["binary"], *e["libraries"], *filter(None, [e["draft_model"]])]:
                    known[item["path"]] = item["sha256"]
                    if e["adapter"] == "lwie" and item is e["draft_model"]:
                        known["head.gguf"] = known["nextn-only.gguf"] = item["sha256"]
        known.update({k.replace("_", "."): v for k, v in wrong.items()})
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            fact = dict(version="0", commit="c", revision_utc="t", compiler="r")
            run.write(work / "revisions.json", dict(current=fact))
            for name in ("plain", "served"):
                (work / name).mkdir()
            (work / "served/nextn-only.gguf").touch()
            with patch.object(run, "digest", lambda p: known.get(str(p)) or known.get(Path(p).name, "0" * 64)):
                run.pin(work)
            return run.read(work / "builds.json")

    def test_published_files_are_accepted(self):
        self.assertEqual(self.pin()["engines"]["served"].keys(), {SERVED})

    def test_pilot_reads_the_rows_of_both_adapters(self):
        """The stock adapter records no Metal allocation."""
        builds = self.pin()
        lanes = {(study, f"code-{size}-lane1"): dict(tokens=dict(path="tokens.json"), reference=dict(path="reference.json"))
                 for study in STUDIES for size in (run.SHORT, run.LONG)}

        def capture(command, folder, timeout):
            job = run.read(folder / "job.json")
            served = "served" in job["model"]
            row = dict(outputs=[[1]], requests=[dict(cache_hits=0)], batch_start_ns=1, batch_end_ns=2,
                       observed=dict(options={}, dispatch=dict(speculation="adaptive" if served else "off")))
            if any("lwie" in path for path in job["libraries"] if "liblwie" in path):
                row["gpu_allocated_bytes"] = 1
            for _ in range(2):
                run.write(folder / "stdout.jsonl", row, "ab")
            return 0

        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()):
            work = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            for study in STUDIES:
                (work / "source" / study).mkdir(parents=True)
                (work / "source" / study / "reference.json").write_text("[1]")
            run.write(work / "builds.json", builds)
            for name, fake in (("inputs", lambda w: lanes), ("room", lambda *a: None), ("snapshot", lambda base: {}),
                               ("exclusion", lambda a, b: None), ("capture", capture)):
                stack.enter_context(patch.object(run, name, fake))
            run.pilot(work)
            checks = run.read(work / "pilot.json")["checks"]
        self.assertEqual(len(checks), 10)
        self.assertEqual(checks["single-llama-10k"]["gpu_allocated_bytes"], [None, None])
        self.assertEqual(checks["served-lwie-served-110k"]["gpu_allocated_bytes"], [1, 1])

    def test_another_head_or_model_is_refused(self):
        with self.assertRaisesRegex(ValueError, "prediction head"):
            self.pin(head_gguf="1" * 64)
        with self.assertRaisesRegex(ValueError, "weights"):
            self.pin(model_gguf="1" * 64)


class Execution(unittest.TestCase):
    def test_quiet_run_needs_two_rounds(self):
        host = Host()
        self.assertTrue(host.execute())
        self.assertEqual(len(host.launched), ROUNDS * process_count())

    def test_no_process_starts_without_a_rule(self):
        with patch.object(run.conditions, "FILES", ("absent.py",)), self.assertRaisesRegex(ValueError, "Install the measuring rule"):
            run.execute(Path("/nonexistent"))

    def test_the_tool_of_this_checkout_judges_both_requests(self):
        from tools import steady

        second = 10**9
        self.assertEqual(run.conditions.rule().keys(), {"steady.py", "steady.c"})
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsInstance(run.conditions.tool(Path(tmp)), steady.Testbed)
            bed = steady.Run(Path(tmp) / "process.samples.jsonl")
            for k in range(80):
                bed.samples += [dict(start_ns=k * second // 2, end_ns=(k + 1) * second // 2, mhz=1620 if k < 40 else 1500,
                                     top_mhz=1620, busy=100, gpu_mw=1),
                                dict(end_ns=(k + 1) * second // 2, gpu_c=90, rpm=4895, rpm_max=4900, held=True, system_w=70)]
            pair = [dict(visit=v, status="completed", batch_start_ns=a * second, batch_end_ns=b * second)
                    for v, a, b in (("first", 1, 19), ("reset", 21, 39))]
            found = run.verdicts(bed, pair)
        self.assertEqual({v: f["accepted"] for v, f in found.items()}, dict(first=True, reset=False))

    def test_noisy_process_repeats_its_whole_case_once(self):
        host = Host(lambda o, e: "noisy" if (o, e["case_id"], e["engine"], e["iteration"]) == ("served", SHORT, SERVED, 1)
                    else "completed")
        host.execute()
        extra = host.launched[ROUNDS * process_count():]
        self.assertEqual({(c, i) for _, c, _, i in extra}, {(SHORT, 3)})
        self.assertEqual({a for _, _, a, _ in extra}, {STOCK, STOCK + "-mtp", CANDIDATE, CANDIDATE + "-mtp", SERVED})

    def test_process_that_breaks_the_rule_repeats_its_case(self):
        host = Host()
        host.execute(Bed([7]))
        _, case, _, _ = host.launched[6]
        self.assertEqual({(c, i) for _, c, _, i in host.launched[ROUNDS * process_count():]}, {(case, 3)})

    def test_a_second_round_repeats_in_its_own_order(self):
        host = Host()
        host.execute(Bed([process_count() + 7]))
        _, case, _, _ = host.launched[process_count() + 6]
        arms = [a for _, c, a, i in host.launched if c == case and i == 2]
        self.assertEqual([a for _, _, a, i in host.launched if i == 4], arms)

    def test_divergent_output_completes_its_round(self):
        host = Host(lambda o, e: "mismatch" if e["case_id"] == SHORT else "completed")
        host.execute()
        self.assertEqual(len(host.launched), ROUNDS * process_count())

    def test_resume_skips_finished_processes(self):
        host = Host(lambda o, e: "stop" if len(host.launched) == 20 else "completed")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "Operator stop"):
                host.execute(root=Path(tmp))
            host.fate = lambda o, e: "completed"
            self.assertTrue(host.execute(root=Path(tmp)))
        self.assertEqual(len(host.launched), len(set(host.launched)))
        self.assertEqual(len(host.launched), ROUNDS * process_count())

    def test_process_without_its_check_is_excluded_on_resume(self):
        host = Host(lambda o, e: "stop" if len(host.launched) == 20 else "completed")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "Operator stop"):
                host.execute(root=Path(tmp))
            owner, case, arm, _ = host.launched[-1]
            trial = next(r["trial_id"] for r in host.rows[owner] if (r["case_id"], r["engine"]) == (case, arm))
            (Path(tmp) / "conditions" / owner / trial / "judged.json").unlink()
            host.fate = lambda o, e: "completed"
            host.execute(root=Path(tmp))
        self.assertEqual({(c, i) for _, c, _, i in host.launched[ROUNDS * process_count():]}, {(case, 3)})

    def test_stop_file_ends_between_processes(self):
        host = Host()
        self.assertFalse(host.execute(stop=True))
        self.assertEqual(host.launched, [])

    def test_three_failures_in_a_row_stop_the_run(self):
        host = Host(lambda o, e: "failed")
        with self.assertRaisesRegex(ValueError, "Three processes"):
            host.execute()
        self.assertEqual(len(host.launched), 3)


class Evidence(unittest.TestCase):
    def test_names_of_other_programs_stay_out(self):
        state = dict(gpu_c=60, busiest=[[1, 2.0, "program"]], disturbing="program 70%", engines="program")
        with tempfile.TemporaryDirectory() as tmp:
            work, copy = Path(tmp) / "work", Path(tmp) / "copy"
            run.write(work / "a/judged.json", dict(rule=None, start=state))
            run.write(work / "a/process.before.json", state)
            run.write(work / "a/process.samples.jsonl", dict(gpu_c=60))
            files = staged(work, [p for p in work.rglob("*") if p.is_file()], copy)
            self.assertEqual(len(files), 3)
            self.assertFalse(any("program" in p.read_text() for p in files))
            self.assertEqual(run.read(copy / "a/judged.json"), dict(rule=None, start=dict(gpu_c=60)))


@unittest.skipUnless(RECORDED, "The records of the first study are not in the repository")
class Values(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.bundles = build(Path(cls.folder.name))
        cls.summary = summarize_all(cls.bundles)

    def test_known_speedup_is_recovered(self):
        """The rehearsal scales LWIE's first study by a known factor and leaves stock alone."""
        index = Index(self.summary)
        source = run.read(ROOT / "benchmarks/results/omnicoder-m5-pro-v2/data/results/summary.json")["results"]
        for arm, factor in ((STOCK, 1), (CANDIDATE, FASTER)):
            old = next(r for r in source if (r["case_id"], r["engine"], r["visit"]) == (SHORT, arm, "first"))["stats"]["total_ns"]
            self.assertAlmostEqual(index.value("individual", SHORT, arm, "total_ns") / old["median"], factor, delta=0.02)

    def test_repeatability_is_the_distance_between_rounds(self):
        for row in self.summary["repeatability"]:
            self.assertAlmostEqual(row["spread"], 0.004, delta=0.0005)

    def test_divergent_output_leaves_the_values(self):
        rows = [r for r in self.summary["results"] if r["diagnostic"]]
        self.assertTrue(rows)
        counts = {"accepted_per_verification", "occupied_at_first"}
        self.assertTrue(all(r["stats"].keys() <= counts for r in rows))
        for row in rows:
            other = Index(self.summary).row(row["study"], row["case_id"], STOCK + "-mtp", row["visit"])
            self.assertEqual(row["shared_tokens"], other["shared_tokens"])

    def test_shared_prefix_counts_whole_verifications(self):
        step = dict(proposed=4, accepted=2, rejected=2, fallback=1, bonus=0)
        found = shared_prefix([step] * 5, 10)
        self.assertEqual((found["verification_steps"], found["draft_tokens_accepted"]), (3, 6))

    def test_joint_passes_replace_the_turns(self):
        request = dict(arrival_ns=0, prefill_start_ns=0, prefill_end_ns=10**9, first_token_ns=10**9,
                       last_token_ns=3 * 10**9, delivery_end_ns=4 * 10**9, actual_input=10_000, actual_output=1024)
        visit = dict(same=[True, True], requests=[request, request])
        case = "code-10000-1024-x2"
        rows = [dict(study="scale", case_id=c, arm=CANDIDATE + "-mtp", visit=v, stats=dict(total_ns=1), experiment_id="x", issues=[])
                for c in (case, "code-10000-1024-x4") for v in ("first", "reset")]
        joint = [dict(study="scale", case_id=case, arm=CANDIDATE + "-mtp", round=1, attempt=1, accepted=True,
                      visits=dict(first=visit, reset=visit))]
        join(rows, joint)
        self.assertEqual(rows[0]["stats"]["generation_tps"]["median"], 1023)
        self.assertEqual(rows[0]["stats"]["requests_hour"]["median"], 1800)
        self.assertEqual((rows[2]["stats"], len(rows[2]["issues"])), ({}, 1))
        joint[0]["visits"]["first"] = dict(visit, same=[True, False])
        with self.assertRaisesRegex(ValueError, "Outputs"):
            join(rows, joint)

    def test_a_later_revision_replaces_its_points_and_keeps_the_old_values(self):
        request = dict(arrival_ns=0, prefill_start_ns=0, prefill_end_ns=10**9, first_token_ns=10**9,
                       last_token_ns=3 * 10**9, delivery_end_ns=4 * 10**9, actual_input=10_000, actual_output=1024)
        visit = dict(same=[True, True], requests=[request, request])
        case, old = "code-10000-1024-x8", {m: described([1.0]) for m in ("total_ns", "prefill_tps", "generation_tps")}
        rows = [dict(study="scale", case_id=case, arm=arm, visit=v, stats=old, experiment_id="x", runs=["old"], issues=[])
                for arm in (STOCK, CANDIDATE) for v in ("first", "reset")]
        run = dict(study="scale", case_id=case, attempt=1, accepted=True, visits=dict(first=visit, reset=visit))
        later = [dict(run, arm=CANDIDATE, round=n, version="9.0.0", commit="c", at="2026-12-27T10:00:00Z") for n in (2, 1)] + [dict(run, arm=STOCK, round=1)]
        replaced, control = renew(rows, later)
        self.assertEqual([(r["runs"], r["stats"]) for r in replaced], [(["old"], old)] * 2)
        self.assertEqual((rows[2]["version"], rows[2]["rounds"], rows[2]["stats"]["generation_tps"]["median"]), ("9.0.0", [1, 2], 1023))
        self.assertEqual((rows[0]["stats"], len(control)), (old, 2))
        summary = dict(versions={STOCK: "v1", CANDIDATE: "1.0.0"})
        self.assertEqual([named(summary, r) for r in (rows[0], rows[2])], ["llama.cpp", "LWIE 9.0.0"])

    def test_published_points_name_the_build_that_measured_them(self):
        data = SERIES / "data"
        summary = read(data / "results/summary.json")
        now, before = "006c8ea0858c443240ec6eb2ac01c260d9c38b89", summary["revisions"][CANDIDATE]
        with tempfile.TemporaryDirectory() as tmp:
            unpack(data / "evidence/again", Path(tmp))
            built = read(Path(tmp) / "again-build.json")
        self.assertEqual(built["commit"], now)
        for path in sorted((data / "results/figures").glob("*/0[257]-*-mtp-*.csv")):
            with path.open() as f:
                rows = [r for r in csv.DictReader(f) if r["arm"].startswith(CANDIDATE)]
            for r in rows:
                later = "scalability" in path.name
                self.assertEqual(r["revision"], now if later else before)
                self.assertEqual(r["revision_utc"], "2026-12-26T15:39:13Z" if later else "2026-12-25T22:47:29Z")
                self.assertEqual(r["build_sha256"] == built["binary"], later)
        with (data / "results/cells.csv").open() as f:
            for r in csv.DictReader(f):
                later = r["runs"].startswith("again-")
                self.assertEqual(r["revision"] == now, later)
                self.assertEqual(r["version"] == built["version"], later)

    def test_excluded_process_is_shown_and_replaced(self):
        rows = self.summary["excluded"]
        self.assertEqual({(r["case_id"], r["arm"], r["iteration"], r["rule"]) for r in rows}, {(BROKEN, CANDIDATE, 2, "conditions")})
        self.assertTrue(all(r["values"]["total_ns"] for r in rows))
        self.assertEqual(Index(self.summary).row("individual", BROKEN, STOCK)["rounds"], [1, 4])

    def test_draft_counts_stand_under_their_names(self):
        lines = acceptance(self.summary)
        for line in lines[2:-1]:
            verified, proposed, accepted, rejected = (int(c.replace(",", "")) for c in re.split(r" *\| *", line)[5:9])
            self.assertEqual(proposed, accepted + rejected)
            self.assertLessEqual(proposed, 4 * verified)

    def test_frozen_manifests_follow_the_schedule(self):
        for key, bundle in self.bundles.items():
            self.assertEqual(Study(bundle.root).key, key)


class ParallelDriver(unittest.TestCase):
    """The installer fits the sources of the checked-out version, the one that a merge would measure."""

    @unittest.skipUnless((ROOT / "modules/apple-m5-pro/qwen3.5/compute/src/native_prefix.rs").is_file(),
                         "The installer targets versions with prefix reuse")
    def test_installs_into_this_version(self):
        path = ROOT / "benchmarks/results/omnicoder-m5-pro-v4/parallel/install.py"
        spec = importlib.util.spec_from_file_location("current_install", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            tree = Path(tmp) / ("0" * 40)
            tree.mkdir()
            data = subprocess.check_output(["git", "-C", ROOT, "archive", "HEAD", "modules", "sdk"])
            with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                archive.extractall(tree, filter="data")
            module.install(tree)
            driver = (tree / "modules/apple-m5-pro/qwen3.5/plugin/src/parallel.rs").read_text()
            metal = (tree / "modules/apple-m5-pro/qwen3.5/plugin/src/metal.rs").read_text()
        self.assertIn("load_sequences(reader, len, s.context, s.sequences)", metal)
        self.assertEqual(metal.count("self.batch(input, max, emit)"), 1)
        self.assertIn("speculate_emitting(", driver)


class Readme(unittest.TestCase):
    def test_only_the_section_of_this_model_changes(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        first, last = SECTION
        new = replace_section(text, f"{first}\n\nNew.\n")
        self.assertEqual(new.split(f"{first}\n")[0], text.split(f"{first}\n")[0])
        self.assertTrue(new.endswith(text[text.index(f"\n{last}\n"):]))
        self.assertIn(f"\nNew.\n\n{last}\n", new)

    def test_the_readme_holds_the_section_as_written(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertEqual(replace_section(text, front(Path(__file__).resolve().parents[1])), text)


if __name__ == "__main__":
    unittest.main()
