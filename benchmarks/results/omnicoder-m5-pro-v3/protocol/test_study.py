"""Check the schedule, the resumable execution and the joined values without a device."""

import contextlib
import importlib.util
import io
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run
from analyze import Index, summarize_all
from publish import acceptance, front, replace_section, report, same_change, shift
from rehearse import FASTER, SOURCES, build
from study import (CANDIDATE, CONTROLS, PAST, REPEATED, ROUNDS, SERVED, SPARES, STOCK, STUDIES, Study, groups,
                   process_count, repeated, round_events)
from tools.metrics import require
from tools.validate import HOME, read, write

SHORT = "code-10000-1024-x1"
ROOT = Path(__file__).resolve().parents[4]
RECORDED = (HOME / "results/omnicoder-m5-pro-v2/data/evidence/m5-omnicoder-v2/runs.jsonl.gz").is_file()


class Schedule(unittest.TestCase):
    def test_one_round_launches_only_lwie(self):
        events = list(round_events(1))
        self.assertEqual(len(events), process_count())
        self.assertEqual(process_count(), 55)
        self.assertNotIn(STOCK, {e["engine"].removesuffix("-mtp") for _, e in events})

    def test_past_version_runs_at_the_control_points_only(self):
        seen = {(o, e["case_id"]) for o, e in round_events(1) if e["engine"].startswith(PAST)}
        self.assertEqual(seen, {(k, case) for k, names in CONTROLS.items() for case in names})

    def test_second_round_reverses_the_first(self):
        orders = []
        for i in (1, 2):
            found = {}
            for owner, e in round_events(i):
                key = "individual" if owner == "served" else owner, e["case_id"]
                found.setdefault(key, []).append(e["engine"])
            orders.append(found)
        self.assertEqual(orders[0], {k: v[::-1] for k, v in orders[1].items()})

    def test_repeated_round_covers_every_compared_point(self):
        seen = {(o.removesuffix("-again"), e["case_id"], e["engine"]) for o, e in round_events(1, again=True)}
        plain = {(o, e["case_id"], e["engine"]) for o, e in round_events(1) if o != "served"}
        for old in (STOCK, PAST):
            self.assertEqual({(o, c, a.replace(CANDIDATE, old)) for o, c, a in plain if not a.startswith(PAST)},
                             {x for x in seen if x[2].removesuffix("-mtp") == old})
        self.assertEqual({(o, c) for o, c, a in seen if a.removesuffix("-mtp") == CANDIDATE},
                         {(k, case) for k, names in CONTROLS.items() for case in names})
        self.assertEqual(process_count(again=True), len(seen))

    def test_trials_are_unique(self):
        ids = Counter((o, e["trial_id"]) for i in range(1, ROUNDS + SPARES + 1) for o, e in round_events(i))
        self.assertEqual(set(ids.values()), {1})


class Host:
    """Stand in for the ledgers and the launcher. `fate` names the outcome of each process."""

    def __init__(self, fate=lambda owner, ev: "completed"):
        self.fate, self.rows, self.launched = fate, {k: [] for k in (*STUDIES, *REPEATED)}, []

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

            def decide(self, *_):
                pass
        return Fake()

    def launch(self, bundle, ledger, ev, refs, base):
        outcome = self.fate(bundle.key, ev)
        require(outcome != "stop", "Operator stop")
        self.launched.append((bundle.key, ev["case_id"], ev["engine"], ev["iteration"]))
        self.excluded = outcome == "noisy"
        pair = [dict(ev, run_id=f"{ev['trial_id']}-{v}", visit=v, excluded=False, exclusion_reason=None, error=None,
                     status="completed" if outcome == "noisy" else outcome) for v in ("first", "reset")]
        self.rows[bundle.key] += [dict(r, excluded=self.excluded) for r in pair]
        return pair

    def execute(self, again=False):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            (root / "experiments").mkdir()
            bundles = {}
            for k in REPEATED if again else STUDIES:
                (root / k).mkdir()
                (root / k / "runs.jsonl").write_text("")
                for name in ("host.json", "after.json"):
                    (root / k / name).write_text("{}")
                bundles[k] = SimpleNamespace(key=k, sha=k, root=root / k, p=dict(rest_s=0, exclusion_rules=dict(noise="")),
                                             cases={c: dict(concurrency=1) for _, c, _ in groups(again)},
                                             directory=lambda row, k=k: root / k)
            with (patch.object(run, "prepare", lambda *a: bundles), patch.object(run, "Ledger", self.ledger),
                  patch.object(run, "validate", lambda b: list(self.rows[b.key])), patch.object(run, "pins", lambda b: {}),
                  patch.object(run, "room", lambda *a: None), patch.object(run, "launch", self.launch),
                  patch.object(run, "exclusion", lambda a, b: "noise" if self.excluded else None)):
                run.execute(root, again)
            return (root / f"complete{'-again' if again else ''}.json").exists()


class Execution(unittest.TestCase):
    def test_quiet_run_needs_two_rounds(self):
        host = Host()
        self.assertTrue(host.execute())
        self.assertEqual(len(host.launched), ROUNDS * process_count())

    def test_noisy_process_repeats_its_whole_case_once(self):
        host = Host(lambda o, e: "noisy" if (o, e["case_id"], e["engine"], e["iteration"]) == ("served", SHORT, SERVED, 1)
                    else "completed")
        host.execute()
        extra = host.launched[ROUNDS * process_count():]
        self.assertEqual({(c, i) for _, c, _, i in extra}, {(SHORT, 3)})
        self.assertEqual({a for _, _, a, _ in extra}, {CANDIDATE, CANDIDATE + "-mtp", PAST, PAST + "-mtp", SERVED})

    def test_repeated_run_needs_one_round_and_replaces_a_noisy_case(self):
        host = Host(lambda o, e: "noisy" if (o, e["case_id"], e["engine"], e["iteration"]) ==
                    ("individual-again", SHORT, STOCK, 1) else "completed")
        self.assertTrue(host.execute(again=True))
        extra = host.launched[process_count(again=True):]
        self.assertEqual({(c, i) for _, c, _, i in extra}, {(SHORT, 2)})
        self.assertEqual({a.removesuffix("-mtp") for _, _, a, _ in extra}, {STOCK, CANDIDATE, PAST})

    def test_divergent_output_completes_its_round(self):
        host = Host(lambda o, e: "mismatch" if e["case_id"] == SHORT else "completed")
        host.execute()
        self.assertEqual(len(host.launched), ROUNDS * process_count())

    def test_resume_skips_finished_processes(self):
        host = Host(lambda o, e: "stop" if len(host.launched) == 20 else "completed")
        with self.assertRaisesRegex(ValueError, "Operator stop"):
            host.execute()
        host.fate = lambda o, e: "completed"
        host.execute()
        self.assertEqual(len(host.launched), len(set(host.launched)))
        self.assertEqual(len(host.launched), ROUNDS * process_count())

    def test_three_failures_in_a_row_stop_the_run(self):
        host = Host(lambda o, e: "failed")
        with self.assertRaisesRegex(ValueError, "Three processes"):
            host.execute()
        self.assertEqual(len(host.launched), 3)


@unittest.skipUnless(RECORDED, "The records of the first study are not in the repository")
class Values(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.bundles = build(Path(cls.folder.name))
        cls.definition = read(HOME / "schemas/figures-v1.json")
        cls.summary, _ = summarize_all(cls.bundles, cls.definition)

    def test_controls_pass_on_the_same_machine(self):
        self.assertTrue(self.summary["machine_unchanged"])
        self.assertEqual(len(self.summary["controls"]), 48)

    def test_known_speedup_is_recovered(self):
        change = Index(self.summary).change("individual", SHORT, CANDIDATE, PAST, "total_ns")
        self.assertAlmostEqual(change, FASTER - 1, delta=0.01)

    def test_same_rounds_recover_the_known_speedup(self):
        self.assertAlmostEqual(same_change(self.summary, SHORT, "total_ns"), FASTER - 1, delta=0.01)

    def test_published_values_stay_unchanged(self):
        source = read(HOME / "results/omnicoder-m5-pro-v2/data/results/summary.json")["results"]
        row = next(r for r in source if (r["case_id"], r["engine"], r["visit"]) == (SHORT, "llama", "first"))
        value = Index(self.summary).value("individual", SHORT, STOCK, "total_ns")
        self.assertEqual(value, row["stats"]["total_ns"].get("estimate", row["stats"]["total_ns"]["median"]))

    def test_divergent_output_leaves_the_values(self):
        rows = [r for r in self.summary["results"] if r["diagnostic"]]
        self.assertTrue(rows)
        self.assertTrue(all(not r["stats"] for r in rows))

    def test_repeated_manifests_freeze(self):
        """The published binaries of stock and the pinned LWIE builds form valid experiments."""
        root = Path(self.folder.name)
        for study, name in REPEATED.items():
            plain = study.removesuffix("-again")
            source = root / "source" / plain
            package, folder = SOURCES[plain]
            base = read(HOME / "results/omnicoder-m5-pro-v2" / package / "evidence" / folder / "experiment.json")
            first = self.bundles[plain].m
            lanes = {(plain, l["fixture_id"]): l for c in first["cases"] for l in c["lanes"]}
            m = repeated(study, base, first["engines"], lanes, "2026-12-24T12:00:00Z")
            path = root / "again" / plain
            path.mkdir(parents=True)
            (path / "figures-v1.json").write_bytes((HOME / "schemas/figures-v1.json").read_bytes())
            write(path / "experiment.json", m)
            shutil.copytree(source / "inputs", path / "inputs")
            bundle = run.freeze(path / "experiment.json", root / "again-experiments")
            self.assertEqual(Study(bundle.root).key, study)
            self.assertEqual(m["experiment_id"], name)

    def test_frozen_manifests_follow_the_schedule(self):
        for key, bundle in self.bundles.items():
            self.assertEqual(Study(bundle.root).key, key)


@unittest.skipUnless(RECORDED, "The records of the first study are not in the repository")
class SlowMachine(unittest.TestCase):
    def test_slower_control_points_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary, _ = summarize_all(build(Path(tmp), slow_controls=1.1), read(HOME / "schemas/figures-v1.json"))
        self.assertFalse(summary["machine_unchanged"])
        with self.assertRaisesRegex(ValueError, "only processes prompts faster"):
            shift(summary, "readme")

    def test_generated_texts_state_the_measured_shift(self):
        series = ROOT / "benchmarks/results/omnicoder-m5-pro-v3"
        summary = read(series / "data/results/summary.json")
        self.assertIn(shift(summary, "report"), report(series))
        self.assertIn(shift(summary, "readme"), front(series))


class ParallelDriver(unittest.TestCase):
    """The installer fits the sources of the checked-out version, the one that a merge would measure."""

    @unittest.skipUnless((ROOT / "modules/apple-m5-pro/qwen3.5/compute/src/native_prefix.rs").is_file(),
                         "The installer targets versions with prefix reuse")
    def test_installs_into_this_version(self):
        path = ROOT / "benchmarks/results/omnicoder-m5-pro-v3/parallel/install.py"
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
            metal = (tree / "modules/apple-m5-pro/qwen3.5/plugin/src/metal.rs").read_text()
        self.assertIn("load_sequences(reader, len, s.context, s.sequences)", metal)
        self.assertEqual(metal.count("self.batch(input, max, emit)"), 1)


class Acceptance(unittest.TestCase):
    def summary(self, **changed):
        drafts = dict(bonus_tokens=6, draft_tokens_accepted=31, draft_tokens_proposed=40,
                      draft_tokens_rejected=9, fallback_tokens=4, verification_steps=10)
        return dict(results=[dict(study="individual", case_id=SHORT, arm=CANDIDATE + "-mtp", visit="first",
                                  runs=[{}, {}], drafts=dict(drafts, **changed))])

    def test_each_count_stands_under_its_name(self):
        header, _, row, _ = acceptance(self.summary())
        cells = [[c.strip() for c in line.strip("|").split("|")] for line in (header, row)]
        self.assertEqual(dict(zip(*cells)), {
            "Input": "10K × 1", "Visit": "First use", "Rounds": "2", "Verifications": "10", "Proposed": "40",
            "Accepted": "31", "Rejected": "9", "Corrections": "4", "Bonuses": "6", "Accepted / proposed": "77.5%"})

    def test_unbalanced_counts_stop_the_report(self):
        with self.assertRaisesRegex(ValueError, "Draft balance"):
            acceptance(self.summary(draft_tokens_accepted=32))


class Readme(unittest.TestCase):
    def test_only_the_performance_section_changes(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        new = replace_section(text, "## Performance\n\nNew.\n")
        self.assertEqual(new.split("## Performance\n")[0], text.split("## Performance\n")[0])
        self.assertTrue(new.endswith(text[text.index("\n## Try a local model\n"):]))
        self.assertIn("\nNew.\n\n## Try a local model\n", new)


if __name__ == "__main__":
    unittest.main()
