import tempfile
import unittest
from pathlib import Path

from tools.fixture import observe, prepare
from tools.ledger import Ledger
from tools.validate import Bundle, read, validate, write


class Attempts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        prepare(self.root, small=True)
        self.b = Bundle(self.root)
        self.event = next(iter(self.b.events.values()))

    def test_interruption_idempotent_and_writer_exclusive(self):
        with Ledger(self.b) as log:
            log.begin(self.event)
            with self.assertRaises(BlockingIOError):
                with Ledger(self.b):
                    pass
        for _ in range(2):
            with Ledger(self.b) as log:
                log.recover()
        rows = validate(self.b)
        self.assertEqual([x["status"] for x in rows], ["interrupted"] * 2)
        with Ledger(self.b) as log, self.assertRaises(ValueError):
            log.begin(self.event)

    def test_failure_after_first_visit_and_decision_chain(self):
        with Ledger(self.b) as log:
            a, b = log.begin(self.event)
            log.finish(a, observe(self.b, a))
            log.finish(b, error="Example", status="failed")
            log.decide(a["run_id"], "drift", "Thermal event")
            with self.assertRaises(ValueError):
                log.decide(a["run_id"], "invented", "testing")
        rows = validate(self.b)
        self.assertTrue(rows[0]["excluded"])
        self.assertEqual(rows[1]["error"], "Example")
        with Ledger(self.b) as log:
            log.decide(a["run_id"], None, "Reviewed sensor evidence")
        self.assertFalse(validate(self.b)[0]["excluded"])
        path = self.root / "runs.jsonl"
        with path.open("ab") as out:
            out.write(path.read_bytes().splitlines(True)[0])
        with self.assertRaises(ValueError):
            validate(self.b)

    def test_replay_and_tamper(self):
        with Ledger(self.b) as log:
            a, b = log.begin(self.event)
            obs = observe(self.b, a)
            obs["outputs"][0]["ids"][3] += 1
            log.finish(a, obs)
            log.finish(b, status="timeout", error="deadline")
        r = validate(self.b)[0]
        self.assertEqual(r["status"], "mismatch")
        self.assertEqual(r["validation"]["first_mismatch"]["index"], 3)
        (self.root / "evidence" / r["run_id"] / "observation.json").write_text("{}")
        with self.assertRaises(ValueError):
            validate(self.b)

    def test_settings_and_manifest(self):
        with Ledger(self.b) as log:
            a, b = log.begin(self.event)
            for x in (a, b):
                o = observe(self.b, x)
                o["observed"]["generation"]["seed"] += 1
                with self.assertRaises(ValueError):
                    self.b.record(x, o)
        path = self.root / "experiment.json"
        m = read(path)
        m["scope"] = "client"
        write(path, m)
        with self.assertRaises(ValueError):
            Bundle(self.root)

    def test_numeric_identity_and_energy_contract(self):
        from tools.validate import check

        with Ledger(self.b) as log:
            a, _ = log.begin(self.event)
            row = log.finish(a, observe(self.b, a))
        for key, bad in (
            ("schema_version", 2),
            ("actual_concurrency", 1.0),
            ("started_at", "2026-99-99T11:00:00Z"),
        ):
            with self.assertRaises(ValueError):
                check("run", dict(row, **{key: bad}))
        obs = observe(self.b, a)
        obs["energy"]["generation"]["average_power_mw"] = 100
        with self.assertRaises(ValueError):
            self.b.record(a, obs)

    def test_reject_inconsistent_measured_settings(self):
        with Ledger(self.b) as log:
            a, _ = log.begin(self.event)
        for key in ["clock", "draft_depth", "input_sha256", "selection"]:
            obs = observe(self.b, a)
            obs["observed"][key] = "x"
            with self.assertRaises(ValueError):
                self.b.record(a, obs)

    def test_fully_unsupported_case_records_reason_before_reference_generation(self):
        from tools.validate import digest

        path = self.root / "experiment.json"
        m = read(path)
        case = m["cases"][0]
        ref = case["lanes"][0]["reference"]
        write(self.root / ref["path"], dict(unavailable="Device capacity"))
        ref["sha256"] = digest(self.root / ref["path"])
        for arm in case["arms"]:
            m["engines"][arm]["unsupported"][case["case_id"]] = "Device capacity"
        m["protocol"]["default_check"] = None
        write(path, m)
        (self.root / "manifest.sha256").write_text(digest(path))
        b = Bundle(self.root)
        with Ledger(b) as log:
            for ev in b.events.values():
                for s in log.begin(ev):
                    log.finish(s, status="unsupported", error="Device capacity")
        self.assertEqual(len(validate(b)), 4)
