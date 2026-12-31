"""Check the schedule, the values, the evidence and the text without a device."""

import tempfile
import unittest
from pathlib import Path

import account
import beside
from beside import ARMS, CASES, DEFAULT, FOUND, LWIE, OMLX, OMLX_MTP, ROUNDS, WARM, WIDE_MTP, arms, schedule
from tools.validate import read, write

S = 10**9
GONE = ("long-code-125000-x1", OMLX_MTP, 1)


def session(work, plan):
    """A session with invented times: arm k takes k more tenths of a second for its prompt."""
    write(work / "series/builds.json", dict(version="0.0.0-rehearsal", commit="0" * 40, system="none", compiler="none"))
    write(work / "setup.json", dict(series=str(work / "series"), omlx="/private/o", plain="/private/p", mtp="/private/m", version="0", native="{}",
                                    packages=[], weights={}, rule={}, synthetic=True))
    for case in CASES:
        write(work / "prompts" / f"{case.name}.json", dict(tokens=case.tokens, read_by_omlx=case.tokens, reply="one two" if case.group == "sweep" else None))
    for number, (i, case, arm) in enumerate(plan):
        folder, start = work / "runs" / f"{i}-{case.name}-{arm}-1", (number + 1) * 1000 * S
        first = start + case.tokens * S // 1000 + ((*ARMS, LWIE + WARM, DEFAULT + WARM).index(arm) + i) * S // 10
        last = first + 10 * S
        times = dict(arrival_ns=start, first_token_ns=first, last_token_ns=last, delivery_end_ns=last + 1000)
        folder.mkdir(parents=True)
        if arm in ARMS:
            used = dict(prompt_tokens=case.tokens, completion_tokens=1024, prompt_tokens_details=dict(cached_tokens=0))
            gone = (case.name, arm, i) == GONE
            write(folder / "reply.json", dict(found=dict(times, usage=None if gone else used, reason="error" if gone else "length", text="one two")))
            (folder / "server.txt").write_text("INFO - Prefill throttled for x\n" if arm == OMLX_MTP else "INFO - \n")
        else:
            write(folder / "stdout.jsonl", dict(requests=[dict(times, actual_output=1024, actual_input=case.tokens, cache_hits=0)], outputs=[dict(bytes_hex=b"one two".hex())]))
        write(folder / "wired.json", dict(idle=[0, 0], rows=[[t, 10 * 2**30, 0] for t in range(start, last, S // 2)]))
        write(folder / "host.json", [])
        write(folder / "record.json", dict(at="2026-12-30T00:00:00Z", round=i, case=case.name, arm=arm, attempt=1, rule=None))
        label = work / "conditions/runs" / folder.name
        write(Path(f"{label}.before.json"), dict(gpu_c=50.0, busiest=["a program"]))
        rows = []
        for t in range(start - S, last + 2 * S, S // 2):
            rows += [dict(end_ns=t, gpu_c=70.0, rpm=4900.0, rpm_max=4900.0, held=True, system_w=50.0),
                     dict(start_ns=t, end_ns=t + S // 2, cpu_mw=1.0, gpu_mw=30000.0, pressure="Nominal", mhz=1620.0, busy=99.0, top_mhz=1620.0)]
        Path(f"{label}.samples.jsonl").write_text("".join(beside.json.dumps(r) + "\n" for r in rows))


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name).resolve()
        old = [row for row in schedule() if row[0] == 1 and row[2] in ARMS]
        session(cls.root / "old", old)
        session(cls.root / "new", [(i, case, arm) for i, case, arm in schedule() if arm not in ARMS or i == 2])
        account.gather(cls.root / "work", [cls.root / "old", cls.root / "new"])
        account.package(cls.root / "work", cls.root / "data")
        cls.summary = read(cls.root / "data/results/summary.json")

    def test_the_second_round_mirrors_the_first(self):
        plan = schedule()
        for case in CASES:
            one, two = ([a.removesuffix(WARM) for i, c, a in plan if (i, c) == (n, case)] for n in (1, 2))
            self.assertEqual((one, set(one)), (two[::-1], set(arms(case))))

    def test_values_come_from_every_session(self):
        index = account.Index(self.summary)
        name = "sweep-code-10000-x1"
        self.assertAlmostEqual(index.value(name, OMLX, "ttft_ns") / S, 10.15)
        self.assertAlmostEqual(index.value(name, OMLX, "generation_tps"), 102.3)
        self.assertAlmostEqual(index.value(name, DEFAULT, "ttft_ns") / S, 10.65)
        self.assertEqual([index.stat(name, arm, "total_ns")["n"] for arm in (OMLX, LWIE)], [ROUNDS, ROUNDS])

    def test_the_evidence_rebuilds_without_private_data(self):
        account.reproduce(self.root / "data", self.root / "again")
        with tempfile.TemporaryDirectory() as tmp:
            account.unpack(self.root / "data/evidence", Path(tmp).resolve() / "w")
            text = "".join(p.read_text() for p in Path(tmp).rglob("*.json"))
        self.assertNotIn("/private/", text)
        self.assertNotIn("a program", text)

    def test_the_report_names_every_point_where_lwie_does_not_lead(self):
        text = account.report(self.root)
        self.assertIn("Rehearsal on synthetic values", text)
        rest = [v for v in read(self.root / "data/results/verdicts.json") if v["result"] != "ahead"]
        self.assertIn(f"{len(rest)} of ", text)
        self.assertEqual(sum(line.endswith(("| behind |", "| level |")) for line in text.splitlines()), len(rest))

    def test_a_request_that_omlx_gave_up_has_no_value(self):
        index, text = account.Index(self.summary), account.report(self.root)
        self.assertIsNone(index.stat(*GONE[:2], "total_ns"))
        self.assertIsNotNone(index.stat(GONE[0], WIDE_MTP, "total_ns"))
        kept = next(r for r in self.summary["results"] if (r["case"], r["arm"]) == GONE[:2])
        self.assertEqual([o["finished"] for o in kept["outcomes"]], [False, True])
        self.assertNotIn("not finished", text)
        rows = (self.root / "data/results/figures/generation-mtp-on.csv").read_text().splitlines()
        self.assertEqual(len([r for r in rows if ",omlx-best-mtp," in r]), len(account.LENGTHS))

    def test_the_readme_gets_its_part_once(self):
        section, page = account.front(self.root), "# A\n\n### B\n\nEvery other speed figure is new.\n"
        once = account.with_section(page, section)
        self.assertEqual(account.with_section(once, section), once)
        self.assertEqual(once.count(account.SECTION), 1)
        self.assertIn(FOUND["long-code-125000-x1"].name and "at 125K", once)
        self.assertIn(WIDE_MTP, {r["arm"] for r in self.summary["results"]})


if __name__ == "__main__":
    unittest.main()
