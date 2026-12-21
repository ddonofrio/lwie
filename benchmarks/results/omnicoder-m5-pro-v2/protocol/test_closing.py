"""Offline publication gates for the final v0.0.1 report."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from closing import (
    CHILD, DIALOGUE, check_dialogue, dialogue_margins, figure_catalog, format_panel, interval,
    observed_stat, require_cells, takeaways, verify_point,
)
from tools.validate import write


class ClosingReport(unittest.TestCase):
    def test_public_numbers_and_precise_panel_counts(self):
        figures = figure_catalog()
        self.assertEqual(list(figures), list(range(1, 9)) + [10, 11])
        self.assertEqual(sum(len(panels) for _, panels in figures.values()) * 2, 36)
        for number in range(1, 9):
            self.assertEqual([x["mode"] for x in figures[number][1]], [False, True])
        self.assertEqual([x["mode"] for x in figures[10][1]], [None])
        self.assertEqual([x["mode"] for x in figures[11][1]], [None])

    def test_observed_panel_requires_data_and_both_formats(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            stem = "data/results/figures/first/example"
            path = root / stem
            path.parent.mkdir(parents=True)
            cover = path.with_suffix(".missing.json")
            cover.write_text('{"status":"observed","gaps":[],"synthetic":false}')
            path.with_suffix(".csv").write_text("metric,arm\n")
            records = [{"metric": "generation_tps"}]
            with self.assertRaisesRegex(ValueError, "image coverage"):
                format_panel(root, stem, "MTP off", "test figure", records)
            for ext in (".png", ".svg"):
                path.with_suffix(ext).touch()
            self.assertIn(".png", format_panel(root, stem, "MTP off", "test figure", records))
            with self.assertRaisesRegex(ValueError, "observed chart"):
                format_panel(root, stem, "MTP off", "test figure", [])
            cover.write_text('{"status":"qualified","gaps":[],"synthetic":false}')
            with self.assertRaisesRegex(ValueError, "observed chart"):
                format_panel(root, stem, "MTP off", "test figure", records)

    def test_incomplete_or_synthetic_result_sets_are_rejected(self):
        m = {
            "cases": [{"case_id": "input", "arms": ["baseline", "candidate"]}],
            "protocol": {"visits": ["first", "reset"]},
        }
        rows = [dict(case_id="input", engine=arm, visit=visit)
                for visit in ("first", "reset") for arm in ("baseline", "candidate")]
        s = {"results": rows, "synthetic": False, "attempts": 4, "scheduled": 4}
        self.assertEqual(len(require_cells(m, s, 2)), 4)
        for bad in (dict(s, synthetic=True), dict(s, attempts=3),
                    dict(s, results=rows[:-1]), dict(s, results=[*rows[:-1], rows[0]])):
            with self.assertRaises(ValueError):
                require_cells(m, bad, 2)

    def test_dialogue_requires_both_documented_gaps(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "figure10"
            for ext in (".png", ".svg"):
                path.with_suffix(ext).touch()
            gaps = [
                dict(case=DIALOGUE, metric="accepted_per_verification", arm=arm, reason="Output parity failed")
                for arm in ("llama-mtp", "lwie-mtp")
            ]
            cover = path.with_suffix(".missing.json")
            write(cover, dict(status="observed", synthetic=False, gaps=gaps))
            self.assertIn(".png", format_panel(root, "figure10", "MTP", "Test", [{}], dialogue=True))
            with self.assertRaisesRegex(ValueError, "observed chart"):
                format_panel(root, "figure10", "MTP", "Test", [{}])
            write(cover, dict(status="observed", synthetic=False, gaps=gaps[:1]))
            with self.assertRaisesRegex(ValueError, "observed chart"):
                format_panel(root, "figure10", "MTP", "Test", [{}], dialogue=True)

    def test_dialogue_row_preserves_attempt_without_publishing_a_metric(self):
        source = dict(experiment="m5-omnicoder-v2-short", run="r", pair="p", trial="t")
        row = dict(engine="lwie-mtp", visit="first", diagnostic_runs=[source],
                   presentation="parity-diagnostic", decision="rejected",
                   runs=[], controls=[], stats={}, gaps={"generation_tps": "Output parity failed"})
        divergence = dict(unit="token", lane=0, index=770, expected=[0]*4+[49813], actual=[0]*4+[29262])
        runs = {"r": dict(experiment="m5-omnicoder-v2-short", case=DIALOGUE,
                          engine="lwie-mtp", visit="first", pair="p", trial="t",
                          status="mismatch", mismatch=divergence)}
        check_dialogue(row, runs)
        with self.assertRaisesRegex(ValueError, "diagnostic evidence"):
            check_dialogue(dict(row, stats={"generation_tps": {"n": 1}}), runs)
        with self.assertRaisesRegex(ValueError, "Original dialogue attempt"):
            check_dialogue(dict(row, visit="reset"), runs)
        divergence["index"] = 771
        with self.assertRaisesRegex(ValueError, "dialogue divergence"):
            check_dialogue(row, runs)

    def test_dialogue_margins_require_matching_replay_and_identical_score_bits(self):
        visits = ("first", "reset")
        divergence = dict(index=770, expected=[0]*4+[49813], actual=[0]*4+[29262])
        receipt = dict(comparisons=[
            dict(visit=visit, actual_tokens=1024, against_scored_mtp_tokens=None,
                 against_scored_mtp_bytes=None, against_reference_tokens=divergence,
                 against_reference_bytes={"index": 3258})
            for visit in visits
        ])
        probe = dict(ids=[49813,29262], index=770, position=10770, selected_is_pair_max=True)
        stock = [dict(probe, visit=visit, selected=49813, score_bits=[1, 0],
                      scores=[1.0, 0.0], stock_id_minus_lwie_id=1.0) for visit in visits]
        lwie = [dict(probe, visit=visit, selected=29262, score_bits=[0, 2],
                     scores=[0.0, 2.0], stock_id_minus_lwie_id=-2.0) for visit in visits]
        replay = dict(experiment=CHILD, scope="unscored", case_id=DIALOGUE, receipts=[receipt],
                      scores=[dict(stock=stock, lwie=lwie)])
        self.assertEqual(dialogue_margins(replay), [1.0, 2.0])
        lwie[1]["score_bits"] = [0, 3]
        with self.assertRaisesRegex(ValueError, "Identical dialogue scores"):
            dialogue_margins(replay)

    def test_chart_points_must_match_observed_metrics_and_provenance(self):
        result = dict(
            visit="first", engine="lwie", reference="llama",
            gaps={}, decision="confirmed", presentation="observed",
            experiment_id="v2-short", manifest_sha256="child",
            stats={"generation_tps": {"n": 8, "median": 25, "ci95": [24, 26]}},
            runs=[dict(run=f"r{i}") for i in range(8)],
            controls=[dict(run=f"c{i}") for i in range(8)],
        )
        point = dict(
            manifest_sha256="child", experiment="v2-short", visit="first", case_id="case",
            arm="lwie", metric="generation_tps", value="25", low="24", high="26", n="8",
            run_ids=" ".join(f"r{i}" for i in range(8)),
            reference_runs=" ".join(f"c{i}" for i in range(8)),
            capacity="51200", input_tokens="50000", output_tokens="1024",
            concurrency="2", decoding="greedy", mtp="False", revision="rev", build_sha256="binary",
        )
        series = dict(
            manifest_sha256="manifest", experiment="v2",
            cases={"case": dict(context_capacity=51200, input_tokens=50000, output_tokens=1024,
                                concurrency=2, decoding="greedy")},
            engines={"lwie": dict(mtp=False, commit="rev", binary={"sha256": "binary"})},
            results={("case", "lwie", "first"): result},
        )
        self.assertIs(verify_point(point, series, "first", False, ["generation_tps"]), result)
        for change in (
            dict(value="100"), dict(reference_runs="invented"), dict(mtp="True"),
            dict(build_sha256="earlier revision"), dict(visit="reset"), dict(concurrency="1"),
            dict(experiment="v2"), dict(manifest_sha256="manifest"), dict(n="1"),
        ):
            with self.assertRaises(ValueError):
                verify_point(dict(point, **change), series, "first", False, ["generation_tps"])
        result["stats"]["generation_tps"] = {"n": 1, "median": 25, "ci95": None}
        result["runs"], result["controls"] = result["runs"][:1], result["controls"][:1]
        point.update(n="1", run_ids="r0", reference_runs="c0")
        with self.assertRaisesRegex(ValueError, "Intervals require eight"):
            verify_point(point, series, "first", False, ["generation_tps"])
        point.update(low="", high="")
        self.assertIs(verify_point(point, series, "first", False, ["generation_tps"]), result)
        result["gaps"]["generation_tps"] = "Metric outside this measured scope"
        with self.assertRaises(ValueError):
            verify_point(point, series, "first", False, ["generation_tps"])

    def test_descriptive_timing_formats_only_available_intervals(self):
        stat = {"n": 1, "median": 100, "ci95": None}
        row = dict(presentation="observed", gaps={}, stats={"ttft_ns": stat})
        self.assertEqual(interval(observed_stat(row, "ttft_ns")), "100.00")
        stat.update(n=8, ci95=[90, 110])
        self.assertEqual(interval(observed_stat(row, "ttft_ns")), "100.00 [90.00, 110.00]")
        row["gaps"]["ttft_ns"] = "Unavailable"
        self.assertEqual(interval(observed_stat(row, "ttft_ns")), "—")

    def test_takeaways_use_first_visit_sample_counts_and_parallel_controls(self):
        series = {study: {"results": {}} for study in ("individual", "pair", "scale")}
        for study, case, n, rates in (
            ("individual", "code-10000-1024-x1", 8, (50, 60)),
            ("individual", "code-110000-1024-x1", 1, (20, 40)),
            ("pair", "code-50000-1024-x1", 1, (30, 50)),
            ("pair", "code-50000-1024-x2", 1, (45, 54)),
            ("scale", "code-10000-1024-x1", 1, (48, 64)),
            ("scale", "code-10000-1024-x8", 1, (96, 80)),
        ):
            for arm, rate in zip(("llama-mtp", "lwie-mtp"), rates, strict=True):
                stats = dict(total_ns={"n": n, "median": rate * 1e9},
                             generation_tps={"n": n, "median": rate})
                series[study]["results"][case, arm, "first"] = dict(
                    presentation="observed", gaps={}, stats=stats)
        text = "\n".join(takeaways(series))
        self.assertIn("50.000 s in llama.cpp and 60.000 s in LWIE", text)
        self.assertIn("30.000 to 45.000 tokens/s in llama.cpp and from 50.000 to 54.000", text)
        self.assertIn("(2.00×) and from 64.000 to 80.000 tokens/s in LWIE (1.25×)", text)
        self.assertIn("#conversation-parity-diagnostic", text)
        row = series["individual"]["results"]["code-10000-1024-x1", "llama-mtp", "first"]
        row["stats"]["generation_tps"]["n"] = 1
        with self.assertRaisesRegex(ValueError, "First-visit sample"):
            takeaways(series)


if __name__ == "__main__":
    unittest.main()
