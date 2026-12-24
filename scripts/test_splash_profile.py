import json
import tempfile
import unittest
from pathlib import Path
from splash_profile import INSERTIONS, dispatches, instrument, profile, rows, rows_line, split_cycle, trace

# Formats printed by dev/benchmarks/decode_profile.mm of Splash 1.9.1.
LOG = '''device Apple M5 Pro, 600 prompt tokens, 4 cycles per width, fp32 state
== prefill 60 rows: 90.00 ms fused ==
B1 decode cycle output digest 0123456789abcdef
B1 decode cycle step: 8 rows at lane cap 8 (expected 0.000, cost 0.00 ms), verified 6, retained 2, wall 40.00 ms, gpu 39.00 ms, k 0.0000, floor 0.1000
B1 decode cycle step: 8 rows at lane cap 8 (expected 0.000, cost 0.00 ms), verified 7, retained 3, wall 25.00 ms, gpu 24.00 ms, k 0.0000, floor 0.1000
B1 decode cycle step: 8 rows at lane cap 8 (expected 0.000, cost 0.00 ms), verified 5, retained 2, wall 25.00 ms, gpu 24.00 ms, k 0.0000, floor 0.1000

B1 decode cycle: fused gpu ms in order: 39.00 24.00 24.00
B1 decode cycle: mean fused gpu 29.000 ms

B1 decode cycle: median fused gpu 24.00 ms, wall 25.00 ms, 1 command(s) per cycle, 2.33 tokens per cycle, 12.86 wall ms per token

== B1 decode cycle: 24.00 ms fused, 30.00 ms as 1200 separate dispatches ==
pipeline                                         count     gpu_ms  share
moe_expert_gguf_m8_gate_up_mixed                  80.0     12.000  40.0%
gguf_decode_sg_fused_n128                        200.0     18.000  60.0%

== B1 decode cycle fused census: 2 cycles of 1200 dispatches; the cycle 24.00 ms fused, 21.00 ms as a captured cycle (20.50-21.50), 22.00 ms as each pipeline alone ==
routed experts a visit, cycle by cycle, distinct and by their routes 1/2-4/5-8/9-16/17+:
  40 visits of 6 rows, 8 a row: 30.00 (20.00/9.00/1.00/0.00/0.00)
  40 visits of 6 rows, 8 a row: 32.00 (22.00/9.00/1.00/0.00/0.00)
pipeline                                      count   fused_us  fused_ms  least_ms   most_ms replayed_us   ratio
moe_expert_gguf_m8_gate_up_mixed ~                80     100.00     8.000     7.900     8.100      150.00    1.50
gguf_decode_sg_fused_n128                       200      70.00    14.000    13.900    14.100
experts B1: 6614 of 10240 resident in 11175 MiB; per cycle 40.0 block loads, 1200.0 routed, 24.0 not resident, 6.0 prefetched, 9.0 read ahead, 41.00 MiB read; host step work mean 0.110 p50 0.050 p95 0.400 ms, pickup mean 0.024 ms, resume mean 0.126 ms over the run
'''


def command(tail=False):
    """Work to 100 us, a step taken up at 120 that returns at 200, work from 250 to 400.

    A pass runs beside the step from 100 to 180, and the GPU spins from 100 to 210."""
    buffers = [['work', 0, 100], ['beside', 100, 180], ['spin', 100, 210], ['work', 250, 400]]
    steps = [[120, 200, 0, 3]]
    if tail:
        buffers = [['work', -900, -500], *buffers]
        steps = [[120, 200, 1, 4]]
    return {'base': 1.0, 'tail': int(tail), 'buffers': buffers, 'steps': steps}


class SplashProfileTests(unittest.TestCase):
    def test_a_step_waits_only_where_the_gpu_has_no_work(self):
        for tail in (False, True):
            row = split_cycle(command(tail))
            self.assertAlmostEqual(row['cycle'], 0.4)
            self.assertAlmostEqual(row['gpu_work'], 0.33)
            self.assertAlmostEqual(row['step_pickup'] + row['step_work'] + row['step_resume'], 0.15)
            self.assertAlmostEqual(row['wait_pickup'], 0)
            self.assertAlmostEqual(row['wait_work'], 0.02)
            self.assertAlmostEqual(row['wait_resume'], 0.05)
            self.assertAlmostEqual(row['wait_other'], 0)
            self.assertAlmostEqual(row['tail'], 0.4 if tail else 0)

    def test_the_trace_keeps_decode_cycles_after_the_warm_ones(self):
        prefill = {'base': 0, 'tail': 0, 'buffers': [['work', 0, 9000]], 'steps': []}
        text = '\n'.join(map(json.dumps, [prefill, command(), command(True), command(True)]))
        report = trace(text, 1)
        self.assertEqual(report['cycles'], 2)
        self.assertAlmostEqual(report['without_work_share'], 0.07 / 0.4)
        self.assertAlmostEqual(report['step_time_overlapped'], 1 - 0.07 / 0.15)
        for text, skip in ((json.dumps(prefill), 0), (json.dumps(command()), 1)):
            with self.assertRaises(ValueError):
                trace(text, skip)

    def test_a_log_gives_cycles_store_routing_and_kernels(self):
        report = profile(LOG, 1)
        self.assertEqual(report['fused'], {'cycles': 2, 'skipped': 1, 'median_ms': 24, 'mean_ms': 24})
        self.assertAlmostEqual(report['steps']['tokens_per_second'], 100)
        self.assertEqual(report['steps']['verified_per_cycle'], 6)
        self.assertAlmostEqual(report['experts']['hit_rate'], 0.98)
        self.assertEqual(report['routing'], {'cycles': 2, 'rows': 6, 'distinct_per_layer': 31})
        self.assertEqual(report['attributed']['kernels']['gguf_decode_sg_fused_n128']['ms'], 18)
        kernels = report['census']['kernels']
        self.assertTrue(kernels['moe_expert_gguf_m8_gate_up_mixed']['indirect'])
        self.assertEqual(kernels['gguf_decode_sg_fused_n128']['ms'], 14)
        self.assertAlmostEqual(report['census']['host_steps_ms'], 3)
        self.assertAlmostEqual(report['census']['host_steps_after_skip_ms'], 24 - report['census']['captured_ms'])
        with self.assertRaises(ValueError):
            profile('device Apple M5 Pro')

    def test_the_cost_line_and_its_logs(self):
        line = rows_line([(1, 12.0), (2, 13.0), (4, 15.0)])
        self.assertAlmostEqual(line['fixed_ms'], 11)
        self.assertAlmostEqual(line['row_ms'], 1)
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / name for name in ('rows-8-1.log', 'rows-8-2.log', 'other.log')]
            for path in paths:
                path.write_text(LOG)
            report = rows(paths[:2], 1)['rows'][8]
            self.assertEqual(report['process_ms'], [24, 24])
            self.assertAlmostEqual(report['expert_gb'], 31 * 40 * 1_703_936 / 1e9)
            with self.assertRaises(ValueError):
                rows(paths, 1)

    def test_a_dispatch_list_splits_into_parts_and_families(self):
        cycle = ['rope_build_tables', 'draft_conv', 'draft_verify_rows', 'ngram_embedding_hash',
                 'rope_build_tree_tables_p32', 'hyper_connection_norm_h2048', 'gguf_float_few_bf16_bf16',
                 'hyper_connection_mix', 'copy_rows_bf16', 'gguf_decode_sg_fused_n128', 'gdn_decode', 'gguf_float_bf16',
                 'moe_route_select_f32', 'moe_group_routes_verified', 'moe_expert_load', 'moe_expert_gguf_m8_down',
                 'moe_combine', 'gguf_decode_sg_n128', 'decode_accept_tree']
        text = ''.join(f'{i} {name} 10.00\n' for i, name in enumerate(cycle * 2))
        report = dispatches(text, 2)
        self.assertEqual(report['dispatches'], 19)
        self.assertEqual(report['parts']['draft']['dispatches'], 3)
        self.assertEqual(report['parts']['head, selection and commit']['dispatches'], 2)
        self.assertAlmostEqual(report['trunk']['hyper-connections']['ms'], 0.03)
        self.assertEqual(report['trunk']['expert routing']['dispatches'], 3)
        self.assertFalse([name for name in report['trunk'] if name.startswith('unclassified')])
        plain = ''.join(f'{i} {name} 10.00\n' for i, name in enumerate(cycle[3:] * 2))
        self.assertNotIn('draft', dispatches(plain, 2)['parts'])
        with self.assertRaises(ValueError):
            dispatches(text, 3)

    def test_the_trace_goes_in_once_and_only_where_it_fits(self):
        source = '\n'.join('        ' + anchor for anchor, _ in INSERTIONS)
        changed = instrument(source)
        self.assertEqual(changed.count('#ifdef'), changed.count('#endif'))
        self.assertLess(changed.index('LWIE_BUFFER_TRACE'), changed.index('finish(timing'))
        for text in (changed, '', source * 2):
            with self.assertRaises(ValueError):
                instrument(text)


if __name__ == '__main__':
    unittest.main()
