import json
import unittest

from cycle_profile import STAGES, by_rows, gaps, host, launch, read, report, split, stages


def cycle(**changes):
    """A cycle of 20 ms: the draft runs from 1 to 3 and the pass from 5 to 18 in two commands."""
    own = {
        'time': 20.0, 'rows': 4, 'kept': 2, 'missing': 3, 'waits': 1, 'lost': False, 'fetch': 0.5,
        'draft': [[1.0, 3.0]], 'pass': [[5.0, 10.0], [11.0, 18.0]], 'served': [[9.0, 10.75]],
        'host': [
            ['commit', 0.0, 0.25], ['learn', 0.25, 0.5], ['await draft', 0.5, 3.5], ['tree', 3.5, 4.0],
            ['encode', 4.0, 4.25], ['fetch', 4.25, 4.5], ['await pass', 4.5, 19.0], ['test', 19.0, 20.0],
        ],
    }
    return {**own, **changes}


def run(rows, fused, again, missing=0):
    way = lambda time: {'device': time, 'missing': missing, 'encode': 0.2}
    parts = {'Embedding': 0.01, 'Ngram': 0.1, 'Mixes': 2.0, 'RecurrentProducts': 3.0, 'Recurrent': 0.5, 'AttentionProducts': 1.0,
             'Attention': 0.25, 'Experts': float(rows), 'Head': 1.5}
    return {'rows': rows, 'fused': way(fused), 'again': way(again), 'apart': way(2 * fused), 'parts': parts}


def text(arm, cycles, replays):
    key = {'prompt': 0, 'visit': 0, 'arm': arm}
    lines = [{**key, 'timeline': cycles}, {**key, 'replays': replays}, {**key, 'arm': '1x4', 'timeline': []}]
    return '\n'.join(map(json.dumps, lines)) + '\n'


def replay(index, runs):
    return {'cycle': index, 'rows': 4, 'commit': 0.05, 'draft': 1.5, 'runs': runs}


class CycleProfile(unittest.TestCase):
    def test_every_gap_has_a_reason(self):
        idle, reasons = split(cycle())
        self.assertAlmostEqual(idle, 1.0 + 2.0 + 1.0 + 2.0)
        self.assertAlmostEqual(sum(reasons.values()), idle)
        expected = {
            'commit': 0.25, 'learn': 0.25, 'command start': 0.5 + 0.5, 'command end': 0.5 + 1.0, 'tree': 0.5, 'encode': 0.25,
            'fetch': 0.25, 'experts': 0.75, 'between commands': 0.25, 'test': 1.0,
        }
        self.assertEqual(set(reasons), set(expected))
        for name, time in expected.items():
            self.assertAlmostEqual(reasons[name], time, msg=name)

    def test_gaps_join_commands_that_overlap_the_edges(self):
        self.assertEqual(gaps([(0.0, 1.0), (2.0, 3.0)], 0.5, 2.5), [(1.0, 2.0)])
        self.assertEqual(gaps([], 0.0, 1.0), [(0.0, 1.0)])
        self.assertEqual(gaps([(2.0, 3.0)], 0.0, 1.0), [(0.0, 1.0)])

    def test_the_hosts_work_leaves_out_its_waits(self):
        self.assertEqual(host(cycle()), {'commit': 0.25, 'learn': 0.25, 'tree': 0.5, 'encode': 0.25, 'test': 1.0, 'fetch': 0.5, 'serve experts': 1.75})

    def test_the_wait_inside_a_pass_is_what_resident_experts_save(self):
        cycles = [cycle(time=99.0), cycle(), cycle()]
        # The device worked 12 ms in 13, and needs 11 with every expert in memory. The last replay missed one.
        found = launch([{'cycles': cycles, 'replays': [replay(1, [run(4, 10.9, 11.1)]), replay(2, [run(4, 9.0, 9.0, missing=1)])]}], skip=1)
        self.assertEqual((found['cycles'], found['replayed'], found['cycle']), (2, 1, 20.0))
        self.assertAlmostEqual(found['inside'], 1.0)
        self.assertAlmostEqual(found['without_work'], 7.0)
        self.assertAlmostEqual(found['share'], 7.0 / 20.0)

    def test_cycles_that_missed_nothing_are_the_control_of_the_wait(self):
        cycles = [cycle(rows=3), cycle(rows=4, missing=0, served=[]), cycle(rows=1, lost=True), cycle(rows=8)]
        replays = [replay(index, [run(4, time, time)]) for index, time in enumerate((9.0, 11.5, 1.0, 10.0))]
        found = by_rows([{'cycles': cycles, 'replays': replays}])
        self.assertEqual(found, {
            4: {'resident': 1, 'control': 0.5, 'missing': 1, 'wait': 3.0, 'served': 1.75},
            8: {'resident': 0, 'control': None, 'missing': 1, 'wait': 2.0, 'served': 1.75},
        })

    def test_a_cycle_that_ran_twice_counts_apart(self):
        found = launch([{'cycles': [cycle(), cycle(time=50.0, lost=True)], 'replays': []}], skip=0)
        self.assertEqual((found['cycles'], found['lost'], found['lost_mean'], found['cycle_mean']), (1, 1, 50.0, 20.0))
        with self.assertRaisesRegex(ValueError, 'cycles'):
            launch([{'cycles': [cycle(lost=True)], 'replays': []}], skip=0)

    def test_the_stages_have_medians_by_rows(self):
        runs = [[run(1, 8.0, 8.5), run(4, 11.0, 11.0)], [run(1, 9.0, 9.0), run(4, 12.0, 12.5)], [run(1, 1.0, 1.0, missing=2)]]
        found = stages([{'replays': [replay(index, own) for index, own in enumerate(runs)]}])
        self.assertEqual(list(found), [1, 4])
        self.assertEqual(found[1]['passes'], 2)
        self.assertAlmostEqual(found[1]['pass'], (8.25 + 9.0) / 2)
        self.assertEqual((found[4]['parts']['Experts'], found[4]['parts']['Draft'], found[4]['parts']['Commit']), (4.0, 1.5, 0.05))

    def test_a_new_part_needs_a_stage(self):
        own = run(1, 1.0, 1.0)
        own['parts']['Vision'] = 1.0
        with self.assertRaisesRegex(ValueError, 'Vision'):
            stages([{'replays': [replay(0, [own])]}])

    def test_the_report_reads_the_output_of_the_program(self):
        launched = text('1x4p', [cycle(), cycle()], [replay(1, [run(4, 11.0, 11.0)])])
        wide = text('1x4wp', [cycle(), cycle()], [replay(1, [run(1, 8.0, 8.0), run(8, 14.0, 14.0)])])
        found = report(read([launched, wide]), skip=1)
        self.assertIn('| 0, 1x4p | 1 | 0 |  | 20.00 | 4.0 | 2.00 | 3.0 | 7.00 | 7.00 | 35.0% |', found)
        # The sizes come from the wide reply. Splash's columns come last.
        self.assertIn('| Experts | 1.00 | 8.00 | 15.27 | 19.95 |', found)
        self.assertIn('| Draft | 1.50 | 1.50 |  | 1.77 |', found)
        self.assertIn('| 0, 1x4p | 4 | 0 |  | 1 | 1.00 | 1.75 |', found)
        # Without the draft and the commit.
        self.assertIn('| Its parts alone, together | 9.36 | 16.36 |  |  |', found)
        for stage in STAGES:
            self.assertIn(f'| {stage} |', found)

    def test_a_file_without_a_profile_is_an_error(self):
        with self.assertRaisesRegex(ValueError, 'profile'):
            read([json.dumps({'prompt': 0, 'visit': 0, 'arm': '1x4', 'timeline': []})])


if __name__ == '__main__':
    unittest.main()
