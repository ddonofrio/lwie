import json
import unittest
from splash_store import EDITS, compare, patch, read_run
from test_splash_profile import LOG, command


def trace(*extra):
    """One decode cycle for each value, whose last work ends that many microseconds later."""
    cycles = []
    for late in extra:
        cycle = command()
        cycle['buffers'][-1] = ['work', 250 + late, 400 + late]
        cycles.append(json.dumps(cycle))
    return '\n'.join(cycles)


class SplashStoreTests(unittest.TestCase):
    def test_the_threshold_goes_in_once(self):
        source = 'void f() {\n'.join(anchor for anchor, _ in EDITS)
        patched = patch(source)
        self.assertLess(patched.index('lead < lwieLeast'), patched.index('experts.push_back(expert);'))
        for text in (patched, source * 2, ''):
            with self.assertRaises(ValueError):
                patch(text)

    def test_runs_of_the_same_text_compare_by_cycle(self):
        control = read_run(LOG, trace(0, 0, 0), 0)
        slower = read_run(LOG, trace(10, 10, 100), 0)
        other = {**slower, 'digest': 'f' * 16}
        report = compare({('code', 'splash', 1): control, ('code', 'none', 1): slower, ('code', 'large', 1): other},
                         'splash')['code']
        got = report['none'][0]['against_control']
        self.assertTrue(got['same_text'])
        self.assertAlmostEqual(got['cycle'], 0.04)
        self.assertAlmostEqual(got['waiting'], 0.04)
        self.assertAlmostEqual(got['cycle_median'], 0.01)
        self.assertFalse(report['large'][0]['against_control']['same_text'])
        self.assertNotIn('cycle_median', report['large'][0]['against_control'])
        self.assertEqual(report['none'][0]['missing'], 24.0)

    def test_the_first_host_step_is_the_tables(self):
        cycle = command()
        cycle['buffers'].append(['work', 500, 600])
        cycle['steps'].append([410, 450, 3, 4])
        run = read_run(LOG, json.dumps(cycle), 0)
        self.assertAlmostEqual(run['rows'][0]['table'], 0.07)
        self.assertAlmostEqual(run['rows'][0]['waiting'], 0.17)

    def test_an_arm_needs_a_trace_past_the_warm_cycles(self):
        with self.assertRaises(ValueError):
            read_run(LOG, trace(0), 1)
        with self.assertRaises(ValueError):
            read_run('', trace(0), 0)


if __name__ == '__main__':
    unittest.main()
