import unittest
from stage_profile import PRODUCTS, decode, families, packed_bytes, prompt


def step(stages=None, busy=30.0):
    lines = [f'prefill_stage block=0 width=0 stage={n} gpu_ms={ms:.3f} buffers={b}'
             for n, (ms, b) in (stages or {}).items()]
    buffers = sum(b for _, b in stages.values()) if stages else 1
    return '\n'.join([*lines, f'prefill_profile buffers={buffers} encode_ms=1.000 gpu_busy_ms={busy:.3f} '
                              'gaps_ms=0.500 wall_ms=33.000']) + '\n'


def stages(boundary=0.0):
    """A step whose products read 250 GB/s and whose attention takes 3 ms."""
    rows = {name: (packed_bytes(name) / 250e6 + boundary * buffers, buffers)
            for name, (_, buffers) in PRODUCTS.items()}
    rows['attention'] = 3 + boundary * 8, 8
    return rows


def total(rows):
    return sum(ms for ms, _ in rows.values())


def family_log(**rates):
    return '\n'.join(f'SPEC_TIME pass=Base scope=Some({n}) n=1 median_ms=2.000 min_ms=1.990 max_ms=2.010 '
                     f'ratio_total=NaN tfma_s=0.1 weight_gb_s={r}' for n, r in rates.items())


class StageProfileTests(unittest.TestCase):
    def test_products_cover_the_trunk_of_the_baseline(self):
        self.assertEqual(sum(map(packed_bytes, PRODUCTS)), 6_918_504_448 * 34 // 32)

    def test_boundary_cost_is_removed_from_rates_and_shares(self):
        plain, split = total(stages()), stages(boundary=0.02)
        report = decode((step(busy=plain) + step(split, total(split))) * 3)
        self.assertEqual(report['steps'], [3, 3])
        self.assertAlmostEqual(report['boundary_us'], 20, delta=0.1)
        for name in PRODUCTS:
            # The gates take 28 us in all, and the log rounds to 1 us.
            self.assertAlmostEqual(report['stages'][name]['gb_s'], 250, delta=12 if name == 'multiply_64x4096' else 2)
        self.assertAlmostEqual(report['attention_share'], 3 / plain, places=3)

    def test_a_changed_dispatch_or_mode_is_refused(self):
        changed = stages()
        changed['multiply_8192x4096'] = (1.0, 24)
        for log in ['', step(), step(stages()), step() + step(changed), step() + step(stages()).split('prefill_profile')[0]]:
            with self.assertRaises(ValueError):
                decode(log)

    def test_prompt_shares_group_the_stages(self):
        rows = {'stage_weights_12288x4096': (2, 1), 'stage_inputs_12288x4096': (1, 1), 'multiply_12288x4096': (4, 2),
                'up_activate_12288x4096': (1, 1), 'attention': (1, 1), 'attentionprepare': (0.5, 1), 'norm': (0.5, 1)}
        coarse, split = prompt(step() + step(rows, 10))
        self.assertIsNone(coarse['shares'])
        for kind, share in {'weight staging': .2, 'input staging': .1, 'products': .5, 'attention': .15, 'other': .05}.items():
            self.assertAlmostEqual(split['shares'][kind], share)

    def test_family_verdicts(self):
        def verdict(recurrent, attention, forward=260):
            log = family_log(GateUp=forward, Down=forward, Recurrent=recurrent, Attention=attention)
            return families(log)['splash_07']
        self.assertEqual(verdict(250, 255), 'close')
        self.assertEqual(verdict(220, 255), 'open')
        self.assertEqual(verdict(240, 255), 'undecided')
        # Equal rates leave the layout nothing to recover, whatever their level.
        self.assertEqual(verdict(220, 221, forward=225), 'close')
        with self.assertRaises(ValueError):
            families(family_log(GateUp=250))


if __name__ == '__main__':
    unittest.main()
