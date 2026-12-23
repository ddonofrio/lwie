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


def family_log(n=1, spread=0.01, **rates):
    name = 'Base' if n == 1 else f'Table({n})'
    half = spread  # On each side of a 2 ms median, so the range is `spread` of it.
    return ''.join(f'SPEC_TIME pass={name} scope={scope} n={n} median_ms={ms:.3f} min_ms={ms - half:.3f} '
                   f'max_ms={ms + half:.3f} ratio_total=NaN tfma_s=0.1 weight_gb_s={rate}\n'
                   for scope, ms, rate in [*((f'Some({k})', 2, v) for k, v in rates.items()), ('None', 10, 250)])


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

    def test_blocks_that_share_an_expansion_add_up(self):
        log = ('prefill_stage block=0 width=2048 stage=stage_weights_12288x4096 gpu_ms=1.000 buffers=1\n'
               'prefill_stage block=0 width=2048 stage=multiply_12288x4096 gpu_ms=5.000 buffers=1\n'
               'prefill_stage block=1 width=1024 stage=multiply_12288x4096 gpu_ms=4.000 buffers=1\n' + step(busy=10))
        shares = prompt(log)[0]['shares']
        self.assertAlmostEqual(shares['weight staging'], .1)
        self.assertAlmostEqual(shares['products'], .9)

    def test_a_family_behind_at_one_width_keeps_the_question_open(self):
        level = dict(GateUp=260, Down=250, Recurrent=255, Attention=250)
        log = family_log(**level) + family_log(n=4, **{**level, 'Recurrent': 208})
        report = families(log)
        self.assertEqual(report['widths'][1]['verdict'], 'nothing to recover')
        self.assertEqual(report['widths'][4]['behind'], ['Recurrent'])
        # 2 ms of 10 could fall by a fifth, and the attention family by 1/26.
        self.assertAlmostEqual(report['widths'][4]['recoverable_share'], 0.04 + 0.2 / 26)
        self.assertEqual(report['splash_07'], 'open')
        self.assertEqual(families(family_log(**level))['splash_07'], 'nothing to recover')

    def test_noise_never_closes_a_width(self):
        level = dict(GateUp=250, Down=250, Recurrent=250, Attention=250)
        self.assertEqual(families(family_log(spread=0.03, **level))['splash_07'], 'repeat')

    def test_a_missing_family_or_plain_step_is_refused(self):
        level = dict(GateUp=250, Down=250, Recurrent=250, Attention=250)
        for log in [family_log(GateUp=250), family_log(n=4, **level)]:
            with self.assertRaises(ValueError):
                families(log)


if __name__ == '__main__':
    unittest.main()
