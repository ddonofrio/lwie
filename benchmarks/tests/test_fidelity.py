import contextlib
import io
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

import fidelity

VOCABULARY = 32
# Stands in for Splash's tool with its file contract: the row that predicts an
# ID depends only on that ID's index, and a prefill row carries a small offset.
TOOL = '''#!{python}
import sys
import numpy as np
tokens = np.fromfile(sys.argv[3], dtype='<u4')
options = sys.argv[5:]
pairs = list(zip(options[::2], options[1::2]))
assert ('--kv-format', 'int8') in pairs and ('--activations', 'bf16') in pairs
for option, value in pairs:
    if option != '--window':
        continue
    end, rows = map(int, value.split(':'))
    assert rows % 8 == 0 and rows < end < len(tokens)
    out = np.zeros((rows + 1, {vocabulary}), dtype='<f4')
    for row, index in enumerate(range(end - rows, end + 1)):
        out[row, tokens[index]] = 5
        out[row, 0] = index / 1000
    out[0, 1] = 0.25
    out.tofile(sys.argv[4] + '-%d.f32' % end)
    if ('--captures', 'yes') in pairs:
        np.arange((end - rows) * 6, dtype='<f4').tofile(sys.argv[4] + '-%d.captures.f32' % end)
print('ran')
'''


def write_dump(root, name, tokens, prefixes, rows):
    directory = root / name
    directory.mkdir(parents=True)
    (directory / 'sequences.txt').write_text(' '.join(map(str, tokens)) + '\n')
    (directory / 'records.txt').write_text(''.join(f'0 {prefix}\n' for prefix in prefixes))
    np.asarray(rows, dtype='<f4').tofile(directory / 'logits.f32')


class PlanTest(unittest.TestCase):
    def test_windows_predict_every_reply_id_once_after_the_join(self):
        for reply in range(9, 60):
            for rows in (8, 16, 64):
                windows, lead = fidelity.plan(20 + reply, 20, rows)
                ids = []
                for index, (first, end) in enumerate(windows):
                    self.assertEqual((end - first) % 8, 0)
                    ids += list(range(first, end + 1))[1 if index else lead:]
                self.assertEqual(ids, list(range(20, 20 + reply)))

    def test_refuses_rows_the_tool_cannot_verify(self):
        for rows in (0, 12):
            with self.assertRaises(ValueError):
                fidelity.plan(100, 20, rows)
        with self.assertRaises(ValueError):
            fidelity.plan(21, 20, 8)


class TextTest(unittest.TestCase):
    VISIT = {'name': 'a', 'kind': 'code', 'messages': [{'role': 'user', 'content': 'hi'}], 'reasoning': 'think',
             'content': '', 'finish_reason': 'length', 'prompt_tokens': 3, 'completion_tokens': 5}

    def prepare(self, visits, out):
        return fidelity.prepare(visits, lambda messages: '<' + messages[0]['content'],
                                lambda text: [ord(c) for c in text], out)

    def test_reply_text_restores_the_tags_the_server_removes(self):
        self.assertEqual(fidelity.reply_text(self.VISIT), 'think')
        self.assertEqual(fidelity.reply_text({**self.VISIT, 'content': 'x'}), 'think</think>x')
        self.assertEqual(fidelity.reply_text({**self.VISIT, 'content': 'x', 'finish_reason': 'stop'}),
                         'think</think>x<|im_end|>')

    def test_writes_little_endian_ids_after_the_prompt(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / 'texts'
            index = self.prepare([self.VISIT], out)
            self.assertEqual((out / 'a.u32').read_bytes(), '<hithink'.encode('utf-32-le'))
            self.assertEqual((out / 'sequences.txt').read_text(), '60 104 105 116 104 105 110 107\n')
            self.assertEqual((index[0]['prompt'], index[0]['reply'], index[0]['emitted']), (3, 5, 5))

    def test_refuses_a_prompt_that_splash_counted_differently(self):
        with tempfile.TemporaryDirectory() as root, self.assertRaisesRegex(ValueError, 'prompt tokens'):
            self.prepare([{**self.VISIT, 'prompt_tokens': 4}], Path(root) / 'texts')

    def test_refuses_repeated_and_unsafe_names(self):
        for visits in ([self.VISIT, self.VISIT], [{**self.VISIT, 'name': '../a'}], [{**self.VISIT, 'kind': 'poem'}]):
            with tempfile.TemporaryDirectory() as root, self.assertRaises(ValueError):
                self.prepare(visits, Path(root) / 'texts')


class CaptureTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.tool = self.root / 'teacher-logits'
        self.tool.write_text(TOOL.format(python=sys.executable, vocabulary=VOCABULARY))
        self.tool.chmod(0o755)
        texts = self.root / 'texts'
        texts.mkdir()
        self.tokens = np.array([2 + i % 20 for i in range(70)], dtype='<u4')
        self.tokens.tofile(texts / 'a.u32')
        self.index = [{'name': 'a', 'kind': 'code', 'prompt': 12, 'reply': 58, 'emitted': 58,
                       'sha256': fidelity.digest(texts / 'a.u32')}]
        (texts / 'texts.json').write_text(json.dumps(self.index))

    def run_capture(self, out, *extra):
        with contextlib.redirect_stdout(io.StringIO()):
            return fidelity.main(['capture', str(self.root / 'texts'), str(self.root / out), '--binary', str(self.tool),
                                  '--metallib', 'lib', '--model-root', 'model', '--vocabulary', str(VOCABULARY),
                                  '--reserve', '0', *extra])

    def test_joins_windows_into_the_layout_of_logit_compare(self):
        self.run_capture('out', '--window-rows', '16', '--captures')
        out = self.root / 'out' / 'a'
        (tokens,), rows, logits = fidelity.read_dump(out)
        self.assertEqual(tokens, self.tokens.tolist())
        self.assertEqual(list(rows), [(0, prefix) for prefix in range(12, 70)])
        for (_, prefix), row in rows.items():
            self.assertEqual(int(np.argmax(logits[row])), tokens[prefix])
            self.assertAlmostEqual(float(logits[row][0]), prefix / 1000, places=6)
        record = json.loads((out / 'capture.json').read_text())
        self.assertEqual(len(record['joins']), 3)
        self.assertGreater(record['joins'][0]['kl'], 0)
        self.assertEqual((record['captures']['positions'], record['captures']['width']), (60, 6))
        self.assertEqual({path.name for path in out.iterdir()},
                         {'logits.f32', 'captures.f32', 'records.txt', 'sequences.txt', 'capture.json',
                          'teacher-logits.log'})

    def test_window_size_leaves_the_positions_unchanged(self):
        self.run_capture('small', '--window-rows', '8')
        self.run_capture('large', '--window-rows', '256')
        report = fidelity.compare(self.root / 'large', self.root / 'small', positions=0)
        self.assertEqual(report['overall']['positions'], 58)
        self.assertEqual(report['overall']['same_top'], 1)

    def test_refuses_a_disk_without_room_before_running(self):
        with self.assertRaisesRegex(RuntimeError, 'GB free'):
            self.run_capture('out', '--reserve', '1e9')
        self.assertFalse((self.root / 'out' / 'a').exists())

    def test_refuses_captures_of_a_long_text_before_running(self):
        self.index[0]['reply'] = 2046
        (self.root / 'texts' / 'texts.json').write_text(json.dumps(self.index))
        with self.assertRaisesRegex(ValueError, 'at most 2057 tokens'):
            self.run_capture('out', '--captures')
        self.assertFalse((self.root / 'out').exists())

    def test_disk_check_counts_the_hidden_rows(self):
        usage = shutil.disk_usage(self.root)._replace(free=10 * 10**6)
        with mock.patch('shutil.disk_usage', return_value=usage):
            self.run_capture('plain')
            with self.assertRaisesRegex(RuntimeError, 'GB free'):
                self.run_capture('captured', '--captures')

    def test_reports_a_failed_tool_and_a_changed_text(self):
        self.tool.write_text(f'#!{sys.executable}\nraise SystemExit("broken")\n')
        with self.assertRaisesRegex(RuntimeError, 'teacher-logits failed'):
            self.run_capture('out')
        self.assertIn('broken', (self.root / 'out' / 'a' / 'teacher-logits.log').read_text())
        (self.root / 'texts' / 'a.u32').write_bytes(b'\0' * 280)
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.run_capture('other')


class ScoreTest(unittest.TestCase):
    def test_distribution_follows_the_launch_sampler(self):
        # Shares 0.6, 0.3, 0.06, 0.04: the third token passes 0.95.
        kept = fidelity.distribution(np.log(np.array([0.04, 0.6, 0.06, 0.3], dtype='<f4')))
        self.assertEqual(list(kept), [1, 3, 2])
        self.assertAlmostEqual(kept[1], 0.6 / 0.96, places=6)
        # Thirty equal tokens: the lowest twenty IDs, and 19 of 20 is not past 0.95.
        kept = fidelity.distribution(np.zeros(30, dtype='<f4'))
        self.assertEqual(list(kept), list(range(20)))

    def test_top_k_applies_before_top_p(self):
        row = np.zeros(1000, dtype='<f4')
        row[500] = 3
        kept = fidelity.distribution(row)
        self.assertEqual(next(iter(kept)), 500)
        # 20.09 of 39.09 for the first token, then ones until the mass passes 37.13.
        self.assertEqual(len(kept), 19)
        self.assertAlmostEqual(kept[500], math.exp(3) / (math.exp(3) + 18), places=6)

    def test_overlap_and_divergence_of_two_known_rows(self):
        a = np.log(np.array([0.5, 0.5], dtype='<f4'))
        b = np.log(np.array([0.25, 0.75], dtype='<f4'))
        result = fidelity.score(a, b)
        self.assertAlmostEqual(result['overlap'], 0.75, places=6)
        self.assertAlmostEqual(result['kl'], 0.5 * math.log(2) + 0.5 * math.log(2 / 3), places=6)
        self.assertFalse(result['same_top'])

    def test_padding_and_missing_support(self):
        a = np.array([1, 0, -np.inf], dtype='<f4')
        self.assertAlmostEqual(fidelity.score(a, a)['kl'], 0)
        self.assertEqual(fidelity.score(np.zeros(3, dtype='<f4'), a)['kl'], math.inf)
        with self.assertRaises(ValueError):
            fidelity.score(a, np.array([np.nan, 0, 0], dtype='<f4'))


class CompareTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.tokens = [1] * 101
        reference = self.root / 'reference'
        for name in ('c', 'p'):
            write_dump(reference, name, self.tokens, range(1, 101), self.rows())
        (reference / 'texts.json').write_text(json.dumps([{'name': 'c', 'kind': 'code'}, {'name': 'p', 'kind': 'prose'}]))

    @staticmethod
    def rows(different=0, value=(0, 4)):
        """100 rows sure of token 1, of which the first `different` hold `value`."""
        rows = np.tile(np.array([0, 4], dtype='<f4'), (100, 1))
        rows[:different] = value
        return rows

    def compare(self, code, prose, positions=200):
        for name, rows in (('c', code), ('p', prose)):
            write_dump(self.root / 'candidate', name, self.tokens, range(1, 101), rows)
        return fidelity.compare(self.root / 'reference', self.root / 'candidate', positions)

    def test_an_equal_dump_passes(self):
        report = self.compare(self.rows(), self.rows())
        self.assertTrue(report['passes'])
        self.assertEqual(report['overall']['overlap'], 1)
        self.assertEqual(report['overall']['reference_top_is_next'], 1)

    def test_98_percent_passes_and_one_position_less_fails(self):
        flipped = (4, 0)
        self.assertTrue(self.compare(self.rows(4, flipped), self.rows())['passes'])
        report = fidelity.compare(self.root / 'reference', self.root / 'candidate', 200)
        self.assertEqual(report['texts']['c']['first_different_top'], 1)
        self.assertIsNone(report['texts']['p']['first_different_top'])

    def test_fails_when_both_counts_miss(self):
        self.assertFalse(self.compare(self.rows(5, (4, 0)), self.rows())['passes'])

    def test_either_count_is_enough(self):
        # Near ties that flip the first choice and leave the odds almost equal.
        for name in ('c', 'p'):
            np.tile(np.array([0, 0.01], dtype='<f4'), (100, 1)).tofile(self.root / 'reference' / name / 'logits.f32')
        near = np.tile(np.array([0.01, 0], dtype='<f4'), (100, 1))
        report = self.compare(near, near)
        self.assertEqual(report['overall']['same_top'], 0)
        self.assertGreater(report['overall']['overlap'], 0.98)
        self.assertTrue(report['passes'])

    def test_first_choice_alone_is_enough(self):
        for name in ('c', 'p'):
            np.tile(np.array([0, 1], dtype='<f4'), (100, 1)).tofile(self.root / 'reference' / name / 'logits.f32')
        report = self.compare(self.rows(100, (0, 2)), self.rows(100, (0, 2)))
        self.assertLess(report['overall']['overlap'], 0.98)
        self.assertTrue(report['passes'])

    def test_the_mark_is_relative_to_the_own_agreement(self):
        candidate = self.rows(5, (4, 0)), self.rows()
        self.assertFalse(self.compare(*candidate)['passes'])
        own = {'overall': {'same_top': 0.99, 'overlap': 1.0}}
        report = fidelity.compare(self.root / 'reference', self.root / 'candidate', 200, own)
        self.assertAlmostEqual(report['marks']['same_top'], 0.9702)
        self.assertEqual(report['overall']['same_top'], 0.975)
        self.assertTrue(report['passes'])
        for share in (0, 1.5):
            with self.assertRaises(ValueError):
                fidelity.marks({'overall': {'same_top': share, 'overlap': 1.0}})

    def test_command_reads_the_own_agreement(self):
        self.compare(self.rows(5, (4, 0)), self.rows())
        own = self.root / 'own.json'
        own.write_text(json.dumps({'overall': {'same_top': 0.99, 'overlap': 0.99}}))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(fidelity.main(['compare', str(self.root / 'reference'), str(self.root / 'candidate'),
                                            '--positions', '200', '--own', str(own)]), 0)

    def test_too_few_positions_never_pass(self):
        report = self.compare(self.rows(), self.rows(), positions=202)
        self.assertFalse(report['enough_positions'])
        self.assertFalse(report['passes'])

    def test_accepts_one_dump_that_holds_every_sequence(self):
        # Another engine may score more prefixes and order them its own way.
        reference = self.root / 'reference'
        (reference / 'p' / 'sequences.txt').write_text(' '.join(['1'] * 100 + ['0']) + '\n')
        whole = self.root / 'whole'
        whole.mkdir()
        (whole / 'sequences.txt').write_text(''.join((reference / name / 'sequences.txt').read_text() for name in 'pc'))
        (whole / 'records.txt').write_text(''.join(f'{s} {p}\n' for s in (1, 0) for p in range(100, 0, -1)))
        np.concatenate([self.rows(3, (4, 0))[::-1], self.rows()]).tofile(whole / 'logits.f32')
        report = fidelity.compare(reference, whole, 200)
        self.assertEqual(report['texts']['c']['same_top'], 0.97)
        self.assertEqual(report['texts']['c']['first_different_top'], 1)
        self.assertEqual(report['texts']['p']['same_top'], 1)

    def test_another_dump_can_take_the_place_of_the_reference_rows(self):
        reference, whole = self.root / 'reference', self.root / 'whole'
        self.compare(self.rows(5, (4, 0)), self.rows())
        # One text ends otherwise, so that the base has to find each by its tokens.
        for folder in (reference, self.root / 'candidate'):
            (folder / 'p' / 'sequences.txt').write_text(' '.join(['1'] * 100 + ['0']) + '\n')
        whole.mkdir()
        (whole / 'sequences.txt').write_text(''.join((reference / name / 'sequences.txt').read_text() for name in 'pc'))
        (whole / 'records.txt').write_text(''.join(f'{s} {p}\n' for s in (1, 0) for p in range(100, 0, -1)))
        np.concatenate([self.rows(4, (4, 0))[::-1], self.rows()]).tofile(whole / 'logits.f32')
        report = fidelity.compare(reference, self.root / 'candidate', 200, base=whole)
        self.assertEqual(report['texts']['c']['same_top'], 0.99)
        self.assertEqual(report['texts']['c']['first_different_top'], 5)
        self.assertEqual(report['texts']['p']['same_top'], 1)
        (whole / 'records.txt').write_text(''.join(f'{s} {p}\n' for s in (1, 0) for p in range(101, 1, -1)))
        with self.assertRaises(ValueError):
            fidelity.compare(reference, self.root / 'candidate', 200, base=whole)

    def test_lists_every_position_whose_first_choice_differs(self):
        self.compare(self.rows(2, (4, 1)), self.rows())
        out = self.root / 'differences.tsv'
        command = ['compare', str(self.root / 'reference'), str(self.root / 'candidate'), '--positions', '200',
                   '--differences', str(out)]
        with contextlib.redirect_stdout(io.StringIO()):
            fidelity.main(command)
            with self.assertRaises(FileExistsError):
                fidelity.main(command)
        lines = [line.split('\t') for line in out.read_text().splitlines()]
        self.assertEqual(lines[0], ['text', *fidelity.DIFFERENCE])
        self.assertEqual([[line[0], *map(float, line[1:])] for line in lines[1:]],
                         [['c', 1, 1, 0, 4, 0, 1, 4], ['c', 2, 1, 0, 4, 0, 1, 4]])

    def test_choices_have_the_likely_tokens_of_every_prefix(self):
        row = np.arange(30, dtype='<f4')
        row[3], row[5] = 50, 50
        write_dump(self.root / 'reference', 'wide', [1, 2, 3], [2, 1], [row, -row])
        (self.root / 'reference' / 'texts.json').write_text(
            json.dumps([{'name': 'c', 'kind': 'code'}, {'name': 'wide', 'kind': 'prose'}]))
        out = self.root / 'choices.txt'
        fidelity.main(['choices', str(self.root / 'reference'), str(out)])
        lines = [list(map(int, line.split())) for line in out.read_text().splitlines()]
        self.assertEqual(lines[0], [0, 1, 1, 0])
        self.assertEqual(len(lines), 102)
        self.assertEqual(lines[100][:6], [1, 1, 0, 1, 2, 4])
        self.assertEqual(lines[101][:6], [1, 2, 3, 5, 29, 28])
        self.assertEqual(len(lines[101]), 22)
        with self.assertRaises(FileExistsError):
            fidelity.main(['choices', str(self.root / 'reference'), str(out)])

    def test_refuses_other_tokens_and_missing_positions(self):
        write_dump(self.root / 'x', 'c', [2] * 101, range(1, 101), self.rows())
        with self.assertRaisesRegex(ValueError, 'no sequence'):
            fidelity.compare_text(self.root / 'reference' / 'c', self.root / 'x' / 'c')
        write_dump(self.root / 'y', 'c', self.tokens, range(1, 100), self.rows()[:99])
        with self.assertRaisesRegex(ValueError, '1 reference positions'):
            fidelity.compare_text(self.root / 'reference' / 'c', self.root / 'y' / 'c')

    def test_command_prints_json_and_returns_the_verdict(self):
        self.compare(self.rows(5, (4, 0)), self.rows())
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = fidelity.main(['compare', str(self.root / 'reference'), str(self.root / 'candidate'),
                                    '--positions', '200'])
        self.assertEqual(status, 1)
        self.assertEqual(json.loads(output.getvalue())['overall']['same_top'], 0.975)


if __name__ == '__main__':
    unittest.main()
