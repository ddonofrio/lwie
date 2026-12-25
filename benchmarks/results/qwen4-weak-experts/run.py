"""Score the Qwen4 reference when each block leaves out its weakest experts.

Usage: run.py REFERENCE_EXAMPLE MODEL EVIDENCE OUT ARM...

An ARM is `int8` (the control, which must come first) or a value of the example's `--leave-out`, such as
`best:6`. `best:6+scaled` also scales the weights that stay, and `best:6@3,17` leaves experts out only in those
blocks. A finished arm is skipped. The script is that of issue 142 with other arms.

Each position is compared with Splash's two captures and with the control. `surprise` is the mean of minus the
logarithm of the odds that the arm gives to the token that the text holds next, over the whole vocabulary.
The logits of the control stay in OUT/control, 4.1 GB, until they are deleted by hand.
"""
import json
import multiprocessing
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import fidelity

BLOCKS, USED = 40, 8
ROUTES = ('run-4', 'run-1')
FREE = 8e9


def score(job):
    """The figures of one part of a text's positions."""
    arm, others, part, parts = job
    (tokens,), rows, logits = fidelity.read_dump(arm)
    dumps = {name: fidelity.read_dump(folder) for name, folder in others.items()}
    result = []
    for (_, prefix), row in sorted(rows.items())[part::parts]:
        ours = np.array(logits[row])
        item = {'prefix': prefix, 'surprise': -float(fidelity.log_softmax(ours)[tokens[prefix]])}
        for name, (sequences, where, expected) in dumps.items():
            if sequences != [tokens]:
                raise ValueError(f'{name} holds another text than {arm}')
            item[name] = fidelity.score(np.array(expected[where[0, prefix]]), ours)
        result.append(item)
    return result


def summarize(items, control):
    """Figures over positions, and the difference from the control with its standard error, both in points."""
    count = len(items)
    result = {'positions': count, 'surprise': float(np.mean([item['surprise'] for item in items]))}
    for name in items[0].keys() - {'prefix', 'surprise'}:
        result[name] = {key: float(np.mean([item[name][key] for item in items])) for key in ('same_top', 'overlap', 'kl')}
    if control:
        def change(pick):
            values = np.array([float(pick(a)) - float(pick(b)) for a, b in zip(items, control)])
            return [float(values.mean()), float(values.std(ddof=1) / count ** .5)]
        result['change'] = {'surprise': change(lambda item: item['surprise'])}
        for name in ROUTES:
            for key in ('same_top', 'overlap'):
                mean, error = change(lambda item: item[name][key])
                result['change'][f'{name} {key}'] = [100 * mean, 100 * error]
    return result


def options(arm):
    """The options of the `reference` example for an arm."""
    rule, _, blocks = arm.partition('@')
    rule, _, scaled = rule.partition('+')
    if scaled not in ('', 'scaled'):
        raise SystemExit(f'Unknown arm {arm}')
    return ['--leave-out', rule] + ['--scaled', 'yes'] * bool(scaled) + ['--blocks', blocks] * bool(blocks)


def file_name(arm):
    return arm.replace(':', '-').replace('@', '-at-')


def left_out(folder, prompt):
    """How many experts of a row did not run and how many could, over the reply."""
    weights = np.fromfile(folder / 'expert-weights.f32', '<f4').reshape(-1, BLOCKS, USED)[prompt:]
    return np.array([np.count_nonzero(weights == 0), weights.size // USED])


def main():
    binary, model, evidence, out = (Path(path).resolve() for path in sys.argv[1:5])
    arms = sys.argv[5:]
    texts = json.loads((evidence / 'texts/texts.json').read_text())
    lines = (evidence / 'texts/sequences.txt').read_text().splitlines()
    out.mkdir(parents=True, exist_ok=True)
    workers = multiprocessing.cpu_count()
    with multiprocessing.Pool(workers) as pool:
        for arm in arms:
            finished = out / f"{file_name(arm)}.json"
            if finished.exists():
                continue
            if arm != 'int8' and not (out / 'int8.json').exists():
                raise SystemExit('Run the arm int8 first')
            positions, seconds, left = {}, 0, {}
            for text, line in zip(texts, lines, strict=True):
                name = text['name']
                if shutil.disk_usage(out).free < FREE:
                    raise SystemExit('Less than 8 GB of disk are free')
                folder = out / 'control' / name if arm == 'int8' else out / 'arm'
                shutil.rmtree(folder, ignore_errors=True)
                folder.parent.mkdir(exist_ok=True)
                sequence = out / f'{name}.txt'
                sequence.write_text(line + '\n')
                command = [binary, model, sequence, folder, '--shortest', str(text['prompt']),
                           '--key-values', 'int8']
                if arm != 'int8':
                    command += options(arm)
                start = time.time()
                subprocess.run(command, check=True)
                seconds += time.time() - start
                others = {route: evidence / route / name for route in ROUTES}
                if arm != 'int8':
                    others['control'] = out / 'control' / name
                parts = pool.map(score, [(folder, others, part, workers) for part in range(workers)])
                positions[name] = sorted((item for part in parts for item in part), key=lambda item: item['prefix'])
                left[name] = left_out(folder, text['prompt'])
                for used in ('residual.f32', *(f'block-{block}.f32' for block in (19, 23, 27, 31, 35))):
                    (folder / used).unlink(missing_ok=True)
                if arm != 'int8':
                    shutil.rmtree(folder)
            (out / f"{file_name(arm)}.positions.json").write_text(json.dumps(positions))
            control = json.loads((out / 'int8.positions.json').read_text()) if arm != 'int8' else None
            chosen = {'overall': texts, **{kind: [text for text in texts if text['kind'] == kind] for kind in fidelity.KINDS}}
            join = lambda source, chosen: [item for text in chosen for item in source[text['name']]]
            report = {'arm': arm, 'seconds': seconds,
                      **{kind: {'left_out': float(np.divide(*sum(left[text['name']] for text in some))),
                                **summarize(join(positions, some), control and join(control, some))}
                         for kind, some in chosen.items()}}
            finished.write_text(json.dumps(report, indent=2) + '\n')
            total = report['overall']
            print(arm, f"{seconds:.0f} s", f"{total['left_out']:.2f} left out", *(f"{route} {100 * total[route]['same_top']:.2f} {100 * total[route]['overlap']:.2f}"
                                             for route in ROUTES),
                  f"surprise {total['surprise']:.4f}", json.dumps(total.get('change')), sep='\t', flush=True)


if __name__ == '__main__':
    main()
