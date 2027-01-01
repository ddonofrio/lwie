"""Issue 144: the worth of the model's own block at temperature 0 over seven replies, at three context lengths.

    own_block.py join OUT/texts OUT/lattice OUT/record TEXTS LATTICE [TEXTS LATTICE]...   folders of some replies, made one
    own_block.py costs COSTS.json OUT            cycles after short prompts, 32,000 and 97,000 tokens
    own_block.py weights SCORED FOLDER           the weights fitted on the sampled replies, and both arms of the loop
    own_block.py report FOLDER                   what each form leaves of a cycle, with FOLDER/FORM/LENGTH.jsonl

The run of the block is measured (../qwen4-own-block, 28 December, temperature 0), and so is the time that a pass
takes more after a long prompt (../qwen4-long-context/passes.tsv). The cycles are modeled, and the price of a slot is
an estimate. The replies follow short prompts at every length: only the cycles get longer.
"""
import json, shutil, sys
from pathlib import Path
import numpy as np

# Milliseconds that a pass of 1 and of 8 rows takes more than at 1,000 tokens. Other sizes lie on that line.
LONGER = {'short': (0.0, 0.0), '32k': (0.40, 3.07), '97k': (1.06, 8.04)}
ROWS, RUN = (1, 2, 3, 5), (0.333, 0.376, 0.412, 0.442)  # Shared with the draft from its first step
HOST = 0.04                                             # Scoring the candidates, assumed
SLOT, EXPERT, DENSE = 1.703936, 2.16, 40.2              # MB: a slot of the store, an expert and the dense part
CHEAP, DEAR = 0.0004, 0.00075                           # Milliseconds a cycle for each slot taken
LOOP = {'draft': 'incoai', 'rows': 'sized', 'lookup': 3}


def join(texts, lattice, record, *folders):
    outs = [Path(out) for out in (texts, lattice, record)]
    for out in outs:
        out.mkdir(parents=True)
    listed, found = [], []
    for own, scores in zip(map(Path, folders[::2]), map(Path, folders[1::2])):
        listed += json.loads((own / 'texts.json').read_text())
        index = json.loads((scores / 'lattices.json').read_text())
        found += index['texts']
        for folder, out in ((own, outs[0]), (scores, outs[1])):
            for path in folder.iterdir():
                if path.name not in ('texts.json', 'lattices.json', 'sequences.txt'):
                    shutil.copy(path, out / path.name)
    outs[2].rmdir()
    (outs[0] / 'texts.json').write_text(json.dumps(listed))
    (outs[1] / 'lattices.json').write_text(json.dumps({**index, 'texts': found}))


def costs(table, out):
    table = json.loads(Path(table).read_text())
    for name, (one, eight) in LONGER.items():
        passes = {rows: time + one + (eight - one) * (int(rows) - 1) / 7 for rows, time in table['pass'].items()}
        (Path(out) / f'costs-{name}.json').write_text(json.dumps({**table, 'pass': passes}))


def weights(scored, folder):
    for form in Path(folder).iterdir():
        arms = json.loads((Path(scored) / form.name / 'arms.json').read_text())
        product = arms[1]['product']
        (form / 'arms-loop.json').write_text(json.dumps([{'name': 'alone', **LOOP}, {'name': 'joined', 'product': product, **LOOP}]))


def left(alone, joined, thin):
    """Break-even of a cycle, the measured run, and the tokens of a cycle."""
    (t0, ms0, _), (t1, ms1, cycles) = alone, joined
    tokens = t1 / cycles
    run = RUN[0] if thin else np.interp(tokens, ROWS, RUN)
    return (ms0 / t0 - ms1 / t1) * tokens, run + HOST, ms0 / t0 * tokens


def report(folder):
    random = np.random.default_rng(1)
    print('length\tform\tslots\tcycle ms\tbreak-even ms\trun ms\tleft, dear slots\tleft, cheap slots\t95% low, dear\t95% high, cheap\tbreak-even by text')
    for form in sorted(Path(folder).iterdir()):
        name = form.name
        held = 0 if name.endswith('experts-0') else next((int(word) for before, word in zip(name.split('-'), name.split('-')[1:]) if before == 'present'), 256)
        slots = (held * (SLOT if 'coarse' in name else EXPERT) + DENSE) / SLOT
        for length in LONGER:
            arms = {}
            for line in (form / f'{length}.jsonl').open():
                row = json.loads(line)
                arms.setdefault(row['arm']['name'], {})[row['text']] = np.array(row['blocks'])
            texts = list(arms['alone'])
            sums = np.array([[arms[arm][text].sum(0) for text in texts] for arm in ('alone', 'joined')])
            even, run, cycle = left(*sums.sum(1), 'thin' in name)
            drawn = []
            for _ in range(2000):
                pick = random.integers(len(texts), size=len(texts))
                both = np.zeros((2, 3))
                for text in pick:
                    a, j = arms['alone'][texts[text]], arms['joined'][texts[text]]
                    runs = random.integers(len(a), size=len(a))
                    both += a[runs].sum(0), j[runs].sum(0)
                one = left(*both, 'thin' in name)
                drawn.append(one[0] - one[1])
            low, high = np.percentile(drawn, [2.5, 97.5])
            print(length, name, f'{slots:.0f}', *(f'{value:.2f}' for value in (
                cycle, even, run, even - run - slots * DEAR, even - run - slots * CHEAP, low - slots * DEAR, high - slots * CHEAP)),
                ' '.join(f'{text}:{left(*sums[:, at], "thin" in name)[0]:+.2f}' for at, text in enumerate(texts)), sep='\t')


if __name__ == '__main__':
    {'join': join, 'costs': costs, 'weights': weights, 'report': report}[sys.argv[1]](*sys.argv[2:])
