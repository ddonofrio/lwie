"""Twelve further texts after 32,000 tokens, and the verdicts over them.

    python more.py texts EVIDENCE LONG.txt OUT [PROMPT NAME]
    python more.py report RESULTS

`texts` cuts them after PROMPT tokens, 32,000 by default, into the batches NAME-1 to
NAME-3, `more` by default.

EVIDENCE is the folder of issue 43's evidence. The scored tokens are replies of Splash
that the first run did not score: sampled ones, greedy ones, and earlier pieces of the
sessions of issue 49. The context before each is made of the other sessions.

`report` reads the batches that ended whole. The rule was written before the run, in
README.md. Its intervals draw the texts and then runs of 64 positions of each, and
always the same positions of the scores that they compare.
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
from score import COUNTS, PASS, RUN

PROMPT, SCORED, DRAWS = 32000, 1024, 10000
FORMS = {'with #182': ('base', 'chunks'), 'without #182': ('old_attention', 'chunks_old'),
         'with #182, state_rounded': ('state_rounded', 'chunks_rounded')}


def load(folder):
    texts = {}
    for text in json.loads((folder / 'texts.json').read_text()):
        data = (folder / f"{text['name']}.u32").read_bytes()
        assert hashlib.sha256(data).hexdigest() == text['sha256'], text['name']
        texts[text['name']] = (text['kind'], text['prompt'], np.frombuffer(data, dtype='<u4'))
    return texts


def texts(evidence, long, out, prompt=PROMPT, called='more'):
    prompt = int(prompt)
    evidence, out = Path(evidence), Path(out)
    sessions = {name: tokens for name, (_, _, tokens) in load(evidence / 'texts-issue-49').items()}
    # prose-2 repeats itself from its middle on.
    sessions['prose-2'] = sessions['prose-2'][:4024]
    filler = np.array(Path(long).read_text().split('\n', 1)[0].split(), dtype='<u4')
    batches = []
    for folder in ('TEXTS_L', 'texts'):
        batch = {}
        for name, (kind, start, tokens) in load(evidence / folder).items():
            assert len(tokens) >= start + SCORED, (folder, name, 'the reply is too short')
            batch[name] = (kind, None, tokens[:start + SCORED])
        batches.append(batch)
    # The first run scored the tokens from 8,000 on, and those of prose-2 from 3,000 on.
    batches.append({f'{name}-early': (name.split('-')[0], name, sessions[name][:end])
                    for name, end in (('code-1', 5000), ('code-2', 5000), ('prose-1', 5000), ('prose-2', 3000))})
    used = set()
    for number, batch in enumerate(batches, 1):
        folder, index, lines = out / f'{called}-{number}', [], []
        assert sorted(kind for kind, _, _ in batch.values()) == ['code', 'code', 'prose', 'prose'], batch.keys()
        folder.mkdir(parents=True)
        for turn, (name, (kind, own, end)) in enumerate(batch.items()):
            others = [session for session in sessions if session != own]
            others = others[turn % len(others):] + others[:turn % len(others)]
            context = np.concatenate([sessions[session] for session in others])
            room = prompt + SCORED - len(end)
            assert room >= 0, (name, 'is longer than its context')
            # Where the sessions do not fill the room, source code goes before them.
            context = np.concatenate([filler[:max(0, room - len(context))], context[:room]])
            tokens = np.concatenate([context, end]).astype('<u4')
            assert len(tokens) == prompt + SCORED, name
            scored = tokens[prompt:].tobytes()
            assert scored not in used, (name, 'scores the same tokens as another text')
            used.add(scored)
            data = tokens.tobytes()
            (folder / f'{name}.u32').write_bytes(data)
            index.append({'name': name, 'kind': kind, 'prompt': prompt, 'reply': SCORED, 'emitted': SCORED,
                          'sha256': hashlib.sha256(data).hexdigest()})
            lines.append(' '.join(map(str, tokens)) + '\n')
            print(folder.name, name, kind, 'filler', max(0, room - sum(len(sessions[session]) for session in others)))
        (folder / 'texts.json').write_text(json.dumps(index, indent=2) + '\n')
        (folder / 'sequences.txt').write_text(''.join(lines))


def interval(values, level):
    """Of the mean of an array of texts by runs."""
    random = np.random.default_rng(1)
    chosen = random.integers(len(values), size=(DRAWS, len(values), 1))
    runs = random.integers(values.shape[1], size=(DRAWS, *values.shape))
    means = values[chosen, runs].mean((1, 2))
    return np.percentile(means, [50 - level / 2, 50 + level / 2])


def report(results):
    results = Path(results)
    batches = [results / f'scores-more-{number}' for number in (1, 2, 3)]
    batches = [batch for batch in batches if (batch / 'whole').exists()]
    assert batches, 'no batch has ended'
    print('batches', *(batch.name for batch in batches), sep='\t')

    def read(name, count, keep=slice(None)):
        """The mean of each run of 64 positions, as texts by runs."""
        scores = {(batch.name, text): rows for batch in batches
                  for text, rows in json.loads((batch / f'{name}.json').read_text()).items()}
        every = np.array([[float(row[count]) for row in rows[keep]] for rows in scores.values()])
        return list(scores), every.reshape(len(every), -1, RUN).mean(2)

    def show(*fields, values, level):
        low, high = interval(values, level)
        print(*fields, f'{100 * values.mean():+.2f}', f'{100 * low:+.2f}', f'{100 * high:+.2f}', sep='\t')
        return low, high

    names = [name for pair in FORMS.values() for name in pair]
    print('\ntext\tscore\tfirst %\todds %')
    labels = read('splash', 'overlap')[0]
    tables = {(name, count): read(name, count)[1] for name in ['splash', *names] for count in COUNTS}
    for at, label in enumerate(labels):
        for name in ['splash', *names]:
            print('/'.join(label), name, *(f'{100 * tables[name, count][at].mean():.2f}' for count in COUNTS), sep='\t')

    gate = {}
    for title, keep in (('all positions, which decide', slice(None)), ('without the first 256 of each text, decides nothing', slice(256, None))):
        print(f'\nGATE, {title}: points over the mark, 95%\nform\troute\tcount\tagreement %\tmark %\tmargin\tlow\thigh')
        for form, pair in FORMS.items():
            for route, name in zip(('replies', 'prompt rows'), pair):
                ends, points = [], []
                for count, short in COUNTS.items():
                    own, found = read('splash', count, keep)[1], read(name, count, keep)[1]
                    margin = found - PASS * own
                    ends.append(show(form, route, short, f'{100 * found.mean():.2f}', f'{100 * PASS * own.mean():.2f}', values=margin, level=95))
                    points.append(margin.mean())
                gate.setdefault(name, max(points) >= 0)
                verdict = 'clear pass' if any(low > 0 for low, _ in ends) else 'clear miss' if all(high < 0 for _, high in ends) else 'on the mark'
                print(form, route, 'passes' if max(points) >= 0 else 'FAILS', verdict, sep='\t')

    # Four tests of each form: two routes by two counts.
    print('\nFORMS: points, 98.75%\ncompared\troute\tcount\tdifference\tlow\thigh')
    for title, changed, control in (("#182's forms less without", 'with #182', 'without #182'),
                                    ('state_rounded less without', 'with #182, state_rounded', 'with #182')):
        ends = [show(title, route, short, values=tables[one, count] - tables[other, count], level=98.75)
                for route, one, other in zip(('replies', 'prompt rows'), FORMS[changed], FORMS[control])
                for count, short in COUNTS.items()]
        harm, none = any(high < 0 for _, high in ends), all(low > -0.005 for low, _ in ends)
        alone = [route for route, one, other in zip(('replies', 'prompt rows'), FORMS[changed], FORMS[control])
                 if not gate[one] and gate[other]]
        print(title, 'HARM' if harm else 'no harm' if none else 'open, a ticket',
              f"misses the gate alone in {' and '.join(alone)}" if alone else 'no miss of its own',
              'OFF past 2,051 tokens' if harm or alone else 'may be on', sep='\t')


if __name__ == '__main__':
    {'texts': texts, 'report': report}[sys.argv[1]](*sys.argv[2:])
