"""Score draft models on recorded text: how many guesses a pass keeps.

A draft guesses the tokens after a start and the target checks them in one pass.
This tool reads the target's scores and each draft's guesses along the same
texts and counts what every pass would have kept. See qwen4-drafts.md.
"""
import argparse
from dataclasses import dataclass
import itertools
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

TOP_K, TOP_P = 20, 0.95  # The launch samples at temperature 1.0 with these cuts
THINK_END = 248069
MOST_CHILDREN = 3
BLOCK = 128  # Tokens per resampled block
RESAMPLES = 2000


# Probabilities

def odds(scores, top_k=TOP_K, top_p=TOP_P, temperature=1.0):
    """Rows of scores, best first, as probabilities after the sampler's cuts.

    top_p keeps the fewest tokens whose share of the top_k passes it.
    """
    scores = np.array(scores, dtype=np.float64)
    scores[:, top_k:] = -np.inf
    weights = np.exp((scores - scores[:, :1]) / temperature)
    weights /= weights.sum(axis=1, keepdims=True)
    before = np.cumsum(weights, axis=1) - weights
    # The first token stays even when top_p is zero.
    weights[:, 1:][before[:, 1:] > top_p] = 0
    return weights / weights.sum(axis=1, keepdims=True)


def accepted(target, draft, children=1):
    """The probability that each token is emitted as one of the draft's guesses.

    The draft draws `children` different tokens. The target tests them in that
    order: it keeps a token with probability min(1, p / q), and after a refusal p
    becomes the rest max(p - q, 0) and q loses the refused token.
    """
    kept = np.minimum(target, draft)
    if children == 1:
        return kept
    rest = target - kept
    total = rest.sum(axis=-1, keepdims=True)
    rest = np.divide(rest, total, out=np.zeros_like(rest), where=total > 0)
    count = draft.shape[-1]
    others = np.repeat(draft[..., None, :], count, axis=-2) * (1 - np.eye(count))
    left = others.sum(axis=-1, keepdims=True)
    others = np.divide(others, left, out=np.zeros_like(others), where=left > 0)
    later = accepted(rest[..., None, :], others, children - 1)
    return kept + ((draft - kept)[..., None] * later).sum(axis=-2)


def kept_given_text(target, draft, token, children):
    """How likely the text's token was a kept guess, given that it was emitted.

    `target` and `draft` are (IDs, probabilities) rows. Returns zero for a token
    that the target's cuts exclude.
    """
    support = np.union1d(target[0], draft[0])
    rows = []
    for ids, share in (target, draft):
        row = np.zeros(len(support))
        row[np.searchsorted(support, ids)] = share
        rows.append(row)
    place = np.searchsorted(support, token)
    if place == len(support) or support[place] != token or rows[0][place] == 0:
        return [0.0] * children
    # Tokens that neither side can choose only cost time.
    used = (rows[0] > 0) | (rows[1] > 0)
    p, q = rows[0][used], rows[1][used]
    place = np.count_nonzero(used[:place])
    return [min(1.0, accepted(p, q, count)[place] / p[place]) for count in range(1, children + 1)]


# Passes over a text

class Tree(NamedTuple):
    """The guesses of a pass, as the children of a node on each level.

    Either every guess gets children, or only the first one of each level and the
    others are leaves. Leaves cost the target a row and the draft nothing.
    """
    children: tuple
    leaves: bool = False

    @property
    def checked(self):
        """Rows the target checks: the known token and every guess."""
        levels = self.children if self.leaves else np.cumprod(self.children)
        return 1 + int(sum(levels))

    @property
    def drafted(self):
        """Rows a chained draft computes: the known token and every guess with children."""
        return len(self.children) if self.leaves else self.checked - int(np.prod(self.children))


def trees(depth, rows, children=MOST_CHILDREN):
    """Every tree that never widens, with at most `rows` checked rows."""
    found = []
    for levels in range(1, depth + 1):
        for shape in itertools.combinations_with_replacement(range(children, 0, -1), levels):
            found += [Tree(shape)] + [Tree(shape, True)] * (levels > 1 and shape[0] > 1)
    return [tree for tree in found if tree.checked <= rows]


def lengths(kept, tree):
    """For each start, the probability of keeping 0, 1, .. guesses.

    kept[start, level, children - 1] is the value of kept_given_text.
    """
    levels = np.arange(len(tree.children))
    found = kept[:, levels, np.array(tree.children) - 1]
    # The target tests the first guess first, so its share is that of one child.
    onward = kept[:, levels, 0] if tree.leaves else found
    reach = np.cumprod(np.hstack([np.ones((len(kept), 1)), onward]), axis=1)
    stops = reach * np.hstack([1 - found, np.ones((len(kept), 1))])
    stops[:, 1:] += reach[:, :-1] * (found - onward)
    return stops


def visits(stops):
    """The probability that a pass begins at each start, from the first one on.

    A pass that keeps k guesses emits k + 1 tokens and the next one begins there.
    """
    count, width = stops.shape
    begins = np.zeros(count + width)
    begins[0] = 1
    for start in range(count):
        begins[start + 1:start + 1 + width] += begins[start] * stops[start]
    return begins[:count]


def fewest_passes(choices):
    """Expected passes when each start uses the best of several `lengths`.

    The choice sees the text to come, so no real rule can do better.
    """
    count = len(choices[0])
    width = max(stops.shape[1] for stops in choices)
    ahead = np.zeros(count + width)
    for start in range(count - 1, -1, -1):
        ahead[start] = 1 + min(stops[start] @ ahead[start + 1:start + 1 + stops.shape[1]] for stops in choices)
    return ahead[0]


# Records

@dataclass
class Text:
    name: str
    kind: str
    tokens: list
    prompt: int


def folders(root):
    """A record is one folder, or one folder per text named in texts.json."""
    index = root / 'texts.json'
    names = [text['name'] for text in json.loads(index.read_text())] if index.exists() else []
    parts = [root / name for name in names if (root / name).is_dir()]
    return parts or [root]


def read_sequences(folder):
    return [tuple(map(int, line.split())) for line in (folder / 'sequences.txt').read_text().splitlines()]


def read_guesses(path, sequences, keys):
    """Lines of `keys` integers and token:score columns, as {tokens: {keys: (IDs, scores)}}."""
    found = {}
    with path.open() as file:
        for number, line in enumerate(file, 1):
            fields = line.split()
            sequence, *key = map(int, fields[:1 + keys])
            pairs = [field.split(':') for field in fields[1 + keys:]]
            ids = np.array([int(token) for token, _ in pairs])
            scores = np.array([float(score) for _, score in pairs])
            rows = found.setdefault(sequences[sequence], {})
            if tuple(key) in rows or len(set(ids.tolist())) != len(ids) or not len(ids) \
                    or not np.isfinite(scores).all() or (np.diff(scores) > 0).any():
                raise ValueError(f'{path}:{number}: a repeated line or token, or scores that are not best first')
            rows[tuple(key)] = ids, scores
    return found


def best_logits(folder, sequences):
    """The same rows as top20.tsv, from logits.f32 and records.txt."""
    records = [tuple(map(int, line.split())) for line in (folder / 'records.txt').read_text().splitlines()]
    logits = np.memmap(folder / 'logits.f32', dtype='<f4', mode='r').reshape(len(records), -1)
    found = {}
    for (sequence, prefix), row in zip(records, logits):
        floor = np.partition(row, -TOP_K)[-TOP_K]
        ids = np.flatnonzero(row >= floor)
        ids = ids[np.argsort(-row[ids], kind='stable')][:TOP_K]
        found.setdefault(sequences[sequence], {})[prefix,] = ids, row[ids].astype(np.float64)
    return found


def read_target(root):
    """{tokens: {(prefix,): (IDs, scores)}} for the token after each prefix."""
    found = {}
    for folder in folders(root):
        sequences, path = read_sequences(folder), folder / 'top20.tsv'
        found.update(read_guesses(path, sequences, 1) if path.exists() else best_logits(folder, sequences))
    return found


def read_draft(root):
    """{tokens: {(start, level): (IDs, scores)}}, with levels counted from 1."""
    found = {}
    for folder in folders(root):
        found.update(read_guesses(folder / 'draft-top20.tsv', read_sequences(folder), 2))
    return found


def read_texts(folder):
    """The texts and their prompt lengths, as benchmarks/fidelity.py prepares them."""
    return [Text(text['name'], text['kind'], np.fromfile(folder / f"{text['name']}.u32", dtype='<u4').tolist(),
                 text['prompt']) for text in json.loads((folder / 'texts.json').read_text())]


# Scoring

def align(text, target, drafts, depth):
    """The starts every draft covers: known tokens after the first reply token on."""
    tokens = tuple(text.tokens)
    missing = [name for name, record in {'the target': target, **drafts}.items() if tokens not in record]
    if missing:
        raise ValueError(f"{text.name}: no record from {', '.join(missing)}")
    first, last = text.prompt + 1, len(tokens) - depth
    ends = []
    for name, record in drafts.items():
        rows, start = record[tokens], first
        while start <= last and all((start, level) in rows for level in range(1, depth + 1)):
            start += 1
        if any(key[0] >= start and key[0] <= last and key[1] == 1 for key in rows) and start <= last:
            raise ValueError(f'{text.name}: {name} has no complete guess at start {start} but has later ones')
        ends.append(start)
    starts = range(first, min(ends))
    if not starts:
        raise ValueError(f'{text.name}: no start has {depth} guesses from every draft')
    for prefix in range(first, starts[-1] + depth):
        if (prefix,) not in target[tokens]:
            raise ValueError(f'{text.name}: the target has no scores after {prefix} tokens')
    return starts


def measure(text, starts, target, draft, depth, rule, children, shape):
    """kept[start, level, children - 1], and whether the best guess is the target's best."""
    tokens = tuple(text.tokens)
    wanted, guesses = target[tokens], draft[tokens]
    kept = np.zeros((len(starts), depth, children))
    same = np.zeros((len(starts), depth), dtype=bool)
    shares = {}
    for row, start in enumerate(starts):
        for level in range(1, depth + 1):
            prefix = start + level - 1
            token = tokens[prefix]
            ids, scores = guesses[start, level]
            best, best_scores = wanted[prefix,]
            same[row, level - 1] = ids[0] == best[0]
            if rule == 'greedy':
                kept[row, level - 1] = [token in ids[:count] for count in range(1, children + 1)]
                continue
            if prefix not in shares:
                shares[prefix] = best, odds(best_scores[None])[0]
            guess = ids, odds(scores[None], **shape)[0]
            kept[row, level - 1] = kept_given_text(shares[prefix], guess, token, children)
    return kept, same


def outside(text, starts, target, depth, rule):
    """Positions whose token the target would not have emitted under the rule."""
    rows, count = target[tuple(text.tokens)], 0
    prefixes = range(starts[0], starts[-1] + depth)
    for prefix in prefixes:
        ids, scores = rows[prefix,]
        allowed = ids[:1] if rule == 'greedy' else ids[odds(scores[None])[0] > 0]
        count += text.tokens[prefix] not in allowed
    return count, len(prefixes)


def rate(tokens, passes):
    return float(tokens.sum() / passes.sum()) if passes.sum() else None


def interval(blocks, seed=0):
    """95% interval of tokens per pass, resampling blocks of text.

    blocks[draft, block] holds (tokens, passes). With two drafts it also returns
    the interval of the second one's gain over the first, on the same blocks.
    """
    count = blocks.shape[1]
    drawn = np.random.default_rng(seed).integers(0, count, (RESAMPLES, count))
    sums = blocks[:, drawn].sum(axis=2)
    rates = sums[..., 0] / sums[..., 1]
    limits = [np.percentile(row, [2.5, 97.5]).tolist() for row in rates]
    gain = np.percentile(rates[1] / rates[0] - 1, [2.5, 97.5]).tolist() if len(blocks) == 2 else None
    return limits, gain


def describe(tree):
    return {'children': tree.children, 'leaves': tree.leaves, 'checked': tree.checked,
            'steps': len(tree.children), 'drafted': tree.drafted}


def score(texts, target, drafts, depth, rule='sampled', rows=16, children=MOST_CHILDREN, think_end=THINK_END,
          shapes=None):
    """The report of every draft over the starts that all of them cover.

    `shapes` holds the cuts of each draft's odds by name, where they differ from the launch's.
    """
    shapes = {name: {'top_k': TOP_K, 'top_p': TOP_P, 'temperature': 1.0, **(shapes or {}).get(name, {})}
              for name in drafts}
    chain = Tree((1,) * depth)
    kept = {name: [] for name in drafts}
    same = {name: [] for name in drafts}
    groups, bad, positions = [], 0, 0
    for text in texts:
        starts = align(text, target, drafts, depth)
        wrong, seen = outside(text, starts, target, depth, rule)
        bad, positions = bad + wrong, positions + seen
        reply = text.tokens[text.prompt:]
        close = text.prompt + reply.index(think_end) if think_end in reply else len(text.tokens)
        groups.append(np.array([f"{text.kind}, {'reasoning' if start <= close else 'answer'}" for start in starts]))
        for name, draft in drafts.items():
            values = measure(text, starts, target, draft, depth, rule, children, shapes[name])
            kept[name].append(values[0])
            same[name].append(values[1])

    def walk(name, tree):
        """(tokens, passes) expected at each start of every text."""
        found = []
        for values in kept[name]:
            stops = lengths(values, tree)
            begins = visits(stops)
            found.append(np.stack([begins * (1 + stops @ np.arange(stops.shape[1])), begins], axis=1))
        return found

    def blocks(name, tree):
        return np.concatenate([[part.sum(axis=0) for part in np.array_split(walked, max(1, len(walked) // BLOCK))]
                               for walked in walk(name, tree)])

    group = np.concatenate(groups)
    report = {'rule': rule, 'depth': depth, 'texts': len(texts), 'starts': len(group),
              'blocks': sum(max(1, len(values) // BLOCK) for values in next(iter(kept.values()))),
              'outside_target': bad / positions, 'drafts': {}}
    best = {}
    for name in drafts:
        every = np.concatenate(kept[name])
        reach = np.cumprod(every[:, :, 0], axis=1).mean(axis=0)
        walked = np.concatenate(walk(name, chain))
        found = []
        for tree in trees(depth, rows, children):
            total = sum(part.sum(axis=0) for part in walk(name, tree))
            found.append((tree, float(total[0] / total[1])))
        found.sort(key=lambda item: (item[0].checked, -item[1], item[0].drafted))
        frontier = []
        for item in found:
            if not frontier or item[1] > frontier[-1][1]:
                frontier = [other for other in frontier if other[0].checked < item[0].checked] + [item]
        best[name] = frontier[-1][0]
        report['drafts'][name] = {
            'odds': shapes[name],
            'levels': [{'level': level + 1, 'reached': float(reach[level]),
                        'kept_once_reached': float(reach[level] / before) if before else None,
                        'same_best': float(np.concatenate(same[name])[:, level].mean())}
                       for level, before in enumerate([1.0, *reach[:-1]])],
            'chain': {'tokens_per_pass': rate(walked[:, 0], walked[:, 1]),
                      'interval': interval(blocks(name, chain)[None])[0][0]},
            'groups': {label: rate(walked[group == label, 0], walked[group == label, 1])
                       for label in sorted(set(group.tolist()))},
            'trees': [{**describe(tree), 'tokens_per_pass': found} for tree, found in frontier],
        }
    if len(drafts) == 2:
        report['comparison'] = {}
        for label, pick in (('chain', dict.fromkeys(drafts, chain)), ('best_tree', best)):
            sides = np.stack([blocks(name, pick[name]) for name in drafts])
            both = [[lengths(values, pick[name]) for name, values in zip(drafts, pair)]
                    for pair in zip(*(kept[name] for name in drafts))]
            tokens = sum(len(pair[0]) for pair in both)
            alone = [tokens / sum(fewest_passes([pair[side]]) for pair in both) for side in (0, 1)]
            switch = tokens / sum(fewest_passes(pair) for pair in both)
            report['comparison'][label] = {
                'trees': {name: describe(pick[name]) for name in drafts},
                'gain_of_second': float(np.divide(*sides[1].sum(axis=0)) / np.divide(*sides[0].sum(axis=0)) - 1),
                'interval': interval(sides)[1],
                # Both sides count whole texts, so only their ratio is meaningful.
                'most_gain_of_switching': float(switch / max(alone) - 1),
            }
    return report


def by_draft(values, names, default):
    """The value of each draft, from one number for all of them or NAME=NUMBER items."""
    found = dict.fromkeys(names, default)
    for value in values:
        name, separator, number = value.rpartition('=')
        if separator and name not in found:
            raise ValueError(f'{value}: no draft has that name')
        found.update(dict.fromkeys([name] if separator else names, float(number)))
    return found


def write_best(root):
    """Write top20.tsv beside each logits.f32, which can then be deleted."""
    for folder in folders(root):
        sequences = read_sequences(folder)
        rows = best_logits(folder, sequences)
        with (folder / 'top20.tsv').open('x') as file:
            for index, tokens in enumerate(sequences):
                for (prefix,), (ids, scores) in sorted(rows.get(tokens, {}).items(), key=lambda item: item[0]):
                    pairs = '\t'.join(f'{token}:{score!r}' for token, score in zip(ids.tolist(), scores.tolist()))
                    file.write(f'{index}\t{prefix}\t{pairs}\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    best = commands.add_parser('best', help='keep only the 20 best tokens of a logits dump')
    best.add_argument('target', type=Path, help='folder with logits.f32, or with one folder per text')
    run = commands.add_parser('score', help='report how many guesses a pass keeps')
    run.add_argument('texts', type=Path, help='folder that fidelity.py texts wrote')
    run.add_argument('target', type=Path, help="folder with the target's top20.tsv or logits.f32")
    run.add_argument('drafts', nargs='+', metavar='NAME=FOLDER', help='folders with draft-top20.tsv')
    run.add_argument('--depth', type=int, default=7)
    run.add_argument('--rule', choices=['sampled', 'greedy'], default='sampled',
                     help='how the target chose the tokens of these texts')
    run.add_argument('--only', nargs='+', help='names of the texts to score')
    run.add_argument('--rows', type=int, default=16, help='most rows the target checks in a pass')
    run.add_argument('--children', type=int, default=MOST_CHILDREN)
    run.add_argument('--think-end', type=int, default=THINK_END, help='ID of the token that closes the reasoning')
    run.add_argument('--draft-top-p', nargs='+', default=[], metavar='[NAME=]VALUE',
                     help='cut of the odds of every draft, or of the one named (default 0.95)')
    run.add_argument('--draft-temperature', nargs='+', default=[], metavar='[NAME=]VALUE')
    args = parser.parse_args(argv)
    if args.command == 'best':
        write_best(args.target)
        return
    drafts = {}
    for item in args.drafts:
        name, separator, folder = item.partition('=')
        if not name or not separator or name in drafts:
            parser.error('name each draft once, as NAME=FOLDER')
        drafts[name] = read_draft(Path(folder))
    texts = [text for text in read_texts(args.texts) if not args.only or text.name in args.only]
    if not texts or args.only and len(texts) != len(set(args.only)):
        parser.error('--only names a text that is not in texts.json')
    try:
        cuts = by_draft(args.draft_top_p, drafts, TOP_P)
        heats = by_draft(args.draft_temperature, drafts, 1.0)
    except ValueError as error:
        parser.error(str(error))
    report = score(texts, read_target(args.target), drafts, args.depth, args.rule, args.rows, args.children,
                   args.think_end, {name: {'top_p': cuts[name], 'temperature': heats[name]} for name in drafts})
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
