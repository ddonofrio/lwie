"""Freeze Splash's next-token logits on fixed texts and compare an engine with them.

`texts` turns recorded chat replies into token sequences with Splash's own
template and tokenizer. `capture` runs Splash's `teacher-logits` over every
reply position. `compare` counts how closely another dump agrees. `choices`
lists the likely tokens at each position.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

BLOCK = 8  # teacher-logits verifies this many positions per cycle
CHUNK = 2048  # It captures hidden rows only from a prefill that fits one command, at least this many
CAPTURE_WIDTH = 5 * 2048  # Five layers of the draft's configuration
TOP_K, TOP_P = 20, 0.95  # The launch samples at temperature 1.0 with these cuts
PASS = 0.98
POSITIONS = 4096
OPTIONS = ['--kv-format', 'int8', '--state-format', 'fp32', '--activations', 'bf16',
           '--weights', 'original', '--expert-memory', 'auto', '--ple-memory', 'auto']
KINDS = ('code', 'prose')
DIFFERENCE = ('prefix', 'top', 'other', 'expected_top', 'expected_other', 'got_top', 'got_other')
THINK_END, TURN_END = '</think>', '<|im_end|>'


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


# Texts

def reply_text(visit):
    """The reply as the model wrote it. The prompt has already opened the reasoning."""
    ended = visit['finish_reason'] == 'stop'
    text = visit['reasoning']
    if visit['content'] or ended:
        text += THINK_END + visit['content']
    return text + (TURN_END if ended else '')


def splash_tokenizer(source, model_root):
    """Functions that render a request and encode a text with Splash's own code."""
    sys.path.insert(0, str(source))
    from server.chat_templates import render_chat_template, template_options
    from server.tokenization import load_tokenizer
    tokenizer = load_tokenizer(model_root / 'tokenizer')

    def render(messages):
        options = template_options(reasoning_effort='high', preserve_thinking=None, tools=None,
                                   add_generation_prompt=True)
        return render_chat_template(tokenizer, messages, {'tokenize': False, **options})[0]

    return render, lambda text: tokenizer(text, add_special_tokens=False)['input_ids']


def prepare(visits, render, encode, out):
    """Write one token file per visit, all of them as text, and the index that names them."""
    out.mkdir(parents=True)
    index, sequences = [], []
    for visit in visits:
        name = visit['name']
        if visit['kind'] not in KINDS or Path(name).name != name or name in ('', '.', '..'):
            raise ValueError(f'{name}: name each text plainly and mark it as code or prose')
        if any(name == other['name'] for other in index):
            raise ValueError(f'{name}: this name is repeated')
        prompt = encode(render(visit['messages']))
        if len(prompt) != visit['prompt_tokens']:
            raise ValueError(f"{name}: Splash counted {visit['prompt_tokens']} prompt tokens and the text has {len(prompt)}")
        reply = encode(reply_text(visit))
        sequences.append(' '.join(map(str, prompt + reply)) + '\n')
        path = out / f'{name}.u32'
        np.asarray(prompt + reply, dtype='<u4').tofile(path)
        # A text cut by the output limit can encode to another count than the
        # model emitted. The sequence stays a valid fixed text.
        index.append({'name': name, 'kind': visit['kind'], 'prompt': len(prompt), 'reply': len(reply),
                      'emitted': visit['completion_tokens'], 'sha256': digest(path)})
    write_json(out / 'texts.json', index)
    (out / 'sequences.txt').write_text(''.join(sequences))
    return index


# Capture

def plan(length, prompt, rows):
    """Windows that predict every reply token, as (first ID, END), and the leading rows to drop.

    A window prefills up to its first ID and predicts it and every ID through END.
    """
    if rows < BLOCK or rows % BLOCK:
        raise ValueError(f'Use a multiple of {BLOCK} rows per window')
    lead = (prompt - length + 1) % BLOCK
    start, last = prompt - lead, length - 1
    if start < 1 or last - start < BLOCK:
        raise ValueError('The text is too short for one window')
    return [(first, min(first + rows, last)) for first in range(start, last, rows)], lead


def capture_text(binary, metallib, model_root, texts, text, out, window_rows, captures):
    """Run teacher-logits on one text and join its windows into one dump."""
    name, source = text['name'], texts / f"{text['name']}.u32"
    if digest(source) != text['sha256']:
        raise ValueError(f'{name}: the token file changed')
    tokens = np.fromfile(source, dtype='<u4')
    windows, lead = plan(len(tokens), text['prompt'], window_rows)
    # One more window prefills almost the whole text, so that its captures
    # cover every position but the last ten. Its END differs from the others.
    probe = len(tokens) - 2
    ends = [(end, end - first) for first, end in windows] + ([(probe, BLOCK)] if captures else [])
    out.mkdir(parents=True)
    prefix = out / 'window'
    command = [str(binary), str(metallib), str(model_root), str(source), str(prefix),
               *(part for end, rows in ends for part in ('--window', f'{end}:{rows}')), *OPTIONS]
    if captures:
        command += ['--captures', 'yes']
    done = subprocess.run(command, capture_output=True, text=True)
    (out / 'teacher-logits.log').write_text(done.stdout + done.stderr)
    if done.returncode:
        raise RuntimeError(f'{name}: teacher-logits failed, read {out / "teacher-logits.log"}')

    joins, previous, width = [], None, None
    with (out / 'logits.f32').open('wb') as joined:
        for index, (first, end) in enumerate(windows):
            path = Path(f'{prefix}-{end}.f32')
            values = np.memmap(path, dtype='<f4', mode='r')
            count = end - first + 1
            if values.size % count or width not in (None, values.size // count):
                raise RuntimeError(f'{name}: window {end} has an unexpected size')
            width = values.size // count
            rows = values.reshape(count, width)
            if index:
                # The prefill of this window and the last verify row of the one
                # before predict the same ID. Keep the verify row.
                joins.append({'id': first, **score(previous, rows[0])})
            rows[1 if index else lead:].tofile(joined)
            previous = np.array(rows[-1])
            del rows, values
            path.unlink()
    record = {'command': command, 'vocabulary': width, 'joins': joins}
    if captures:
        Path(f'{prefix}-{probe}.f32').unlink()
        for end, _ in ends[:-1]:
            Path(f'{prefix}-{end}.captures.f32').unlink()
        rows = out / 'captures.f32'
        Path(f'{prefix}-{probe}.captures.f32').rename(rows)
        positions = probe - BLOCK
        if rows.stat().st_size % (positions * 4):
            raise RuntimeError(f'{name}: the captures have an unexpected size')
        record['captures'] = {'positions': positions, 'width': rows.stat().st_size // positions // 4,
                              'sha256': digest(rows)}
    (out / 'sequences.txt').write_text(' '.join(map(str, tokens)) + '\n')
    (out / 'records.txt').write_text(''.join(f'0 {prefix}\n' for prefix in range(text['prompt'], len(tokens))))
    record['sha256'] = digest(out / 'logits.f32')
    write_json(out / 'capture.json', record)
    return record


def capture(args):
    texts = json.loads((args.texts / 'texts.json').read_text())
    lengths = {text['name']: text['prompt'] + text['reply'] for text in texts}
    if args.captures and (long := [name for name, length in lengths.items() if length - 1 - BLOCK > CHUNK]):
        raise ValueError(f"{', '.join(long)}: hidden rows need texts of at most {CHUNK + BLOCK + 1} tokens")
    # Every window of a text stays on the disk until they are joined.
    row = args.vocabulary * 4
    need = row * (sum(text['reply'] for text in texts) + max(text['reply'] for text in texts) + 64)
    if args.captures:
        # Each window writes the rows of its own prefill, and one file per text stays.
        windows = max(text['reply'] for text in texts) // args.window_rows + 3
        need += CAPTURE_WIDTH * 4 * (sum(lengths.values()) + windows * max(lengths.values()))
    args.out.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(args.out).free
    if free < need + args.reserve * 10**9:
        raise RuntimeError(f'The capture needs {need / 1e9:.1f} GB beside a reserve of {args.reserve} GB, '
                           f'and the disk has {free / 1e9:.1f} GB free')
    for text in texts:
        record = capture_text(args.binary, args.metallib, args.model_root, args.texts, text,
                              args.out / text['name'], args.window_rows, args.captures)
        print(json.dumps({'text': text['name'], 'sha256': record['sha256'], 'joins': record['joins']}), flush=True)
    write_json(args.out / 'texts.json', texts)


# Comparison

def log_softmax(row):
    values = np.asarray(row, dtype=np.float64)
    top = values.max()
    if np.isnan(values).any() or not np.isfinite(top):
        raise ValueError('A row holds no finite logit or a value that is not a number')
    values = values - top
    return values - np.log(np.exp(values).sum())


def distribution(row):
    """The tokens the launch draws from and their probabilities.

    Splash keeps the 20 most likely tokens, the lower ID first among equals,
    and of those the fewest whose share of the kept mass passes top_p.
    """
    row = np.asarray(row)
    floor = np.partition(row, -TOP_K)[-TOP_K] if row.size > TOP_K else -np.inf
    ids = np.flatnonzero(row >= floor)
    ids = ids[np.argsort(-row[ids], kind='stable')][:TOP_K]
    weights = np.exp(row[ids].astype(np.float64) - float(row[ids[0]]))
    passed = np.flatnonzero(np.cumsum(weights) > TOP_P * weights.sum())
    keep = passed[0] + 1 if passed.size else len(ids)
    weights = weights[:keep]
    return dict(zip(ids[:keep].tolist(), (weights / weights.sum()).tolist()))


def score(reference, candidate):
    """Agreement of two rows of logits for one position."""
    p, q = log_softmax(reference), log_softmax(candidate)
    support = p != -np.inf
    with np.errstate(over='ignore'):
        kl = float(np.exp(p[support]) @ (p[support] - q[support]))
    ours, theirs = distribution(reference), distribution(candidate)
    top, other = int(np.argmax(reference)), int(np.argmax(candidate))
    return {'same_top': top == other,
            'top': top, 'other': other,
            'expected_top': float(reference[top]), 'expected_other': float(reference[other]),
            'got_top': float(candidate[top]), 'got_other': float(candidate[other]),
            'overlap': sum(min(share, theirs.get(token, 0.0)) for token, share in ours.items()),
            'kl': kl}


def read_dump(directory):
    """The token sequences, the row of each (sequence, prefix length), and the rows."""
    sequences = [[int(token) for token in line.split()]
                 for line in (directory / 'sequences.txt').read_text().splitlines()]
    rows = {}
    records = [line.split() for line in (directory / 'records.txt').read_text().splitlines() if line.strip()]
    for row, (sequence, prefix) in enumerate(records):
        key = int(sequence), int(prefix)
        if not 0 <= key[0] < len(sequences) or not 0 < key[1] < len(sequences[key[0]]) or key in rows:
            raise ValueError(f'{directory}: record {row} is repeated or is no proper prefix')
        rows[key] = row
    logits = np.memmap(directory / 'logits.f32', dtype='<f4', mode='r')
    if not rows or logits.size % len(rows):
        raise ValueError(f'{directory}: logits.f32 does not hold one row per record')
    return sequences, rows, logits.reshape(len(rows), -1)


def compare_text(reference, candidate, base=None):
    """Agreement at every position of a reference text, in order.

    With `base`, another dump gives the expected rows at those positions.
    """
    (tokens,), rows, expected = read_dump(reference)
    if base is not None:
        sequences, other, expected = read_dump(base)
        if tokens not in sequences:
            raise ValueError(f'{base}: no sequence has the tokens of {reference}')
        index = sequences.index(tokens)
        if missing := sum((index, prefix) not in other for _, prefix in rows):
            raise ValueError(f'{base}: {missing} reference positions are missing')
        rows = {(0, prefix): other[index, prefix] for _, prefix in rows}
    sequences, other, got = read_dump(candidate)
    if tokens not in sequences:
        raise ValueError(f'{candidate}: no sequence has the tokens of {reference}')
    if expected.shape[1] != got.shape[1]:
        raise ValueError(f'{candidate}: the vocabulary differs from the reference')
    index = sequences.index(tokens)
    if missing := sum((index, prefix) not in other for _, prefix in rows):
        raise ValueError(f'{candidate}: {missing} reference positions are missing')
    return [{'prefix': prefix, **score(expected[row], got[other[index, prefix]]),
             'reference_top_is_next': int(np.argmax(expected[row])) == tokens[prefix]}
            for (_, prefix), row in sorted(rows.items())]


def summarize(scores):
    kl = np.array([item['kl'] for item in scores])
    count = len(scores)
    return {'positions': count,
            'same_top': sum(item['same_top'] for item in scores) / count,
            'overlap': float(np.mean([item['overlap'] for item in scores])),
            'kl_mean': float(kl.mean()), 'kl_median': float(np.median(kl)), 'kl_max': float(kl.max()),
            'reference_top_is_next': sum(item['reference_top_is_next'] for item in scores) / count}


def marks(own=None):
    """The least value of each count: 98% of Splash's agreement with itself, or 98% without a report of it."""
    own = own['overall'] if own else {'same_top': 1.0, 'overlap': 1.0}
    if not all(0 < own[count] <= 1 for count in ('same_top', 'overlap')):
        raise ValueError('The report of the own agreement holds no share between 0 and 1')
    return {count: PASS * own[count] for count in ('same_top', 'overlap')}


def write_differences(by_text, out):
    """A line per position whose first choice differs, with both tokens and what each dump scores them."""
    with out.open('x') as file:
        print('text', *DIFFERENCE, sep='\t', file=file)
        for name, scores in by_text.items():
            for item in scores:
                if not item['same_top']:
                    print(name, *(item[column] for column in DIFFERENCE), sep='\t', file=file)


def compare(reference, candidate, positions=POSITIONS, own=None, base=None, differences=None):
    """Both counts of issue #43. Either one at its mark passes, over enough positions.

    With `differences`, a new file there lists the positions whose first choice differs.
    """
    texts = json.loads((reference / 'texts.json').read_text())
    # A candidate has one folder per text, or one dump that holds every sequence.
    folders = {text['name']: candidate / text['name'] for text in texts}
    by_text = {name: compare_text(reference / name, folder if folder.is_dir() else candidate, base)
               for name, folder in folders.items()}
    if differences is not None:
        write_differences(by_text, differences)
    by_kind = {kind: [item for text in texts if text['kind'] == kind for item in by_text[text['name']]]
               for kind in KINDS}
    every = [item for scores in by_text.values() for item in scores]
    overall = summarize(every)
    least = marks(own)
    enough = all(2 * len(scores) >= positions for scores in by_kind.values())
    return {'overall': overall,
            'kinds': {kind: summarize(scores) for kind, scores in by_kind.items() if scores},
            'texts': {name: {**summarize(scores),
                             'first_different_top': next((i['prefix'] for i in scores if not i['same_top']), None)}
                      for name, scores in by_text.items()},
            'enough_positions': enough,
            'marks': least,
            'passes': enough and any(overall[count] >= mark for count, mark in least.items())}


# Choices

def likely(row, count):
    """The likeliest tokens of a row, the lower ID first among equals."""
    row = np.asarray(row)
    ids = np.flatnonzero(row >= np.partition(row, -count)[-count]) if row.size > count else np.arange(row.size)
    return ids[np.argsort(-row[ids], kind='stable')][:count].tolist()


def choices(reference, out):
    """Write the likely tokens after every reference prefix: the text's index, the prefix length and the IDs."""
    with out.open('x') as file:
        for index, text in enumerate(json.loads((reference / 'texts.json').read_text())):
            _, rows, logits = read_dump(reference / text['name'])
            for (_, prefix), row in sorted(rows.items()):
                print(index, prefix, *likely(logits[row], TOP_K), file=file)


def finite(value):
    """JSON has no infinity: a KL that is not finite becomes null."""
    if isinstance(value, dict):
        return {key: finite(item) for key, item in value.items()}
    return None if isinstance(value, float) and not np.isfinite(value) else value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    texts = commands.add_parser('texts', help='turn recorded replies into token sequences')
    texts.add_argument('visits', type=Path, help='JSON list of visits, see the benchmark guide')
    texts.add_argument('out', type=Path)
    texts.add_argument('--splash-source', type=Path, required=True)
    texts.add_argument('--model-root', type=Path, required=True)
    run = commands.add_parser('capture', help='write the reference dump with teacher-logits')
    run.add_argument('texts', type=Path)
    run.add_argument('out', type=Path)
    run.add_argument('--binary', type=Path, required=True)
    run.add_argument('--metallib', type=Path, required=True)
    run.add_argument('--model-root', type=Path, required=True)
    run.add_argument('--window-rows', type=int, default=1024,
                     help='positions decoded after each prefill; 1024 decodes a whole reply, as the server does')
    run.add_argument('--captures', action='store_true', help='also keep the hidden rows the draft reads')
    run.add_argument('--vocabulary', type=int, default=248320, help='used to size the disk check')
    run.add_argument('--reserve', type=float, default=3, help='GB of disk to leave free')
    check = commands.add_parser('compare', help='count the agreement of a dump with the reference')
    check.add_argument('reference', type=Path)
    check.add_argument('candidate', type=Path)
    check.add_argument('--own', type=Path, help="report of Splash against itself, which makes the 98%% relative to it")
    check.add_argument('--base', type=Path, help='dump that takes the place of the reference rows, to compare two of an engine')
    check.add_argument('--differences', type=Path, help='new file for the positions whose first choice differs')
    check.add_argument('--positions', type=int, default=POSITIONS, help='least positions, half of each kind')
    guesses = commands.add_parser('choices', help="write the reference's likely tokens, for the refused rows of a replay")
    guesses.add_argument('reference', type=Path)
    guesses.add_argument('out', type=Path, help='new file')
    args = parser.parse_args(argv)
    if args.command == 'texts':
        render, encode = splash_tokenizer(args.splash_source, args.model_root)
        print(json.dumps(prepare(json.loads(args.visits.read_text()), render, encode, args.out), indent=2))
    elif args.command == 'capture':
        capture(args)
    elif args.command == 'choices':
        choices(args.reference, args.out)
    else:
        own = json.loads(args.own.read_text()) if args.own else None
        report = compare(args.reference, args.candidate, args.positions, own, args.base, args.differences)
        print(json.dumps(finite(report), indent=2, allow_nan=False))
        return 0 if report['passes'] else 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
