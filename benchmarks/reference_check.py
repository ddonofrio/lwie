"""Run the Qwen4 scalar reference on each text and score it against two Splash captures.

EVIDENCE holds texts/, run-1/ and run-4/ and is only read. One text and one mode run at a time.
The logits, the residual and the block files are deleted once scored. OUT keeps the rest.
A text and mode with a finished report is skipped, so the command can be repeated after a stop.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

import fidelity

BLOCKS, WIDTH, VOCABULARY = (19, 23, 27, 31, 35), 2048, 248320
ROUTES = ('run-4', 'run-1')


def block_errors(splash, folder, length):
    """The distance of each captured row from Splash's, over the length of Splash's row."""
    if not (splash / 'captures.f32').exists():
        return None
    theirs = np.memmap(splash / 'captures.f32', '<f4', 'r').reshape(-1, len(BLOCKS), WIDTH)
    result = {}
    for index, block in enumerate(BLOCKS):
        mine = np.fromfile(folder / f'block-{block}.f32', '<f4').reshape(length, WIDTH)[:len(theirs)].astype('f8')
        other = np.array(theirs[:, index], 'f8')
        error = np.linalg.norm(mine - other, axis=1) / np.linalg.norm(other, axis=1)
        over = np.flatnonzero(error > .1)
        result[block] = {'median': float(np.median(error)), 'p99': float(np.quantile(error, .99)),
                         'max': float(error.max()), 'worst_position': int(error.argmax()),
                         'first_over_10_percent': int(over[0]) if len(over) else None}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path, help='the built `reference` example')
    parser.add_argument('model', type=Path, help='the first file of the model')
    parser.add_argument('evidence', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--draft', type=int, default=7)
    parser.add_argument('--modes', default='f32,int8')
    parser.add_argument('--texts')
    parser.add_argument('--reserve', type=float, default=8, help='GB that must stay free')
    args = parser.parse_args(argv)
    args.binary = args.binary.resolve()

    texts = json.loads((args.evidence / 'texts/texts.json').read_text())
    lines = (args.evidence / 'texts/sequences.txt').read_text().splitlines()
    if len(texts) != len(lines):
        raise SystemExit('texts.json and sequences.txt differ in length')
    args.out.mkdir(parents=True, exist_ok=True)
    wanted = args.texts.split(',') if args.texts else [text['name'] for text in texts]
    for text, line in zip(texts, lines):
        for mode in args.modes.split(','):
            name, length = text['name'], len(line.split())
            folder, report_path = args.out / f'{name}-{mode}', args.out / f'{name}-{mode}.json'
            if name not in wanted or report_path.exists():
                continue
            need = (length - text['prompt']) * VOCABULARY * 4 + length * 100_000
            free = shutil.disk_usage(args.out).free
            if free - need < args.reserve * 1e9:
                raise SystemExit(f'{name} {mode} needs {need / 1e9:.1f} GB and {free / 1e9:.1f} GB are free')
            if folder.exists():
                raise SystemExit(f'{folder} is left from a run that stopped: check it and remove it')
            sequence = args.out / f'{name}.txt'
            sequence.write_text(line + '\n')
            start = time.time()
            process = subprocess.Popen([args.binary, args.model, sequence, folder, '--key-values', mode,
                                        '--shortest', str(text['prompt']), '--draft', str(args.draft)])
            _, status, usage = os.wait4(process.pid, 0)
            process.returncode = os.waitstatus_to_exitcode(status)
            if process.returncode:
                raise SystemExit(f'{name} {mode}: the reference ended with {process.returncode}')
            report = {'text': name, 'kind': text['kind'], 'mode': mode, 'tokens': length,
                      'seconds': time.time() - start,
                      'peak_rss': usage.ru_maxrss,
                      'blocks_against_run_1': block_errors(args.evidence / 'run-1' / name, folder, length)}
            for route in ROUTES:
                scores = fidelity.compare_text(args.evidence / route / name, folder)
                (args.out / f'{name}-{mode}-{route}.scores.json').write_text(json.dumps(scores))
                report[route] = {**fidelity.summarize(scores),
                                 'first_different_top': next((s['prefix'] for s in scores if not s['same_top']), None)}
            report_path.write_text(json.dumps(report, indent=2) + '\n')
            for used in ('logits.f32', 'residual.f32', *(f'block-{block}.f32' for block in BLOCKS)):
                (folder / used).unlink()
            print(json.dumps(report), flush=True)

    print('mode\troute\tpositions\tsame_top\toverlap\tkl_mean')
    for mode in args.modes.split(','):
        for route in ROUTES:
            files = [args.out / f"{text['name']}-{mode}-{route}.scores.json" for text in texts]
            scores = [score for file in files if file.exists() for score in json.loads(file.read_text())]
            if scores:
                total = fidelity.summarize(scores)
                print(mode, route, total['positions'], f"{total['same_top']:.4f}", f"{total['overlap']:.4f}",
                      f"{total['kl_mean']:.4f}", sep='\t')


if __name__ == '__main__':
    main()
