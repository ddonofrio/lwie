"""Turn the engine's stage profiles into the figures of modules/splash/baseline.md."""
import argparse
import json
import re
from statistics import median

# Products of one plain Qwen3.5-9B step: launches of each shape, and the command
# buffers they fill. K and V run back to back, so a layer's pair shares a buffer.
PRODUCTS = {
    'multiply_24576x4096': (32, 32),
    'multiply_4096x12288': (32, 32),
    'multiply_8192x4096': (32, 32),
    'multiply_4096x4096': (56, 56),
    'multiply_1024x4096': (16, 8),
    'multiply_64x4096': (24, 24),
}
PROMPT_KINDS = {
    'weight staging': ('stage_weights_',),
    'input staging': ('stage_inputs_', 'quantize_inputs_'),
    'products': ('multiply_', 'up_activate_'),
    'attention': ('attention',),
}
FEED_FORWARD = ('GateUp', 'Down')
CANDIDATES = ('Recurrent', 'Attention')


def packed_bytes(stage):
    rows, columns = map(int, stage.split('_')[1].split('x'))
    return PRODUCTS[stage][0] * rows * columns * 34 // 32


def fields(line):
    return dict(re.findall(r'(\w+)=(\S+)', line))


def profiles(text):
    """Each profiled submission: its totals and, when split, {stage: (ms, buffers)}."""
    out, stages = [], {}
    for line in text.splitlines():
        if line.startswith('prefill_stage '):
            f = fields(line)
            ms, count = stages.get(f['stage'], (0.0, 0))
            stages[f['stage']] = ms + float(f['gpu_ms']), count + int(f['buffers'])
        elif line.startswith('prefill_profile '):
            out.append(({k: float(v) for k, v in fields(line).items()}, stages))
            stages = {}
    if stages:
        raise ValueError('The profile ends inside a submission')
    if not out:
        raise ValueError('The log holds no profile')
    return out


def decode(text):
    """Median plain step. `alternate` gives unsplit steps and split steps by
    turns, so their difference prices the command boundaries of the split."""
    runs = profiles(text)
    whole = [t['gpu_busy_ms'] for t, s in runs if not s]
    split = [(t, s) for t, s in runs if s]
    if not whole or not split:
        raise ValueError('Record the steps with LWIE_STEP_PROFILE=alternate')
    names = list(split[0][1])
    for _, stages in split:
        if set(stages) != set(names):
            raise ValueError('The steps ran different stages')
        for name, (_, buffers) in PRODUCTS.items():
            if stages.get(name, (0, 0))[1] != buffers:
                raise ValueError(f'{name} no longer fills {buffers} buffers. Update PRODUCTS from the engine')
    step = median(whole)
    busy = median(t['gpu_busy_ms'] for t, _ in split)
    boundary = (busy - step) / median(t['buffers'] for t, _ in split)
    rows = {}
    for name in names:
        ms = median(s[name][0] for _, s in split)
        net = ms - boundary * split[0][1][name][1]
        rows[name] = {'ms': ms, 'net_ms': net, 'boundary_part': 1 - net / ms, 'share': net / step}
        if name in PRODUCTS:
            rows[name]['gb_s'] = packed_bytes(name) / net / 1e6
    return {'steps': [len(whole), len(split)], 'step_ms': step, 'step_range_ms': [min(whole), max(whole)],
            'split_ms': busy, 'boundary_us': boundary * 1e3, 'stages': rows,
            'attention_share': rows['attention']['share']}


def prompt(text):
    """Stage shares of each profiled prompt, as parts of the GPU busy time."""
    out = []
    for totals, stages in profiles(text):
        busy = sum(ms for ms, _ in stages.values())
        kinds = dict.fromkeys([*PROMPT_KINDS, 'other'], 0.0)
        for name, (ms, _) in stages.items():
            kind = next((k for k, starts in PROMPT_KINDS.items() if name.startswith(starts)), 'other')
            kinds[kind] += ms / busy
        out.append({'wall_ms': totals['wall_ms'], 'gpu_busy_ms': totals['gpu_busy_ms'],
                    'gaps_ms': totals['gaps_ms'], 'shares': kinds if stages else None,
                    'stages_ms': {k: ms for k, (ms, _) in stages.items()}})
    return out


def families(text):
    """Read rates of whole families in one command buffer each, from
    `measure_multi_position_projections_in_place`, and what SPLASH-07 can
    recover at each pass width. Width 1 is the plain step."""
    passes = {}
    for line in text.splitlines():
        f = fields(line) if re.search(r'SPEC_TIME pass=(Base|Table)\b', line) else {}
        scope = re.fullmatch(r'Some\((\w+)\)|None', f.get('scope', ''))
        if scope:
            ms = float(f['median_ms'])
            passes.setdefault(int(f['n']), {})[scope[1] or 'all'] = {
                'ms': ms, 'gb_s': float(f['weight_gb_s']), 'spread': (float(f['max_ms']) - float(f['min_ms'])) / ms}
    if 1 not in passes:
        raise ValueError('The log lacks the plain step')
    widths = {}
    for n, rows in sorted(passes.items()):
        missing = {*FEED_FORWARD, *CANDIDATES, 'all'} - set(rows)
        if missing:
            raise ValueError(f'Width {n} lacks {sorted(missing)}')
        # The better feed-forward layout shows what a reordered family can reach.
        best = max(rows[name]['gb_s'] for name in FEED_FORWARD)
        behind = [name for name in CANDIDATES if rows[name]['gb_s'] < 0.95 * best]
        noisy = any(rows[name]['spread'] > 0.01 for name in (*FEED_FORWARD, *CANDIDATES))
        bound = sum(max(0, rows[name]['ms'] * (1 - rows[name]['gb_s'] / best)) for name in CANDIDATES) / rows['all']['ms']
        widths[n] = {'families': rows, 'best_feed_forward_gb_s': best, 'behind': behind, 'recoverable_share': bound,
                     'verdict': 'repeat' if noisy else 'open' if behind else 'nothing to recover'}
    verdicts = [w['verdict'] for w in widths.values()]
    overall = next((v for v in ('open', 'repeat') if v in verdicts), 'nothing to recover')
    return {'widths': widths, 'splash_07': overall}


def job(args):
    """A request for sdk/examples/benchmark.rs with plain decode steps."""
    with open(args.ids) as f:
        count = len(json.load(f))
    return {'concurrency': 1, 'mtp': False, 'draft_model': None, 'decoding': 'greedy', 'configuration': 'stage-profile',
            'input_files': [args.ids], 'input_tokens': count, 'output_tokens': args.outputs,
            'context_capacity': args.context, 'generation': {'seed': 0}, 'libraries': [args.module],
            'model': args.model, 'explicit': True, 'options': {'mtp_head': 'off'}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name, function in [('decode', decode), ('prompt', prompt), ('families', families)]:
        sub = commands.add_parser(name, help=(function.__doc__ or '').split('\n')[0])
        sub.add_argument('log')
        sub.set_defaults(report=function)
    sub = commands.add_parser('job', help=job.__doc__)
    for name in ['model', 'module', 'ids']:
        sub.add_argument(name)
    sub.add_argument('outputs', type=int)
    sub.add_argument('--context', type=int, default=102400)
    args = parser.parse_args()
    if args.command == 'job':
        print(json.dumps(job(args)))
        return
    with open(args.log) as f:
        print(json.dumps(args.report(f.read()), indent=2))


if __name__ == '__main__':
    main()
