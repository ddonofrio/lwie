"""Prepare and read the Splash decode profile of modules/apple-m5-pro/qwen4/splash-profile.md."""
import argparse
import json
import re
from pathlib import Path
from statistics import median

EXPERT_BYTES = 1_703_936  # One routed expert of UD-IQ4_XS: gate and up in IQ4_XS, down in Q4_K.
WARM_CYCLES = 64  # The cost line learns its price and the store its experts in the first cycles.

BACKEND = 'runtime/metal/MetalBackend.mm'
# Lines added to a separate copy of Splash 1.9.1, each beside its anchor.
# Only the instrumented build of the backend, which no server links, compiles them.
GUARD = '#ifdef SPLASH_BACKEND_INSTRUMENTATION\n%s\n#endif\n'
INSERTIONS = [
    ('if (!made.beside) failEncoding("unable to create Metal command buffer");\n',
     GUARD % '            made.beside.label = @"beside";'),
    ('if (!made.awake) failEncoding("unable to create Metal command buffer");\n',
     GUARD % '            made.awake.label = @"spin";'),
    ('finish(timing, std::move(error), host.empty() && failed && commandOutOfMemory(failed.error));\n', None),
]
# Runs once a command completed. Times are microseconds from the command's first buffer.
TRACE = GUARD % '''        static FILE *const trace = [] {
            const char *path = getenv("LWIE_BUFFER_TRACE");
            FILE *file = path ? fopen(path, "w") : nullptr;
            if (file) setvbuf(file, nullptr, _IOFBF, size_t{1} << 26);
            return file;
        }();
        if (trace) {
            std::vector<id<MTLCommandBuffer>> all(leadingCommands.begin(), leadingCommands.end());
            all.push_back(command);
            const double base = all.front().GPUStartTime;
            const auto place = [&](id<MTLCommandBuffer> buffer) {
                return static_cast<long>(std::find(all.begin(), all.end(), buffer) - all.begin());
            };
            fprintf(trace, "{\\"base\\":%.7f,\\"tail\\":%d,\\"buffers\\":[", base, continuesTail ? 1 : 0);
            for (size_t index = 0; index < all.size(); ++index)
                fprintf(trace, "%s[\\"%s\\",%.1f,%.1f]", index ? "," : "",
                        all[index].label ? all[index].label.UTF8String : "work",
                        (all[index].GPUStartTime - base) * 1e6, (all[index].GPUEndTime - base) * 1e6);
            fprintf(trace, "],\\"steps\\":[");
            if (hostSteps) {
                std::lock_guard lock(hostSteps->mutex);
                bool first = true;
                for (const HostSteps::Step &step : hostSteps->steps) {
                    id<MTLCommandBuffer> before = step.before, after = step.after;
                    fprintf(trace, "%s[%.1f,%.1f,%ld,%ld]", first ? "" : ",", (step.pickup - base) * 1e6,
                            (step.done - base) * 1e6, place(before), place(after));
                    first = false;
                }
            }
            fprintf(trace, "]}\\n");
        }'''


def instrument(text):
    """The backend's source with the buffer trace. Every anchor must occur once."""
    if 'LWIE_BUFFER_TRACE' in text:
        raise ValueError('The source already holds the trace')
    for anchor, added in INSERTIONS:
        if text.count(anchor) != 1:
            raise ValueError(f'Expected one anchor in Splash 1.9.1: {anchor.strip()}')
        # The trace goes on the lines before the last anchor, the labels after theirs.
        text = text.replace('        ' + anchor, TRACE + '        ' + anchor) if added is None else text.replace(anchor, anchor + added)
    return text


def union(spans):
    """Sorted, disjoint spans that cover the same time."""
    out = []
    for start, end in sorted(spans):
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        elif end > start:
            out.append([start, end])
    return out


def covered(spans, start, end):
    """How much of [start, end] disjoint spans cover."""
    return sum(max(0.0, min(end, b) - max(start, a)) for a, b in spans)


def split_cycle(command):
    """One decode command in ms: GPU work, and the time without work by what the host did.

    A phase of a host step runs from the end of the work before it to its pickup, to
    its return, and to the start of the work after it. Only the part of a phase without
    GPU work counts as waiting. The rest overlaps the passes that run beside the step."""
    buffers = command['buffers']
    own = buffers[1:] if command['tail'] else buffers
    start, end = own[0][1], max(b[2] for b in own)
    work = union([a, b] for kind, a, b in own if kind != 'spin')
    phases = dict.fromkeys(('pickup', 'work', 'resume'), 0.0)
    waits = dict(phases)
    for pickup, done, before, after in command['steps']:
        marks = [buffers[before][2], pickup, done, max(done, buffers[after][1])]
        for name, a, b in zip(phases, marks, marks[1:]):
            if b > a:
                phases[name] += b - a
                waits[name] += b - a - covered(work, a, b)
    span = end - start
    busy = covered(work, start, end)
    row = {'cycle': span, 'gpu_work': busy, 'without_work': span - busy, 'host_steps': len(command['steps'])}
    row.update({f'step_{k}': v for k, v in phases.items()})
    row.update({f'wait_{k}': v for k, v in waits.items()})
    row['wait_other'] = span - busy - sum(waits.values())
    row['tail'] = buffers[0][2] - buffers[0][1] if command['tail'] else 0.0
    return {k: v if k == 'host_steps' else v / 1e3 for k, v in row.items()}


def trace(text, skip=WARM_CYCLES):
    """Median split of the decode cycles of a buffer trace, after `skip` of them."""
    commands = [json.loads(line) for line in text.splitlines() if line]
    # Only a decode step keeps the GPU awake through its host steps.
    cycles = [c for c in commands if any(b[0] == 'spin' for b in c['buffers'])]
    if not cycles:
        raise ValueError('No command spins through host steps. Build host-step.metallib beside splash.metallib')
    kept = cycles[skip:]
    if not kept:
        raise ValueError(f'The trace holds {len(cycles)} decode cycles and {skip} are skipped')
    rows = [split_cycle(c) for c in kept]
    means = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
    return {'cycles': len(rows), 'median_ms': {k: median(r[k] for r in rows) for k in rows[0]}, 'mean_ms': means,
            'without_work_share': means['without_work'] / means['cycle'],
            'step_time_overlapped': 1 - sum(means[f'wait_{k}'] for k in ('pickup', 'work', 'resume'))
            / sum(means[f'step_{k}'] for k in ('pickup', 'work', 'resume'))}


def numbers(pattern, text):
    match = re.search(pattern, text)
    return [float(v) for v in match.groups()] if match else None


def table(lines, columns):
    """Rows of a decode-profile table until its first other line. `~` marks an indirect grid."""
    rows = {}
    for line in lines:
        parts = line.replace('%', '').split()
        indirect = '~' in parts
        parts = [p for p in parts if p != '~']
        if len(parts) < 2 or not all(re.fullmatch(r'[\d.]+', p) for p in parts[1:]):
            break
        rows[parts[0]] = dict(zip(columns, map(float, parts[1:])), indirect=indirect)
    return rows


def profile(text, skip=WARM_CYCLES):
    """The figures of one lane from a decode-profile log."""
    out, lines = {}, text.splitlines()
    order = re.search(r'^B1 decode cycle: fused gpu ms in order:(.*)$', text, re.M)
    if not order:
        raise ValueError('The log holds no B1 decode cycles')
    fused = [float(v) for v in order[1].split()]
    kept = fused[skip:] or fused
    out['fused'] = {'cycles': len(kept), 'skipped': len(fused) - len(kept), 'median_ms': median(kept),
                    'mean_ms': sum(kept) / len(kept)}
    steps = [dict(zip(('rows', 'verified', 'retained', 'wall_ms', 'gpu_ms'), map(float, m))) for m in re.findall(
        r'^B1 decode cycle step: (\d+) rows .*?verified (\d+), retained (\d+), wall ([\d.]+) ms, gpu ([\d.]+) ms',
        text, re.M)]
    if steps:
        used = steps[skip:] or steps
        wall, tokens = sum(s['wall_ms'] for s in used), sum(s['retained'] for s in used)
        out['steps'] = {'cycles': len(used), 'wall_ms': median(s['wall_ms'] for s in used),
                        'gpu_ms': median(s['gpu_ms'] for s in used), 'tokens_per_cycle': tokens / len(used),
                        'verified_per_cycle': sum(s['verified'] for s in used) / len(used),
                        'tokens_per_second': 1e3 * tokens / wall}
    per_cycle = numbers(r'B1 decode cycle: median fused gpu ([\d.]+) ms, wall ([\d.]+) ms, (\d+) command.*?'
                        r'([\d.]+) tokens per cycle', text)
    if per_cycle:
        out['all_cycles'] = dict(zip(('gpu_ms', 'wall_ms', 'commands', 'tokens_per_cycle'), per_cycle))
    store = numbers(r'experts B1: (\d+) of (\d+) resident in (\d+) MiB; per cycle ([\d.]+) block loads, ([\d.]+) routed,'
                    r' ([\d.]+) not resident, ([\d.]+) prefetched, ([\d.]+) read ahead, ([\d.]+) MiB read; '
                    r'host step work mean ([\d.]+) p50 ([\d.]+) p95 ([\d.]+) ms, pickup mean ([\d.]+) ms, '
                    r'resume mean ([\d.]+) ms', text)
    if store:
        out['experts'] = dict(zip(('resident', 'experts', 'store_mib', 'loads', 'routed', 'missing', 'prefetched',
                                   'read_ahead', 'mib_read', 'work_ms', 'work_p50_ms', 'work_p95_ms', 'pickup_ms',
                                   'resume_ms'), store))
        out['experts']['hit_rate'] = 1 - store[5] / store[4] if store[4] else None
    routing = [tuple(map(float, m)) for m in re.findall(
        r'^  \d+ visits of (\d+) rows, \d+ a row: ([\d.]+) \(', text, re.M)]
    if routing:
        out['routing'] = {'cycles': len(routing), 'rows': median(r[0] for r in routing),
                          'distinct_per_layer': median(r[1] for r in routing)}
    for index, line in enumerate(lines):
        found = re.match(r'== B1 decode cycle: ([\d.]+) ms fused, ([\d.]+) ms as (\d+) separate dispatches ==', line)
        if found:
            rows = table(lines[index + 2:], ('count', 'ms', 'share'))
            whole, parts, count = map(float, found.groups())
            out['attributed'] = {'fused_ms': whole, 'parts_ms': parts, 'dispatches': count, 'kernels': rows}
        found = re.match(r'== B1 decode cycle fused census: (\d+) cycles of (\d+) dispatches; the cycle ([\d.]+) ms fused,'
                         r' ([\d.]+) ms as a captured cycle \(([\d.]+)-([\d.]+)\), ([\d.]+) ms as each pipeline alone ==',
                         line)
        if found:
            start = next(i for i in range(index + 1, len(lines)) if lines[i].startswith('pipeline'))
            keys = ('cycles', 'dispatches', 'fused_ms', 'captured_ms', 'least_ms', 'most_ms', 'pipelines_ms')
            out['census'] = dict(zip(keys, map(float, found.groups())))
            out['census']['kernels'] = table(lines[start + 1:], ('count', 'us', 'ms', 'least_ms', 'most_ms',
                                                                'replayed_us', 'ratio'))
            # A captured cycle runs the same dispatches as one command without its host steps.
            # The census's own fused time covers every cycle, `after_skip` only those kept.
            captured = out['census']['captured_ms']
            out['census']['host_steps_ms'] = out['census']['fused_ms'] - captured
            out['census']['host_steps_after_skip_ms'] = out['fused']['median_ms'] - captured
    return out


FAMILIES = [  # The first pattern that matches a dispatch of the target's trunk names its family.
    ('expert passes', r'moe_expert_(gguf|int8)'),
    ('expert repack', r'moe_expert_load'),
    ('expert routing', r'moe_(route|group)'),
    ('expert combine', r'moe_(combine|gather)'),
    ('hyper-connections', r'hyper_connection'),
    ('n-gram table', r'ngram_|gguf_embed'),
    ('sparse index', r'block_indexer|attention_block_lists'),
    ('recurrent', r'gdn_'),
    ('attention', r'_kv2_|_qkv|attention|paged_|sparse_'),
    ('mixer projections', r'gguf_|decode_linear'),
    ('norms', r'norm_'),
    ('position tables', r'rope_'),
    ('row copies', r'copy_rows'),
]


def family(name, before, after):
    # A float projection takes the name of the work it feeds: the router's scores or a mix's gate.
    if name.startswith('gguf_float'):
        if after.startswith('moe_route'):
            return 'expert routing'
        if re.match(r'hyper_connection_(combine_norm|norm|low)', before):
            return 'hyper-connections'
    return next((label for label, pattern in FAMILIES if re.search(pattern, name)), f'unclassified {name}')


def dispatches(text, cycles):
    """Time of a dispatch list by part of the cycle and by family of the trunk, per cycle.

    Each dispatch ran as its own command, so a time includes a command's start."""
    rows = [(name, float(us)) for _, name, us in (line.split() for line in text.splitlines() if line)]
    names = [name for name, _ in rows]
    draft = 'draft_verify_rows' in names
    opens = 'rope_build_tables' if draft else 'rope_build_tree_tables'
    starts = [i for i, name in enumerate(names) if name.startswith(opens)]
    if len(starts) != cycles:
        raise ValueError(f'Found {len(starts)} cycles in the list, expected {cycles}')
    starts[0] = 0
    parts, families = {}, {}
    for begin, end in zip(starts, [*starts[1:], len(rows)]):
        trunk = names.index('draft_verify_rows', begin, end) + 1 if draft else begin
        last = max(i for i in range(trunk, end) if names[i].startswith('moe_combine')) + 1
        for i in range(begin, end):
            part = 'draft' if i < trunk else 'target trunk' if i < last else 'head, selection and commit'
            for target, key in [(parts, part)] + ([(families, family(names[i], names[i - 1] if i else '',
                                                                      names[i + 1] if i + 1 < end else ''))]
                                                  if part == 'target trunk' else []):
                count, us = target.get(key, (0, 0.0))
                target[key] = count + 1, us + rows[i][1]
    shape = lambda d: {k: {'dispatches': n / cycles, 'ms': us / cycles / 1e3}
                       for k, (n, us) in sorted(d.items(), key=lambda item: -item[1][1])}
    return {'dispatches': len(rows) / cycles, 'parts': shape(parts), 'trunk': shape(families)}


def rows_line(points):
    """Least squares of cycle ms over rows: the fixed cost and the price of a row."""
    n = len(points)
    mx, my = sum(x for x, _ in points) / n, sum(y for _, y in points) / n
    spread = sum((x - mx) ** 2 for x, _ in points)
    if not spread:
        raise ValueError('The line needs steps of at least two row counts')
    slope = sum((x - mx) * (y - my) for x, y in points) / spread
    return {'fixed_ms': my - slope * mx, 'row_ms': slope,
            'largest_residual_ms': max(abs(y - (my + slope * (x - mx))) for x, y in points)}


def rows(logs, skip=WARM_CYCLES):
    """Cost by rows from logs named `<anything>rows-T[-process].log`."""
    seen = {}
    for path in logs:
        found = re.search(r'rows-(\d+)', Path(path).stem)
        if not found:
            raise ValueError(f'{path} does not name its rows')
        report = profile(Path(path).read_text(), skip)
        seen.setdefault(int(found[1]), []).append(report)
    out = {}
    for count, reports in sorted(seen.items()):
        medians = [r['fused']['median_ms'] for r in reports]
        out[count] = {'median_ms': median(medians), 'process_ms': medians}
        if any('routing' in r for r in reports):
            distinct = median(r['routing']['distinct_per_layer'] for r in reports if 'routing' in r)
            out[count].update(distinct_per_layer=distinct, expert_gb=distinct * 40 * EXPERT_BYTES / 1e9)
    result = {'rows': out}
    if len(out) > 1:
        result['line'] = rows_line([(k, v['median_ms']) for k, v in out.items()])
    return result


def prompt_ids(text, tokenizer, reasoning='high'):
    """A user message as the launch renders it (modules/apple-m5-pro/qwen4/prompt.md)."""
    rendered = (f'<|im_start|>system\nReasoning effort is set to {reasoning}.<|im_end|>\n'
                f'<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>')
    return tokenizer.encode(rendered, add_special_tokens=False).ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    sub = commands.add_parser('instrument', help='Add the buffer trace to a separate copy of Splash')
    sub.add_argument('source', type=Path, help='The root of the copy')
    sub = commands.add_parser('ids', help='Write the token IDs of a user message for --prompt')
    for name in ('tokenizer', 'message', 'output'):
        sub.add_argument(name, type=Path)
    for name, function in (('profile', profile), ('trace', trace)):
        sub = commands.add_parser(name, help=function.__doc__.split('\n')[0])
        sub.add_argument('log', type=Path)
        sub.add_argument('--skip', type=int, default=WARM_CYCLES)
    sub = commands.add_parser('dispatches', help=dispatches.__doc__.split('\n')[0])
    sub.add_argument('log', type=Path)
    sub.add_argument('cycles', type=int)
    sub = commands.add_parser('rows', help=rows.__doc__)
    sub.add_argument('logs', nargs='+')
    sub.add_argument('--skip', type=int, default=WARM_CYCLES)
    args = parser.parse_args()
    if args.command == 'instrument':
        path = args.source / BACKEND
        path.write_text(instrument(path.read_text()))
        return
    if args.command == 'ids':
        from tokenizers import Tokenizer
        ids = prompt_ids(args.message.read_text(), Tokenizer.from_file(str(args.tokenizer)))
        args.output.write_text(' '.join(map(str, ids)) + '\n')
        print(len(ids))
        return
    if args.command == 'rows':
        report = rows(args.logs, args.skip)
    elif args.command == 'dispatches':
        report = dispatches(args.log.read_text(), args.cycles)
    else:
        report = {'profile': profile, 'trace': trace}[args.command](args.log.read_text(), args.skip)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
