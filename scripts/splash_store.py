"""Compare Splash's expert store sizes and its read-ahead, for modules/apple-m5-pro/qwen4/memory-budget.md."""
import argparse
import json
import re
from pathlib import Path
from statistics import mean, median
from splash_profile import profile, split_cycle

WARM_CYCLES = 128  # Twice the profile's: a larger store takes longer to fill.
STORE = 'runtime/model/ExpertStore.cpp'
# Splash 1.9.1 has no option for the read-ahead of a decode step. These lines, for a separate copy, read
# a guess ahead only if its router score leads the best score that its row leaves out by at least
# LWIE_READ_AHEAD_LEAD. `inf` reads nothing ahead. Without the variable the store does what Splash does.
# LWIE_READ_AHEAD_DEPTH is the number of guesses that a block reads, 1 in Splash.
# LWIE_EXPERT_FILE_CACHE turns on the server's --expert-file-cache, which the profiling tool lacks.
GATE = '''        static const float lwieLeast = [] {
          const char *value = std::getenv("LWIE_READ_AHEAD_LEAD");
          return value ? std::strtof(value, nullptr) : 0.0F;
        }();
        if (loadUse == LoadUse::Decode && lwieLeast > 0) {
          const auto *scores = static_cast<const float *>(predictionScores.contents());
          const auto *selected = static_cast<const uint32_t *>(predictionRoutes.contents());
          float lead = 0;
          for (uint32_t row = 0; row < rows && std::isfinite(lwieLeast); ++row) {
            const std::span chosen{selected + uint64_t{row} * shape.routesPerToken(), shape.expertsPerToken};
            if (!routed.routes(row) || std::ranges::find(chosen, expert) == chosen.end()) continue;
            const std::span line{scores + uint64_t{row} * shape.routerWidth(), shape.experts};
            float least = line[expert], left = -std::numeric_limits<float>::infinity();
            for (const uint32_t other : chosen) least = std::min(least, line[other]);
            for (const float score : line)
              if (score < least) left = std::max(left, score);
            lead = std::max(lead, line[expert] - left);
          }
          if (lead < lwieLeast) break;
        }
'''
DEPTH = '''        static const size_t lwieDepth = [] {
          const char *value = std::getenv("LWIE_READ_AHEAD_DEPTH");
          return value ? std::strtoul(value, nullptr, 10) : 1UL;
        }();
        if (loadUse == LoadUse::Decode && experts.size() >= lwieDepth) break;
'''
EDITS = [('#include <atomic>\n', '#include <atomic>\n#include <cmath>\n#include <cstdlib>\n'),
         ('        experts.push_back(expert);\n        // Further guesses compete',
          GATE + '        experts.push_back(expert);\n        // Further guesses compete'),
         ('        if (loadUse == LoadUse::Decode) break;\n', DEPTH),
         ('  if (options.fileCache) impl.openDecodeFiles();',
          '  if (options.fileCache || std::getenv("LWIE_EXPERT_FILE_CACHE")) impl.openDecodeFiles();')]


def patch(text):
    """The store's source with the threshold. Every anchor must occur once."""
    if 'LWIE_READ_AHEAD_LEAD' in text:
        raise ValueError('The source already holds the threshold')
    for anchor, new in EDITS:
        if text.count(anchor) != 1:
            raise ValueError(f'Expected one anchor in Splash 1.9.1: {anchor.strip()}')
        text = text.replace(anchor, new)
    return text


def read_run(log, trace, skip=WARM_CYCLES):
    """One run: its text's digest, its counters and, for each kept cycle, its times in ms."""
    found = re.search(r'^B1 decode cycle output digest ([0-9a-f]{16})$', log, re.M)
    if not found:
        raise ValueError('The log holds no output digest')
    commands = [json.loads(line) for line in trace.splitlines() if line]
    cycles = [c for c in commands if any(b[0] == 'spin' for b in c['buffers'])][skip:]
    if not cycles:
        raise ValueError(f'The trace holds no decode cycle after the first {skip}')
    rows = []
    for command in cycles:
        whole = split_cycle(command)
        # The first host step stages the rows of the n-gram table. The others load experts.
        table = split_cycle({**command, 'steps': command['steps'][:1]})
        rows.append({'cycle': whole['cycle'], 'waiting': whole['without_work'],
                     'table': sum(table[f'wait_{k}'] for k in ('pickup', 'work', 'resume'))})
    report = profile(log, skip)
    return {'digest': found[1], 'tokens_per_cycle': report['all_cycles']['tokens_per_cycle'],
            'experts': report['experts'], 'rows': rows}


def difference(run, control):
    """The mean of run - control for each time, by cycle if both runs made the same text."""
    same = run['digest'] == control['digest'] and len(run['rows']) == len(control['rows'])
    out = {'same_text': same}
    for key in ('cycle', 'waiting', 'table'):
        a, b = ([row[key] for row in r['rows']] for r in (run, control))
        out[key] = mean(a) - mean(b)
        if same:
            out[f'{key}_median'] = median(x - y for x, y in zip(a, b))
    return out


def compare(runs, control):
    """`runs` maps (case, arm, repeat) to a run. Each arm against the control of its own repeat, and the
    control's repeats against the first one, which show the noise."""
    out = {}
    for case, arm, repeat in sorted(runs):
        run = runs[case, arm, repeat]
        first = min(r for c, a, r in runs if (c, a) == (case, control))
        place = out.setdefault(case, {}).setdefault(arm, [])
        place.append({'repeat': repeat, 'cycle_ms': mean(r['cycle'] for r in run['rows']),
                      'waiting_ms': mean(r['waiting'] for r in run['rows']),
                      'table_ms': mean(r['table'] for r in run['rows']), 'tokens_per_cycle': run['tokens_per_cycle'],
                      **{k: run['experts'][k] for k in ('resident', 'missing', 'prefetched', 'read_ahead', 'mib_read')},
                      'against_control': difference(run, runs[case, control, first if arm == control else repeat])})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    sub = commands.add_parser('patch', help='Add the read-ahead threshold to a separate copy of Splash')
    sub.add_argument('source', type=Path, help='The root of the copy')
    sub = commands.add_parser('compare', help='Compare the runs CASE.ARM.REPEAT.log and .trace of a folder')
    sub.add_argument('folder', type=Path)
    sub.add_argument('--control', default='splash')
    sub.add_argument('--skip', type=int, default=WARM_CYCLES)
    args = parser.parse_args()
    if args.command == 'patch':
        path = args.source / STORE
        path.write_text(patch(path.read_text()))
        return
    runs = {}
    for log in sorted(args.folder.glob('*.*.*.log')):
        case, arm, repeat = log.stem.split('.')
        runs[case, arm, int(repeat)] = read_run(log.read_text(), log.with_suffix('.trace').read_text(), args.skip)
    print(json.dumps(compare(runs, args.control), indent=1))


if __name__ == '__main__':
    main()
