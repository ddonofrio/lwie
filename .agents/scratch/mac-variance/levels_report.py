"""Per LWIE process of a `versus run` folder: what ran before it, how long ago, and how fast it read each prompt.
Then the means by arm, and the fields of the engine's own status that differ between its processes."""
import json, re, statistics, sys
from pathlib import Path


def lines(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def flat(o, pre=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from flat(v, f"{pre}{k}.")
    elif isinstance(o, list):
        yield pre[:-1], json.dumps(o)[:80]
    else:
        yield pre[:-1], o


def free_gb(vm):
    m = re.search(r"Pages free:\s+(\d+)", vm or "")
    return int(m[1]) * 16384 / 2**30 if m else float("nan")


def main(folder):
    folder = Path(folder)
    events, visits = lines(folder / "processes.jsonl"), lines(folder / "visits.jsonl")
    ends = [e for e in events if e["event"] == "end"]
    starts = {e["process"]: e for e in events if e["event"] == "start"}
    watch = lines(folder / "watch.jsonl")
    rows, last = [], None
    for e in sorted(ends, key=lambda e: e["wall"]):
        s = starts[e["process"]]
        if e["engine"] == "lwie":
            gap = s["wall"] - last["wall"] if last else None
            arm = "first" if not last else "A after LWIE" if last["engine"] == "lwie" else "C Splash+idle" if gap > 120 else "B after Splash"
            t = {(v["prompt"]): v for v in visits if v["process"] == e["process"] and v["series"] == "D" and v["round"] != "warm-up" and v.get("ttft_s")}
            warm = [v for v in visits if v["process"] == e["process"] and v["round"] == "warm-up"]
            near = [w for w in watch if s["wall"] <= w["wall"] <= e["wall"] and w.get("gpu")]
            rows.append(dict(process=e["process"], arm=arm, gap=gap, load=e.get("load_s"), free=free_gb(s["before"]["machine"]["vm_stat"]),
                             swap=s["before"]["swap_bytes"], t=t, warm=warm[0].get("ttft_s") if warm else None, status=e["started"]["status"],
                             gpu=near[len(near) // 2]["gpu"] if near else None))
        last = e
    print(f"{'process':16} {'arm':15} {'gap s':>6} {'load s':>6} {'free GB':>7} {'swap MB':>7} {'warm-up':>7}  first token s and tokens/s by prompt")
    for r in rows:
        cells = "  ".join(f"{k} {v['ttft_s']:.3f} {v.get('tok_s') or 0:.1f}" for k, v in sorted(r["t"].items()))
        print(f"{r['process']:16} {r['arm']:15} {r['gap'] or 0:6.0f} {r['load'] or 0:6.1f} {r['free']:7.2f} {r['swap'] / 1e6:7.0f} {r['warm'] or 0:7.3f}  {cells}")
    print("\nmean first token by arm")
    for arm in sorted({r["arm"] for r in rows}):
        for prompt in sorted({k for r in rows for k in r["t"]}):
            x = [r["t"][prompt]["ttft_s"] for r in rows if r["arm"] == arm and prompt in r["t"]]
            if x:
                print(f"{arm:15} {prompt:10} n={len(x)} mean {statistics.mean(x):.3f} min {min(x):.3f} max {max(x):.3f}")
    print("\nstatus fields at the start that differ between LWIE processes (first 60)")
    tables = [dict(flat(r["status"])) for r in rows]
    shown = 0
    for key in sorted(set().union(*tables) if tables else ()):
        values = [t.get(key) for t in tables]
        if len({json.dumps(v) for v in values}) > 1 and shown < 60:
            print(key, [str(v)[:24] for v in values]); shown += 1


if __name__ == "__main__":
    main(sys.argv[1])
