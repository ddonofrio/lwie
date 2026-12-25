"""Does the rule of steady.py give the same times again? LWIE and Splash in processes of mixed order, 32,000 and 100,000 tokens.

  PYTHONPATH=REPO/benchmarks:TOOLS/benchmarks python -B confirm.py OUT --order "lwie splash ..." --lwied F --module F --model F --splash DIR --prompts F --draft DIR

steady comes from REPO, versus and its client from TOOLS.
"""
import argparse, importlib.util, json, statistics, sys, time
from pathlib import Path
from tools import splash, versus

spec = importlib.util.spec_from_file_location("steady", Path(__file__).with_name("steady.py"))
steady = importlib.util.module_from_spec(spec); spec.loader.exec_module(steady)
p = argparse.ArgumentParser()
p.add_argument("out", type=Path)
p.add_argument("--order", required=True)
p.add_argument("--short", action="store_true")  # Prompts of about 400 tokens, and long replies
for name in ("lwied", "module", "model", "splash", "prompts", "draft"):
    p.add_argument("--" + name, type=Path, required=True)
a = p.parse_args()
a.set, a.port, a.profiles = [f"draft={a.draft}", "prefix_snapshots=0"], 18431, None
texts, plan = json.loads(a.prompts.read_text()), {"splash_slots": 6614}
cells = ["code-4k", "code-32k", "code-32k", "code-100k", "code-32k"]  # The first visit warms the process up
if a.short:
    whole = texts["code-32k"]
    texts |= {f"short-{k}": whole[4000 * k:4000 * k + 1400] + "\n\nExplain this code." for k in range(12)}
    texts |= {f"reply-{k}": whole[50000 + 4000 * k:50000 + 4000 * k + 1400] + "\n\nWrite tests for this code." for k in range(3)}
    cells = ["code-4k", *(name for name in texts if name.startswith(("short", "reply")))]
a.out.mkdir(parents=True)
rows = []
with steady.Testbed(a.out) as bed, (a.out / "visits.jsonl").open("w") as file:
    for turn, which in enumerate(a.order.split()):
        label = f"{turn:02}-{which}"
        record = bed.before(label)
        engine = (versus.Lwie if which == "lwie" else versus.Splash)(a, plan)
        with bed.during(label) as run:
            visits = []
            try:
                pids, _ = engine.start(a.out / f"{label}.log")
                splash.BASE = engine.base
                model = splash.call("/v1/models")["data"][0]["id"]
                for place, cell in enumerate(cells):
                    row = splash.visit(model, pids, "D", cell, texts[cell], (16 if not place or cell.startswith("short") else 768 if cell.startswith("reply") else 256), sampling=False, splash=which == "splash", details=False)
                    if row["error"] or "ttft_s" not in row or "cached prompt tokens" in row["problems"]:
                        raise SystemExit(f"{label} {cell} failed: {row['error']} {row['problems']}")
                    visits.append((place, cell, row))
            finally:
                engine.stop()
        for place, cell, row in visits:
            # The client's clock is time.monotonic_ns. Its distance to CLOCK_MONOTONIC is the same all the time.
            shift = steady.now() - time.monotonic_ns()
            first = row["start_ns"] + shift + round(row["ttft_s"] * 1e9)
            prompt = steady.judge(run.samples, [(row["start_ns"] + shift, first)])
            reply = steady.judge(run.samples, [(first, row["end_ns"] + shift)])
            kept = {"label": label, "engine": which, "place": place, "cell": cell, "ttft_s": row["ttft_s"], "tok_s": row.get("tok_s"), "tokens": row["usage"].get("completion_tokens"),
                    "started_c": record["gpu_c"], "after": record["after"], "rested_s": record["rested_s"], "prompt": prompt, "reply": reply}
            rows.append(kept); file.write(json.dumps(kept) + "\n"); file.flush()
            print(label, place, cell, f"{row['ttft_s']:.3f} s {row.get('tok_s') or 0:.1f} tok/s,", f"{prompt.get('mhz', 0):.0f} MHz (min {prompt.get('mhz_min', 0):.0f}), slow {prompt.get('slow_share', 0):.1%},",
                  f"{prompt.get('gpu_w', 0):.0f} W, {prompt.get('gpu_c_max', 0):.0f} C, fan {prompt.get('rpm_min', 0):.0f}; reply {reply.get('mhz', 0):.0f} MHz;", "; ".join(prompt["reasons"]) or "accepted", flush=True)
if a.short:
    print("\nkind\tengine\tinterval\tn\taccepted\tclock share mean\tmin\tmax\tshown clock min\tGPU C max\tfan min\tfirst token ms min\tmedian\tmax\treasons")
    for kind in ("short", "reply"):
        for which in ("lwie", "splash"):
            for part in ("prompt", "reply"):
                own = [r for r in rows if r["engine"] == which and r["cell"].startswith(kind)]
                v = [r[part] for r in own]; share = [x["clock_share"] for x in v]; t = [1000 * r["ttft_s"] for r in own]
                print(kind, which, part, len(v), sum(x["accepted"] for x in v), f"{statistics.mean(share):.2f}", f"{min(share):.2f}", f"{max(share):.2f}", min((x["mhz_min"] for x in v if "mhz_min" in x), default="-"),
                      max(x.get("gpu_c_max", 0) for x in v), min(x.get("rpm_min", 0) for x in v), *(f"{x:.0f}" for x in (min(t), statistics.median(t), max(t))), sorted({y for x in v for y in x["reasons"]}), sep="\t")
    sys.exit()
print("\nengine\tcell\tn\taccepted\tmean s\tmin\tmax\trange %\ttok/s mean\tmin\tmax")
for which in ("lwie", "splash"):
    for cell in ("code-32k", "code-100k"):
        own = [r for r in rows if r["engine"] == which and r["cell"] == cell]
        if own:
            t, g = [r["ttft_s"] for r in own], [r["tok_s"] for r in own if r["tok_s"]]
            print(which, cell, len(t), sum(r["prompt"]["accepted"] for r in own), f"{statistics.mean(t):.3f}", f"{min(t):.3f}", f"{max(t):.3f}", f"{100 * (max(t) - min(t)) / statistics.mean(t):.2f}",
                  *(f"{x:.1f}" for x in (statistics.mean(g), min(g), max(g))), sep="\t")
