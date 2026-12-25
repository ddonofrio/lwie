"""One line per prompt of prompts.py, with the clock, power, temperature and fan while it ran, then the spread of each block. look_prompts.py FOLDER"""
import statistics as st, sys
from pathlib import Path
from look import med, metrics, sensors
folder = Path(sys.argv[1])
p, s = metrics(folder / "powermetrics.txt") if (folder / "powermetrics.txt").exists() else [], sensors(folder / "sensors.tsv")
print("block\tn\tengine\trested\tfirst token s\tMHz\tGPU W start\tGPU W end\tsystem W\tGPU C start\tmax\tfan start\tend\tpressure")
blocks = {}
for l in list(open(folder / "visits.tsv"))[1:]:
    b, n, e, r, w, t = l.split("\t"); w, t = float(w), float(t)
    pp = [x for x in p if w + 1.5 < x["wall"] <= w + t]; ss = [x for x in s if w - 1.5 <= x["wall"] <= w + t]
    hot = [max(v for k, v in x.items() if k.startswith("Tg")) for x in ss]; rpm = [x["F0Ac"] for x in ss]
    print(b, n, e, r, f"{t:.3f}", f"{st.mean([x['mhz'] for x in pp] or [0]):.0f}", f"{med([x['gpu'] for x in pp[:3]])/1000:.0f}", f"{med([x['gpu'] for x in pp[-3:]])/1000:.0f}", f"{med([x['PSTR'] for x in ss]):.0f}",
          f"{hot[0]:.0f}", f"{max(hot):.0f}", f"{rpm[0]:.0f}", f"{rpm[-1]:.0f}", "/".join(sorted({x.get('pressure', '?') for x in pp})), sep="\t")
    blocks.setdefault((b, e), []).append(t)
print("\nblock\tengine\tn\tmean\tmin\tmax\trange %")
for (b, e), x in blocks.items():
    print(b, e, len(x), f"{st.mean(x):.3f}", min(x), max(x), f"{100*(max(x)-min(x))/st.mean(x):.1f}", sep="\t")
