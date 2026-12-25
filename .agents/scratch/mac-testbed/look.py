"""Tables from a folder of constant.sh or of levels.sh. look.py FOLDER [SECONDS]"""
import re, statistics as st, sys
from datetime import datetime
from pathlib import Path

def metrics(path):
    """wall, MHz, share busy, GPU W, CPU W, pressure, from powermetrics"""
    rows, now = [], None
    for l in open(path, errors="replace"):
        if m := re.match(r"\*\*\* Sampled system activity \((.*?)\) \(([\d.]+)ms", l):
            now = {"wall": datetime.strptime(m[1], "%a %b %d %H:%M:%S %Y %z").timestamp()}; rows.append(now)
        elif now is not None:
            for key, pat in (("mhz", r"GPU HW active frequency: ([\d.]+)"), ("busy", r"GPU HW active residency:\s+([\d.]+)"), ("gpu", r"GPU Power: ([\d.]+)"), ("cpu", r"CPU Power: ([\d.]+)"), ("pressure", r"Current pressure level: (\w+)")):
                if m := re.match(pat, l): now[key] = m[1] if key == "pressure" else float(m[1])
    return rows

def sensors(path):
    head, *lines = [l.rstrip("\n").split("\t") for l in open(path)]
    return [{k: float(v) for k, v in zip(head, l) if v} for l in lines]

def med(x): return st.median(x) if x else float("nan")

if __name__ == "__main__":
    folder, step = Path(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 15
    p, s = metrics(folder / "powermetrics.txt"), sensors(folder / "sensors.tsv")
    burns = {}
    for l in open(folder / "burn.tsv"):
        a, w, k, ms = l.split("\t"); burns.setdefault(a, []).append((float(w), k, float(ms)))
    best = {k: min(ms for r in burns.values() for _, kk, ms in r if kk == k) for k in ("alu", "mem")}
    print("phase\tsecond\tMHz\tGPU W\tCPU W\tsystem W\tGPU C max\tfan rpm\talu slower %\tmem slower %\tpressure")
    for name, rows in burns.items():
        t0 = rows[0][0]
        for k in range(int((rows[-1][0] - t0) / step + 0.5)):
            a, b = t0 + k * step, t0 + (k + 1) * step
            pp = [r for r in p if a + 1 < r["wall"] <= b]; ss = [r for r in s if a <= r["wall"] < b]
            slow = [100 * (med([ms for w, kk, ms in rows if a <= w < b and kk == kind]) / best[kind] - 1) for kind in ("alu", "mem")]
            hot = [max([v for q, v in r.items() if q.startswith("Tg")] or [float("nan")]) for r in ss]
            print(name, f"{k*step:.0f}", f"{med([r.get('mhz',0) for r in pp]):.0f}", f"{med([r.get('gpu',0) for r in pp])/1000:.1f}", f"{med([r.get('cpu',0) for r in pp])/1000:.1f}",
                  f"{med([r['PSTR'] for r in ss if 'PSTR' in r]):.0f}", f"{med(hot):.0f}", f"{med([r['F0Ac'] for r in ss if 'F0Ac' in r]):.0f}", *(f"{x:.1f}" for x in slow), "/".join(sorted({r.get("pressure", "?") for r in pp})), sep="\t")
