"""Whether `lwie_details` costs speed: two processes of LWIE whose visits ask for it in turn. details.py OUT --lwied ... """
import argparse
import json
import statistics
from pathlib import Path

from tools import splash, steady, versus

parser = argparse.ArgumentParser()
parser.add_argument("out", type=Path)
for name in ("lwied", "module", "model", "prompts"):
    parser.add_argument(f"--{name}", type=Path, required=True)
parser.add_argument("--set", action="append", default=[])
args = parser.parse_args()
args.port, args.profiles = 8124, None
args.out.mkdir(parents=True)
prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
server, rows = versus.Lwie(args, {}), []
splash.BASE = server.base
with steady.Testbed(args.out / "testbed") as bed, (args.out / "visits.jsonl").open("w", encoding="utf-8") as file:
    for process in ("details-1", "details-2"):
        bed.before(process)
        before = splash.shell("sysctl -n vm.swapusage")
        with bed.during(process) as held:
            try:
                pids, _ = server.start(args.out / f"{process}.log")
                for one in splash.order([("L", "prose"), ("G", "prose")], 8):
                    row, = splash.measure(file, [one], prompts, process, pids, 1024, "on", 1, False, "alternate", engine="lwie", stage="details")
                    if one[0] != "warm-up":
                        verdict = versus.judged(held, row)
                        rows.append((row, verdict["accepted"]))
                        if not verdict["accepted"]:
                            print("not steady:", verdict["reasons"], flush=True)
            finally:
                after = splash.shell("sysctl -n vm.swapusage")
                server.stop()
                with (args.out / "processes.jsonl").open("a", encoding="utf-8") as notes:
                    notes.write(json.dumps({"process": process, "swap": [before, after]}) + "\n")
for series in "LG":
    for details in (True, False):
        own = [row["tok_s"] for row, steadily in rows if steadily and row["series"] == series and bool(row["details"]) == details]
        print(series, "with details" if details else "without", len(own), f"median {statistics.median(own):.1f}, mean {statistics.mean(own):.1f}, sd {statistics.stdev(own):.1f} tokens/s")
