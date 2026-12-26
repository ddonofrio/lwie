"""The Mac turn of issue 189 on the steady testbed (benchmarks/steady.md), about 50 minutes.

    turn.py WORK OUT TEXTS LONG [LABEL ...]

WORK: the tree. TEXTS: what texts.py wrote. LONG: the text of issue 92. LABEL: only
these runs again, for a refused one; they write to LABEL-again. README.md has the rules, fixed before the run."""
import json, subprocess, sys, time
from pathlib import Path

work, out, texts, long = (Path(one).resolve() for one in sys.argv[1:5])
only = sys.argv[5:]
sys.path.insert(0, str(Path(__file__).resolve().parent))  # The tree is older than the testbed
from tools import steady

MODEL = "/Users/diego/code/splash/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
DRAFT = "/Users/diego/code/lwie/.build/qwen4-drafts-evidence/incoai"
compute = work / "modules/apple-m5-pro/qwen4/compute"
examples = compute / "target/release/examples"
LENGTHS = (8000, 32000, 97000)


def prices():
    """What a further row takes more than at 1,000 tokens, with every expert in memory."""
    found = {}
    again = out / "lengths-again.out"
    for line in (again if again.exists() else out / "lengths.out").read_text().splitlines():
        if line.startswith("row\t"):
            _, tokens, rows, reading, median, *_ = line.split("\t")
            if reading == "1":
                found.setdefault(int(tokens), []).append((int(rows), float(median)))

    def slope(points):
        x, y = (sum(values) / len(points) for values in zip(*points))
        return sum((a - x) * (b - y) for a, b in points) / sum((a - x) ** 2 for a, _ in points)

    slopes = {tokens: slope(points) for tokens, points in found.items()}
    near = lambda length: [value for tokens, value in slopes.items() if length <= tokens < length * 1.2]
    base = sum(near(1000)) / len(near(1000))
    more = [max(0, sum(near(length)) / len(near(length)) - base) for length in LENGTHS]
    # The table never falls as the text grows
    more = [max(more[: index + 1]) for index in range(len(more))]
    (out / "prices.json").write_text(json.dumps({"slopes": slopes, "more": more}, indent=2) + "\n")
    return ",".join(f"{price:.3f}" for price in more)


def speculate(name, visits, arms, *more):
    return [examples / "speculate", MODEL, DRAFT, texts / name, "512", "--arms", arms, "--visits", visits, "--longer", prices(), *more]


VISITS = "4,4,4,5,5,5,7,7,7"
NEW, OLD = "1x4+3", "1x4+3o"
RUNS = {
    "lengths": lambda: [examples / "long_context", MODEL, long, "--rows", "1,2,4,8", "--passes", "64",
                        "--at", "1000,2100,8000,9000,32000,33000,97000,98000"],
    "pairs-1": lambda: speculate("long.txt", VISITS, f"{NEW},{OLD}"),
    "pairs-2": lambda: speculate("long.txt", VISITS, f"{OLD},{NEW}"),
    "small": lambda: speculate("short.txt", "8", f"{NEW},{OLD}", "--slots", "6614"),
    "pairs-3": lambda: speculate("long.txt", VISITS, f"{OLD},{NEW}"),
    "pairs-4": lambda: speculate("long.txt", VISITS, f"{NEW},{OLD}"),
}


def once(bed, label):
    timed = label != "lengths"
    command = [str(word) for word in RUNS[label]()]
    if only:
        label += "-again"
        assert not (out / f"{label}.out").exists(), label
    bed.before(label)
    clock = time.time() - steady.now() / 1e9
    with bed.during(label) as run, open(out / f"{label}.out", "w") as file, open(out / f"{label}.err", "w") as errors:
        subprocess.run(command, check=True, cwd=compute, stdout=file, stderr=errors)
    # The replies are the timed intervals. The lengths count whole
    replies = [json.loads(line) for line in (out / f"{label}.out").read_text().splitlines()] if timed else []
    edges = [tuple(round((reply[edge] - clock) * 1e9) for edge in ("began", "ended")) for reply in replies]
    verdict = run.verdict(edges or None)
    print(time.strftime("%H:%M:%S"), label, "accepted" if verdict["accepted"] else "REFUSED", json.dumps(verdict), flush=True)


out.mkdir(parents=True, exist_ok=True)
with steady.Testbed(out) as bed:
    for label in only or RUNS:
        once(bed, label)
