"""Hold the Mac at one speed while engines are timed, and refuse the runs where it was not.

The GPU slows down when it reaches about 101 C, and macOS raises the fan too late to
prevent it and gives no warning. A `Testbed` holds the fan at its factory maximum, records
the GPU's clock, power and temperature and the fan, and judges each run by them.
Read `benchmarks/steady.md`. macOS only, but for the judgement of records.

  with steady.Testbed(OUT) as bed:
      record = bed.before("lwie-1")           # waits until the Mac meets the conditions
      with bed.during("lwie-1") as run:       # samples go to OUT/lwie-1.samples.jsonl
          ...                                 # one process of one engine
      verdict = run.verdict([(start_ns, end_ns)])  # CLOCK_MONOTONIC, the timed intervals

  python -m tools.steady run OUT LABEL -- COMMAND ...   the same around one command. Exit 3: refused
  python -m tools.steady judge SAMPLES [START_NS END_NS ...]
  python -m tools.steady release                        gives the fan back after a crash
"""
import argparse
import contextlib
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

START_C = 65  # The hottest GPU sensor at the start
HOT_C = 99  # The M5 Pro slows down at 101. With the fan at its maximum it stayed under 98
FAN = 0.97  # Of the factory maximum, with its own ripple of 0.4%
CLOCK = 0.99  # Of the GPU's highest clock, for the mean of an interval: a run loses at most 1% to its clock
FULL = 99  # Percent. A sample below it has pauses, in which the clock may fall by itself
GAP = 3  # Seconds without a sample that leave a hole in the record
HIGH_POWER = "2"
ENGINES = "lwied|serve-native|llama-(server|cli|bench)"  # Anywhere in a command line. pgrep leaves out its own ancestors
FIELDS = {
    "mhz": r"GPU HW active frequency: ([\d.]+) MHz",
    "busy": r"GPU HW active residency:\s+([\d.]+)%",
    "gpu_mw": r"GPU Power: ([\d.]+) mW",
    "cpu_mw": r"CPU Power: ([\d.]+) mW",
    "pressure": r"Current pressure level: (\w+)",
}


class Refused(Exception):
    """The Mac does not meet a condition, so nothing is timed."""


def now():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


def shell(*command):
    return subprocess.run(command, capture_output=True, text=True).stdout.strip()


# Records


def power_samples(lines, clock=now):
    """Samples of `powermetrics`, each as soon as the next one begins or its last field arrives."""
    sample = None
    for line in lines:
        if found := re.match(r"\*\*\* Sampled system activity .*\(([\d.]+)ms elapsed\)", line):
            if sample:
                yield sample
            end = clock()
            sample = {"start_ns": end - round(float(found[1]) * 1e6), "end_ns": end}
        elif sample is not None:
            for name, pattern in FIELDS.items():
                if found := re.match(pattern, line):
                    sample[name] = found[1] if name == "pressure" else float(found[1])
            if line.startswith("GPU HW active residency"):
                sample["top_mhz"] = max(map(float, re.findall(r"([\d.]+) MHz", line)), default=None)
            if FIELDS.keys() <= sample.keys():
                yield sample
                sample = None
    if sample:
        yield sample


def sensor_sample(line):
    at, gpu_c, rpm, most, held, watts = map(float, line.split())
    return {"end_ns": int(at), "gpu_c": gpu_c, "rpm": rpm, "rpm_max": most, "held": bool(held), "system_w": watts}


def overlap(sample, windows):
    return sum(max(0, min(sample["end_ns"], end) - max(sample["start_ns"], start)) for start, end in windows)


def judge(samples, windows=None):
    """Whether the Mac kept its speed during the timed intervals, with the figures that say so."""
    clocks = [row for row in samples if "mhz" in row and row.get("top_mhz")]
    sensors = [row for row in samples if "gpu_c" in row]
    if windows is None:
        windows = [(clocks[0]["start_ns"], clocks[-1]["end_ns"])] if clocks else []
    reasons = []
    inside = [row for row in clocks if overlap(row, windows)]
    hot = [row for row in sensors if any(start <= row["end_ns"] <= end for start, end in windows)]
    # An interval between two sensor samples takes the first after it
    for start, end in windows:
        if not any(start <= row["end_ns"] <= end for row in hot):
            hot += [row for row in sensors if row["end_ns"] > end][:1]
    for name, rows in (("clock", clocks), ("sensor", sensors)):
        for start, end in windows:
            # A sample counts when it ends inside, or first after, the interval
            times = [start, *(row["end_ns"] for row in rows if start < row["end_ns"] < end), end]
            if max(b - a for a, b in zip(times, times[1:])) > GAP * 1e9:
                reasons.append(f"no {name} sample for over {GAP} s")
                break
    if not windows:
        reasons.append("no timed interval")
    # A sample across an edge of an interval also holds what ran beside it. It counts only where a short interval has no other
    # After a pause the clock takes up to half a second to rise, so the first busy sample after one says nothing about heat
    rising = [row for before, row in zip(clocks, clocks[1:]) if before["busy"] < FULL <= row["busy"] and overlap(row, windows)]
    busy = [row for row in inside if row["busy"] >= FULL and row not in rising]
    full = [row for row in busy if overlap(row, windows) == row["end_ns"] - row["start_ns"]] or busy
    weight = sum(row["end_ns"] - row["start_ns"] for row in full)
    length = sum(end - start for start, end in windows)
    # A reply or a short interval has few busy samples or none. The temperature and the fan then speak alone, and `clock_share` says so
    found = {"busy_s": weight / 1e9, "samples": len(inside), "clock_share": sum(overlap(row, windows) for row in full) / length if length else 0, "rising_s": sum(overlap(row, windows) for row in rising) / 1e9}
    if weight:
        found |= {
            "mhz": sum(row["mhz"] * (row["end_ns"] - row["start_ns"]) for row in full) / weight,
            "mhz_min": min(row["mhz"] for row in full),
            "mhz_top": full[0]["top_mhz"],
            "slow_share": sum(row["end_ns"] - row["start_ns"] for row in full if row["mhz"] < CLOCK * row["top_mhz"]) / weight,
            "gpu_w": sum(row.get("gpu_mw", 0) * (row["end_ns"] - row["start_ns"]) for row in full) / weight / 1000,
        }
        if found["mhz"] < CLOCK * found["mhz_top"]:
            reasons.append(f"the GPU ran at {found['mhz']:.0f} of {found['mhz_top']:.0f} MHz")
    if hot:
        found |= {"gpu_c_max": max(row["gpu_c"] for row in hot), "rpm_min": min(row["rpm"] for row in hot), "system_w_max": max(row["system_w"] for row in hot)}
        if found["gpu_c_max"] > HOT_C:
            reasons.append(f"the GPU reached {found['gpu_c_max']:.0f} C")
        if any(row["rpm"] < FAN * row["rpm_max"] for row in hot):
            reasons.append(f"the fan fell to {found['rpm_min']:.0f} rpm")
    elif windows:
        reasons.append("no sensor sample at or after the timed interval")
    return {"accepted": not reasons, "reasons": reasons, **found}


def not_ready(sensor, state):
    """What keeps a run from starting, as (what time can cure, what it cannot)."""
    wait, never = [], []
    if sensor is None:
        wait.append("no sensor sample yet")
    else:
        if sensor["rpm"] < FAN * sensor["rpm_max"] or not sensor["held"]:
            wait.append(f"the fan turns at {sensor['rpm']:.0f} of {sensor['rpm_max']:.0f} rpm")
        if sensor["gpu_c"] > START_C:
            wait.append(f"the GPU is at {sensor['gpu_c']:.0f} C")
    if state["energy_mode"] != HIGH_POWER:
        never.append(f"the energy mode is {state['energy_mode']} and not {HIGH_POWER} (High Power)")
    if "AC Power" not in state["power"]:
        never.append("the Mac runs on battery")
    if state["engines"]:
        never.append(f"another engine runs: {state['engines']}")
    if state["disturbing"]:
        wait.append(f"other work runs: {state['disturbing']}")
    return wait, never


# The machine


def machine():
    """The settings and the other work of the Mac."""
    mode = re.search(r"^\s*powermode\s+(\d)", shell("pmset", "-g", "custom"), re.M)
    rows = [line.split(None, 2) for line in shell("ps", "-axo", "pid=,%cpu=,comm=", "-r").splitlines()[:8]]
    busiest = [[int(pid), float(share), name.rpartition("/")[2]] for pid, share, name in rows]
    return {
        "energy_mode": mode and mode[1],
        "power": shell("pmset", "-g", "batt").partition("\n")[0],
        "engines": shell("pgrep", "-fl", ENGINES),
        "disturbing": ", ".join(f"{name} {share:.0f}%" for _, share, name in busiest if share > 60),
        "busiest": busiest,
        "swap": shell("sysctl", "-n", "vm.swapusage"),
        "load": shell("sysctl", "-n", "vm.loadavg"),
    }


class Run:
    """The samples of one process, from `Testbed.during`."""

    def __init__(self, path, errors=()):
        self.path, self.errors, self.samples, self.start_ns, self.end_ns = path, errors, [], now(), None

    def verdict(self, windows=None):
        """Judges the timed intervals, or everything between the start and the end."""
        found = judge(self.samples, windows or [(self.start_ns, self.end_ns or now())])
        found["reasons"] += [f"the samples could not be read: {error}" for error in self.errors]
        found["accepted"] = not found["reasons"]
        self.path.with_suffix("").with_suffix(".verdict.json").write_text(json.dumps(found, indent=2) + "\n")
        return found


class Testbed:
    """Holds the fan at its maximum from the first line of a `with` to its end, and samples all the time."""

    def __init__(self, out, settle=300):
        self.out, self.settle, self.latest, self.children, self.sinks, self.errors = Path(out), settle, None, [], [], []
        self.last = None  # The run before: its label and its end
        self.lock = threading.Lock()

    def __enter__(self):
        if sys.platform != "darwin":
            raise Refused("steady.py reads the sensors of a Mac")
        if subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode:
            raise Refused("the fan and powermetrics need sudo without a password")
        self.out.mkdir(parents=True, exist_ok=True)
        self.folder = tempfile.TemporaryDirectory(prefix="steady-")
        self.program = build(Path(self.folder.name))
        try:
            fan = self.spawn("sudo", "-n", self.program, "fan")
            if not (held := fan.stdout.readline()).startswith("held"):
                raise Refused(f"the fan is not ours: {held}{fan.stderr.read()}")
            self.follow(self.spawn(self.program, "sensors"), lambda lines: map(sensor_sample, lines))
            power = ["powermetrics", "--samplers", "gpu_power,cpu_power,thermal", "-i", "500", "-b", "1"]
            self.follow(self.spawn("sudo", "-n", *power), power_samples)
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        try:
            for child in self.children:
                with contextlib.suppress(OSError):
                    child.stdin.close()
            for child in self.children:
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:  # powermetrics does not read its input
                    for pid in shell("pgrep", "-P", str(child.pid)).split():
                        subprocess.run(["sudo", "-n", "kill", "-TERM", pid])
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        child.wait(timeout=20)
        finally:
            subprocess.run(["sudo", "-n", self.program, "release"], capture_output=True)
            self.folder.cleanup()

    def spawn(self, *command):
        child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
        self.children.append(child)
        return child

    def follow(self, child, parse):
        def read():
            try:
                for sample in parse(child.stdout):
                    self.keep(sample)
            except ValueError as error:
                self.errors.append(repr(error))

        threading.Thread(target=read, daemon=True).start()
        threading.Thread(target=child.stderr.read, daemon=True).start()

    def keep(self, sample):
        with self.lock:
            if "gpu_c" in sample:
                self.latest = sample
            for sink in self.sinks:
                sink(sample)

    def before(self, label):
        """Waits until a run can start and returns how the Mac is. Raises Refused where waiting does not help."""
        asked = now()
        while True:
            sensor, state = self.latest, machine()
            wait, never = not_ready(sensor, state)
            if sensor and now() - sensor["end_ns"] > GAP * 1e9:
                never.append("the sensors stopped")
            never += [f"the samples could not be read: {error}" for error in self.errors]
            if never or wait and now() - asked > self.settle * 1e9:
                raise Refused("; ".join(never + wait))
            if not wait:
                break
            time.sleep(1)
        ran, ended = self.last or (None, None)
        record = {
            "label": label, "wall": time.time(), "at_ns": now(), "waited_s": (now() - asked) / 1e9,
            "after": ran, "rested_s": ended and (now() - ended) / 1e9, **sensor, **state,
        }
        (self.out / f"{label}.before.json").write_text(json.dumps(record, indent=2) + "\n")
        return record

    @contextlib.contextmanager
    def during(self, label):
        """Keeps every sample from here to the end of the block in a file."""
        run = Run(self.out / f"{label}.samples.jsonl", self.errors)
        with run.path.open("w", encoding="utf-8", buffering=1) as file:
            def sink(sample):
                run.samples.append(sample)
                file.write(json.dumps(sample) + "\n")

            with self.lock:
                self.sinks.append(sink)
            try:
                yield run
            finally:
                run.end_ns = now()
                time.sleep(1.1)  # The samples that hold the end arrive after it
                with self.lock:
                    self.sinks.remove(sink)
                self.last = (label, run.end_ns)


def build(folder):
    program = folder / "steady"
    subprocess.run(["clang", "-O2", "-o", str(program), str(Path(__file__).with_name("steady.c")), "-framework", "IOKit"], check=True)
    return str(program)


# Commands


def around(args):
    with Testbed(args.out) as bed:
        record = bed.before(args.label)
        with bed.during(args.label) as run:
            code = subprocess.run(args.command).returncode
        verdict = run.verdict()
    print(json.dumps({"rested_s": record["rested_s"], "started_c": record["gpu_c"], **verdict}), file=sys.stderr)
    return code or (0 if verdict["accepted"] else 3)


def rejudge(args):
    if len(args.edges) % 2:
        raise SystemExit("each interval needs a start and an end")
    samples = [json.loads(line) for line in args.samples.read_text().splitlines()]
    verdict = judge(samples, list(zip(args.edges[::2], args.edges[1::2])) or None)
    print(json.dumps(verdict, indent=2))
    return 0 if verdict["accepted"] else 3


def release(_):
    with tempfile.TemporaryDirectory() as folder:
        return subprocess.run(["sudo", "-n", build(Path(folder)), "release"]).returncode


def main(words=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    one = commands.add_parser("run")
    one.add_argument("out", type=Path)
    one.add_argument("label")
    one.add_argument("command", nargs="+")
    one.set_defaults(go=around)
    one = commands.add_parser("judge")
    one.add_argument("samples", type=Path)
    one.add_argument("edges", type=int, nargs="*")
    one.set_defaults(go=rejudge)
    commands.add_parser("release").set_defaults(go=release)
    args = parser.parse_args(words)
    try:
        return args.go(args)
    except Refused as error:
        print("refused:", error, file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
