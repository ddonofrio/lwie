"""First token of one 32,000-token prompt, again and again, in several states of the Mac.

  PYTHONPATH=TOOLS/benchmarks python -B prompts.py OUT --lwied F --module F --model F --splash DIR --prompts F --draft DIR [--minutes 57]

OUT is new. It needs smc and smcfan beside this file, and sudo without a password. It puts the energy mode and the fan back
at the end, also when it fails or is stopped. No shell command may name the service.
"""
import argparse, json, signal, subprocess, sys, time
from pathlib import Path
from tools import splash, versus

HERE = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("out", type=Path)
for name in ("lwied", "module", "model", "splash", "prompts", "draft"):
    p.add_argument("--" + name, type=Path, required=True)
p.add_argument("--minutes", type=float, default=80)
p.add_argument("--usual-only", action="store_true", help="change no setting and use no sudo, so there is no clock or GPU power")
p.add_argument("--only", nargs=2, metavar=("NAME", "COUNT"), help="this many prompts back to back in the state that the Mac is in, with the clock, and no setting changed")
p.add_argument("--prompt", default="code-32k")
a = p.parse_args()
a.out.mkdir(parents=True)
a.set, a.port, a.profiles = [f"draft={a.draft}", "prefix_snapshots=0"], 18431, None
began = time.monotonic()
text = json.loads(a.prompts.read_text())[a.prompt]
plan = {"splash_slots": 6614}
sudo = ["sudo", "-n"]
left = lambda: a.minutes * 60 - (time.monotonic() - began)


def out(*c):
    return subprocess.run(c, capture_output=True, text=True).stdout


def say(*words):
    line = " ".join(map(str, (f"{time.time():.1f}", *words)))
    print(line, flush=True)
    with (a.out / "log.txt").open("a") as f:
        f.write(line + "\n")


def mode():
    return next((l.split()[1] for l in out("pmset", "-g", "custom").splitlines() if l.split()[:1] == ["powermode"]), None)


def set_mode(value):
    subprocess.run([*sudo, "pmset", "-a", "powermode", value], check=True)
    say("energy mode", mode())


class Fan:
    held = None

    def hold(self, seconds=1500):
        self.held = subprocess.Popen([*sudo, str(HERE / "smcfan"), "fan-max", str(seconds)], stdout=(a.out / "fan.txt").open("a"), stderr=subprocess.STDOUT)
        say("fan held at its maximum")

    def free(self):
        if self.held:
            for pid in out("pgrep", "-P", str(self.held.pid)).split():
                subprocess.run([*sudo, "kill", "-TERM", pid])
            self.held.wait(timeout=20)
            self.held = None
        say("fan:", out(*sudo, str(HERE / "smcfan"), "fan-auto").strip())


fan, engine, before = Fan(), None, mode()
visits = (a.out / "visits.tsv").open("w")
visits.write("block\tnumber\tengine\trested_s\twall_start\tfirst_token_s\n")
ended = time.time()


def start(which="lwie"):
    global engine, pids, model
    stop()
    engine = (versus.Lwie if which == "lwie" else versus.Splash)(a, plan)
    pids, _ = engine.start(a.out / f"{which}.log")
    splash.BASE = engine.base
    model = splash.call("/v1/models")["data"][0]["id"]
    say("started", which)


def stop():
    global engine
    if engine:
        engine.stop()
        engine = None


def prompt(block, number, rest=0):
    """One prompt. The rest counts from the end of the one before."""
    global ended
    time.sleep(max(0, ended + rest - time.time()))
    at, is_splash = time.time(), isinstance(engine, versus.Splash)
    row = splash.visit(model, pids, "D", a.prompt, text, 1, sampling=False, splash=is_splash, details=False)
    rested, ended = at - ended, time.time()
    if row["error"] or "cached prompt tokens" in row["problems"] or "ttft_s" not in row:
        raise SystemExit(f"a prompt failed: {row['error']} {row['problems']}")
    visits.write(f"{block}\t{number}\t{'splash' if is_splash else 'lwie'}\t{rested:.1f}\t{at:.1f}\t{row['ttft_s']:.3f}\n"); visits.flush()
    say(block, number, f"rested {rested:.0f} s, first token {row['ttft_s']:.3f} s")


def series(block, count, rest=0, first=None):
    for k in range(count):
        prompt(block, k, first if first is not None and k == 0 else rest)


def ladder(state):
    """Three prompts behind each rest. The Mac is warm from the block before."""
    for rest in (15, 30, 60, 120):
        series(f"{state}-after-{rest}", 3, first=rest)


def run():
    prompt("discarded", 0); prompt("discarded", 1)
    if a.only:
        return series(a.only[0], int(a.only[1]))
    series("usual-row", 10)  # Back to back until it settles
    if a.usual_only:
        return ladder("usual")
    fan.hold(2400)
    series("fan-row", 14)  # The same load goes on, so only the fan changes
    ladder("fan")
    series("fan-rest-15", 6, rest=15)
    fan.free()
    series("usual-row-2", 8)
    ladder("usual")
    if left() > 1300:
        series("usual-again", 5, first=120)
    if left() > 1100:
        series("usual-rest-60", 5, rest=60)
    if left() > 700 and before:
        set_mode("1"); series("low-row", 6, first=60)
        set_mode("0"); series("automatic-row", 5, first=60)
        set_mode(before)
    if left() > 420:
        fan.hold(400); time.sleep(30)
        for turn, which in enumerate(("splash", "lwie", "splash", "lwie")):
            if left() < 110:
                break
            start(which)
            prompt("fan-engines-discarded", turn, 5); prompt("fan-engines", turn, 15); prompt("fan-engines", turn, 15)


def end(*_):
    raise SystemExit("stopped")


signal.signal(signal.SIGTERM, end); signal.signal(signal.SIGHUP, end)
if not a.usual_only and subprocess.run([*sudo, "true"], capture_output=True).returncode:
    raise SystemExit("no sudo without a password")
if others := splash.shell("pgrep -fl 'lwied|serve-native' | grep -v prompts.py"):
    raise SystemExit(f"another engine runs: {others}")
say("energy mode before", before)
power = None if a.usual_only else subprocess.Popen([*sudo, "powermetrics", "--samplers", "gpu_power,cpu_power,thermal", "-i", "1000"], stdout=(a.out / "powermetrics.txt").open("w"), stderr=subprocess.STDOUT)
watch = subprocess.Popen([str(HERE / "smc"), "watch", str(a.out / "sensors.tsv")])
try:
    start()
    run()
finally:
    for step in (stop,) if a.usual_only or a.only else (stop, fan.free, lambda: before and mode() != before and set_mode(before)):
        try:
            step()
        except Exception as error:
            say("COULD NOT PUT BACK", repr(error))
    for pid in out("pgrep", "-P", str(power.pid)).split() if power else ():
        subprocess.run([*sudo, "kill", "-TERM", pid])
    watch.terminate()
    time.sleep(4)
    say("at the end: energy mode", mode(), out(str(HERE / "smc"), "read").split("TCMb")[0].replace("\n", ", "))
    say("still running:", out("pgrep", "-l", "powermetrics|smcfan").strip() or "nothing")
