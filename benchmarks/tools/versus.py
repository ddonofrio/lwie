"""Compare LWIE with Splash on Qwen4 in one session, as issue #95 plans it.

One engine is loaded at a time, in alternating processes, and `splash.py` measures
both with the same client. Every visit is kept. macOS only, but for `report`.

  run OUT --plan FILE --prompts FILE ...     the visits of a plan. Run it again to continue
  fidelity OUT --reference DIR ...           the reference texts through the passes of the L visits
  report OUT --plan FILE --bets FILE --to DIR   tables, acceptance and one line per visit
"""
import argparse
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import fidelity as protocol
from tools import splash, versus_report

GIB = 1 << 30
ENGINES = ("splash", "lwie")
OVERRIDES = ("VISION", "CONTEXT", "DRAFT", "SPLASH_PORT")  # What serve.sh reads. The launch sets none
CHECK_TOKENS = 256
STARTUP = 900  # Seconds. A first load reads the whole model


class Refused(Exception):
    """A condition of the comparison does not hold, so nothing is measured."""


# Engines


def answers(base):
    """Whether something serves at this address."""
    host, port = base.split("//")[1].split(":")
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex((host, int(port))) == 0


def wait(ready, process, log, limit=STARTUP):
    start = time.monotonic()
    while not ready():
        if process.poll() is not None:
            raise Refused(f"The engine ended while it loaded, read {log}")
        if time.monotonic() - start > limit:
            raise Refused(f"The engine is not ready after {limit} s, read {log}")
        time.sleep(0.25)


class Engine:
    """A server that this program started. It stops that one and no other."""

    process = None

    def spawn(self, command, log, **options):
        self.log = log
        with log.open("ab") as file:
            self.process = subprocess.Popen(command, stdout=file, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, **options)

    def stop(self):
        if self.process is None:
            return
        for sign, limit in ((signal.SIGTERM, 90), (signal.SIGKILL, 30)):
            try:
                os.killpg(self.process.pid, sign)
            except ProcessLookupError:
                break
            try:
                self.process.wait(timeout=limit)
                break
            except subprocess.TimeoutExpired:
                continue
        deadline = time.monotonic() + 30
        while answers(self.base):
            if time.monotonic() > deadline:
                raise Refused(f"{self.base} still answers after its engine was stopped")
            time.sleep(0.25)


class Splash(Engine):
    base = splash.BASE

    def __init__(self, args, plan):
        self.folder, self.slots = args.splash, plan["splash_slots"]

    def identity(self):
        return {"commit": commit(self.folder), "serve_sh_sha256": protocol.digest(self.folder / "serve.sh")}

    def start(self, log):
        """Launch with nothing overridden, and read the size of its store from its log."""
        env = {name: value for name, value in os.environ.items() if name not in OVERRIDES}
        self.spawn(["./serve.sh"], log, cwd=self.folder, env=env)
        wait(lambda: serves(self.base), self.process, log)
        slots = slots_in(log.read_text(errors="replace"))
        if self.slots not in slots:
            raise Refused(f"Splash's log names {sorted(slots)} slots and not {self.slots}, read {log}. Free disk space decides it")
        status = self.report()
        return splash.tree(status["instance"]["pid"]), {"slots": self.slots, "status": status}

    def report(self):
        return splash.call("/status")


class Lwie(Engine):
    def __init__(self, args, plan):
        self.args = args
        self.base = f"http://127.0.0.1:{args.port}"

    def identity(self):
        args = self.args
        return {"commit": commit(Path(__file__).parent), "lwied_sha256": protocol.digest(args.lwied), "module_sha256": protocol.digest(args.module),
                "model": str(args.model), "settings": settings(args.set)}

    def start(self, log):
        # A short path, because the control socket lies in it.
        self.home = Path(tempfile.mkdtemp(prefix="lwie-versus-", dir="/tmp"))
        (self.home / "config.json").write_text(json.dumps({"listen": f"127.0.0.1:{self.args.port}", "embeddings": {"enabled": False}}))
        env = {**os.environ, "LWIE_HOME": str(self.home), "LWIE_MODULE_PATH": str(self.args.module), "LWIE_PROFILE_DIR": str(self.args.profiles)}
        env.pop("LWIE_API_KEY", None)
        self.spawn([str(self.args.lwied)], log, cwd=self.home, env=env)
        wait((self.home / "control.sock").exists, self.process, log)
        loaded = self.control("load", path=str(self.args.model), settings=settings(self.args.set))
        wait(lambda: serves(self.base), self.process, log)
        return splash.tree(self.process.pid), {"loaded": loaded, "status": self.report()}

    def stop(self):
        super().stop()
        shutil.rmtree(self.home, ignore_errors=True)

    def control(self, op, **fields):
        with socket.socket(socket.AF_UNIX) as link:
            link.settimeout(STARTUP)
            link.connect(str(self.home / "control.sock"))
            link.sendall((json.dumps({**fields, "op": op}) + "\n").encode())
            with link.makefile("rb") as replies:
                reply = json.loads(replies.readline())
        if "result" not in reply:
            raise Refused(f"lwied refused to {op}: {reply.get('error')}")
        return reply["result"]

    def report(self):
        return self.control("status")


def serves(base):
    """Points the client at an engine, and says whether it has a model."""
    splash.BASE = base
    try:
        return bool(splash.call("/v1/models", timeout=5)["data"])
    except (OSError, ValueError, KeyError):
        return False


def slots_in(log):
    """Every number of slots that a log names. Splash prints the size of its expert store at the start."""
    return {int(number.replace(",", "")) for number in re.findall(r"\b(\d[\d,]*) slots\b", log)}


def settings(pairs):
    """`key=value` pairs, with the values as JSON where they are."""
    found = {}
    for pair in pairs:
        name, _, value = pair.partition("=")
        try:
            found[name] = json.loads(value)
        except ValueError:
            found[name] = value
    return found


def commit(folder):
    out = subprocess.run(["git", "-C", str(folder), "describe", "--always", "--dirty", "--abbrev=40"], capture_output=True, text=True)
    return out.stdout.strip() or None


# Checks


def clear(plan, folder, bases):
    """The state of the machine before an engine starts. Refuses where the comparison would not be fair."""
    free = shutil.disk_usage(folder).free
    if free < plan["free_disk_gib"] * GIB:
        raise Refused(f"{free / GIB:.1f} GiB of disk are free, and Splash needs {plan['free_disk_gib']} for its usual store")
    if busy := [base for base in bases if answers(base)]:
        raise Refused(f"{', '.join(busy)} already answers. Stop that engine first")
    if others := splash.shell("pgrep -fl 'lwied|serve-native'"):
        raise Refused(f"Another engine runs:\n{others}")
    return {"free_disk_bytes": free, "swap_bytes": versus_report.swap_bytes(splash.shell("sysctl -n vm.swapusage")), "machine": splash.host([], splash=False)}


def independent(engine, visits):
    """What keeps two visits of one prompt from being two independent replies."""
    one, other = visits
    found = [problem for visit in visits for problem in visit["problems"] if "output tokens" not in problem]
    if any("seed" in json.loads(visit["request_body"]) for visit in visits):
        found.append("a request carries a seed")
    if one["reasoning"] + one["text"] == other["reasoning"] + other["text"]:
        found.append("both replies have the same text")
    if engine == "lwie":  # Splash draws a seed for each request and does not report it
        seeds = [visit["result"].get("seed") for visit in visits]
        if None in seeds:
            found.append("no seed is reported")
        elif seeds[0] == seeds[1]:
            found.append(f"both replies have the seed {seeds[0]}")
        if not all(visit["result"].get("passes") for visit in visits):
            found.append("the passes of a reply are not reported")
    return found


# Runs


def schedule(engines, stage):
    """The processes of a stage in order, as (name, stage, engine)."""
    return [(f"{stage}-{engine}-{engines[:place + 1].count(engine)}", stage, engine) for place, engine in enumerate(engines)]


def lines(path):
    return list(versus_report.lines(path)) if path.exists() else []


def drive(engine, name, stage, chosen, plan, prompts, args, first):
    """One process of an engine: its checks, its start, its visits and its end."""
    out, processes = args.out / "visits.jsonl", args.out / "processes.jsonl"
    before = clear(plan, args.out, args.bases)
    tries = sum(row["process"].split("~")[0] == name for row in lines(processes) if row["event"] == "start")
    process = f"{name}~{tries + 1}" if tries else name
    row = {"process": process, "engine": engine, "stage": stage, "before": before}

    def note(event, **more):
        with processes.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"event": event, **row, **more, "wall": time.time()}) + "\n")

    server = args.engines[engine]
    note("start", identity=server.identity())
    log = args.out / "logs" / f"{process}.log"
    log.parent.mkdir(exist_ok=True)
    try:
        started = time.monotonic()
        pids, state = server.start(log)
        load = time.monotonic() - started
        cells = [tuple(cell.split(":")) for cell in chosen["cells"]]
        common = {"sampler": args.sampler, "pause": args.pause, "splash": engine == "splash", "engine": engine, "stage": stage}
        with out.open("a", encoding="utf-8") as file:
            found = None
            if first:
                pair = splash.measure(file, [("check", "L", cells[0][1])] * 2, prompts, process, pids, min(CHECK_TOKENS, plan["tokens"]), **common)
                found = independent(engine, pair)
                if found:
                    raise Refused(f"Two visits of one prompt are not independent in {engine}: {'; '.join(found)}")
            splash.measure(file, splash.order(cells, chosen["rounds"], rotate=chosen["rotate"]), prompts, process, pids, plan["tokens"], **common)
        after = versus_report.swap_bytes(splash.shell("sysctl -n vm.swapusage"))
        note("end", load_s=load, started=state, ended=server.report(), swap_after_bytes=after, checked=found)
    except BaseException as error:
        note("failed", reason=repr(error))
        raise
    finally:
        server.stop()


def run(args):
    plan = json.loads(args.plan.read_text())
    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    args.engines = {"splash": Splash(args, plan), "lwie": Lwie(args, plan)}
    args.bases = [engine.base for engine in args.engines.values()]
    copy = args.out / "plan.json"
    if copy.exists() and json.loads(copy.read_text()) != plan:
        raise Refused(f"{copy} holds another plan. Start a new folder")
    copy.write_text(json.dumps(plan, indent=2) + "\n")
    done = {row["process"].split("~")[0]: row["engine"] for row in lines(args.out / "processes.jsonl") if row["event"] == "end"}

    def make(processes, chosen):
        for name, stage, engine in processes:
            if name in done:
                print(name, "is done", flush=True)
                continue
            drive(engine, name, stage, chosen, plan, prompts, args, first=engine not in done.values())
            done[name] = engine

    for stage in args.stages or plan["stages"]:
        make(schedule(plan["stages"][stage]["processes"], stage), plan["stages"][stage])
        if stage == "main" and "extension" in plan:
            extend(args.out, plan, make)
    return 0


def extend(out, plan, make):
    """Adds blocks of processes for the prompts of series L whose interval is still too wide.

    It sees the widths and never the difference, so who is ahead cannot decide it. The
    limit is the number of blocks in the plan. Each decision is written before its visits.
    """
    path = out / "extension.jsonl"
    taken = lines(path)
    for number, engines in enumerate(plan["extension"]["blocks"], 1):
        if number > len(taken):
            widths = versus_report.half_widths(versus_report.read(out)[0])
            decision = {"block": number, "half_widths_tok_s": widths, "wide": wide(widths, plan["extension"]["half_width_tok_s"])}
            with path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(decision) + "\n")
            taken.append(decision)
        chosen = taken[number - 1]["wide"]
        if not chosen:
            break
        main = plan["stages"]["main"]
        make(schedule(engines, f"extra{number}"), {**main, "cells": with_neighbors(main["cells"], chosen), "rotate": False})


def wide(widths, most):
    return [prompt for prompt, width in widths.items() if width is not None and width > most[prompt]]


def with_neighbors(cells, prompts):
    """Each L cell of these prompts behind the cell that it follows in the main stage, which leaves the same experts in memory."""
    found = []
    for prompt in prompts:
        place = cells.index(f"L:{prompt}")
        found += [cells[place - 1], cells[place]]
    return found


# Fidelity


def replays(visits, texts, count):
    """`count` files of passes. Each has one L visit for each text, taken from other processes in turn."""
    found = []
    for turn in range(count):
        chosen = []
        for index, text in enumerate(texts):
            name = text["name"].removeprefix("g-")
            of = {}
            for visit in visits:
                if visit["prompt"] == name:
                    of.setdefault(visit["process"], []).append(visit)
            if not of:
                raise Refused(f"No L visit of LWIE to {name} has passes")
            own = list(of.values())[turn % len(of)]
            place = turn // len(of)
            if place >= len(own):
                raise Refused(f"{name} has too few visits for {count} replays")
            chosen.append((index, own[place]))
        found.append(chosen)
    return found


def sizes(table):
    """The positions that passes of each size scored, as `plain_step score` prints them."""
    rows = table.partition("rows of the pass\tscored positions\n")[2].splitlines()
    pairs = [row.split("\t") for row in rows]
    return {int(pair[0]): int(pair[1]) for pair in pairs if len(pair) == 2 and all(part.isdigit() for part in pair)}


def fidelity(args):
    """Score the reference texts through what the engine did, and compare each dump with Splash's."""
    finished = {row["process"] for row in lines(args.out / "processes.jsonl") if row["event"] == "end"}
    visits = [visit for visit in lines(args.out / "visits.jsonl")
              if visit["engine"] == "lwie" and visit["series"] == "L" and isinstance(visit["round"], int)
              and visit["process"] in finished and not visit["error"] and visit["result"].get("passes")]
    texts = json.loads((args.reference / "texts.json").read_text())
    folder = args.out / "fidelity"
    folder.mkdir()
    own = json.loads(args.own.read_text())
    sequences, choices = folder / "sequences.txt", folder / "choices.txt"
    sequences.write_text("".join((args.reference / text["name"] / "sequences.txt").read_text() for text in texts))
    protocol.choices(args.reference, choices)
    score = [str(args.program), str(args.model), "score", str(sequences)]
    lengths = ["--prompts", ",".join(str(text["prompt"]) for text in texts)]
    plans = []
    for turn, chosen in enumerate(replays(visits, texts, args.replays), 1):
        passes = folder / f"passes-{turn}.jsonl"
        passes.write_text("".join(json.dumps({"prompt": index, "passes": visit["result"]["passes"]}) + "\n" for index, visit in chosen))
        plans.append(("mix", f"replay {turn}", ["--passes", str(passes), "--choices", str(choices)],
                      [{"process": visit["process"], "round": visit["round"], "prompt": visit["prompt"], "seed": visit["result"].get("seed")} for _, visit in chosen]))
    plans.append(("plain", "plain steps", [], []))
    plans.append(("prompt", "prompt pass", ["--chunks"], []))
    room = 4 * args.vocabulary * sum(text["reply"] for text in texts)
    routes = []
    for kind, name, options, source in plans:
        if (free := shutil.disk_usage(folder).free) < room + args.reserve * 10**9:
            raise Refused(f"A dump takes {room / 1e9:.1f} GB beside a reserve of {args.reserve} GB, and {free / 1e9:.1f} GB are free")
        dump = folder / "dump"
        done = subprocess.run([*score, str(dump), *lengths, *options], capture_output=True, text=True)
        (folder / f"{name.replace(' ', '-')}.log").write_text(done.stdout + done.stderr)
        route = {"kind": kind, "name": name, "visits": source, "sizes": sizes(done.stdout)}
        if done.returncode:
            route["error"] = (done.stderr.strip().splitlines() or ["no message"])[-1]
        else:
            route["report"] = protocol.finite(protocol.compare(args.reference, dump, own=own))
            print(name, f"{route['report']['overall']['same_top']:.2%} same first choice, {route['report']['overall']['overlap']:.2%} overlap,",
                  "passes" if route["report"]["passes"] else "fails", flush=True)
        shutil.rmtree(dump, ignore_errors=True)  # This program wrote it a moment ago. It takes 4 GB
        routes.append(route)
        (args.out / "fidelity.json").write_text(json.dumps({"own": own["overall"], "routes": routes}, indent=2) + "\n")
    return 0 if all(route.get("report", {}).get("passes") for route in routes if route["kind"] != "plain") else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    one = commands.add_parser("run")
    one.add_argument("out", type=Path)
    one.add_argument("--plan", type=Path, required=True)
    one.add_argument("--prompts", type=Path, required=True)
    one.add_argument("--stages", nargs="+", help="all of the plan by default")
    one.add_argument("--splash", type=Path, required=True, help="folder of serve.sh")
    one.add_argument("--lwied", type=Path, required=True)
    one.add_argument("--module", type=Path, required=True, help="library of the Qwen4 module")
    one.add_argument("--profiles", type=Path, required=True)
    one.add_argument("--model", type=Path, required=True)
    one.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="a load setting of LWIE")
    one.add_argument("--port", type=int, default=8124)
    one.add_argument("--sampler", choices=("on", "off"), default="on")
    one.add_argument("--pause", type=float, default=1)
    one.set_defaults(action=run)
    one = commands.add_parser("fidelity")
    one.add_argument("out", type=Path, help="folder of a run")
    one.add_argument("--reference", type=Path, required=True, help="dump of Splash, see qwen4-fidelity.md")
    one.add_argument("--own", type=Path, required=True)
    one.add_argument("--program", type=Path, required=True, help="the built example plain_step")
    one.add_argument("--model", type=Path, required=True)
    one.add_argument("--replays", type=int, default=4, help="each takes the passes of other visits")
    one.add_argument("--vocabulary", type=int, default=248320, help="used to size the disk check")
    one.add_argument("--reserve", type=float, default=3, help="GB of disk to leave free")
    one.set_defaults(action=fidelity)
    versus_report.options(commands.add_parser("report"))
    args = parser.parse_args(argv)
    for name in ("out", "splash", "lwied", "module", "profiles", "model", "program"):
        if getattr(args, name, None):
            setattr(args, name, Path(os.path.abspath(getattr(args, name))))
    try:
        return args.action(args)
    except Refused as error:
        print(f"Refused. {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
