"""Compare LWIE with Splash on Qwen4 in one session, as issue #95 plans it.

One engine is loaded at a time, in alternating processes, and `splash.py` measures
both with the same client. Every visit is kept. macOS only, but for `report`.

  run OUT --plan FILE --prompts FILE ...     the visits of a plan. Run it again to continue
  cycles OUT --plan FILE --prompts FILE ...  what LWIE does for each request of a run, without timing it
  uses FILE --plan FILE --program FILE ...   the file of expert uses for the second figure of LWIE
  fidelity OUT --reference DIR ...           the reference texts through the passes of the L visits
  report OUT --plan FILE --bets FILE --to DIR   tables, acceptance and one line per visit
"""
import argparse
import contextlib
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import fidelity as protocol
from tools import new_texts, splash, steady, versus_report

GIB = 1 << 30
OVERRIDES = ("VISION", "CONTEXT", "DRAFT", "SPLASH_PORT")  # What serve.sh reads. The launch sets none
CHECK_TOKENS = 256
TEXTS = "new-texts.json"
CYCLES = versus_report.CYCLES
STARTUP = 900  # Seconds. A first load reads the whole model
LOADS = 3  # Tries of a process, see `Again`
TRIES = 3  # Of a visit
NEXT = "Name the most serious of these mistakes in one sentence."  # The second turn of a conversation, series T
SPARES = 6  # New texts of a length, at least, for visits that are made again


class Refused(Exception):
    """A condition of the comparison does not hold, so nothing is measured."""


class Again(Refused):
    """This process cannot give its figures, and another one can: its load chose the slower
    step of LWIE, or the Mac was not steady during a reply that only a new process has."""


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

    def __init__(self, args, plan, rows=None):
        """`rows` is a value of `--verify-rows` that the launch does not set."""
        self.folder, self.slots, self.rows, self.out = args.splash, plan["splash_slots"], rows, args.out

    def identity(self):
        return {"commit": commit(self.folder), "serve_sh_sha256": protocol.digest(self.folder / "serve.sh"), "verify_rows": self.rows}

    def command(self):
        """The launch, or a copy of it with one more option. The folder of Splash stays as it is."""
        if self.rows is None:
            return "./serve.sh"
        own, count = re.subn(r'^cd "[^\n;]*\$\{?0[^\n;]*"', lambda _: f"cd {shlex.quote(str(self.folder))}", (self.folder / "serve.sh").read_text(), flags=re.M)
        if count != 1:
            raise Refused("serve.sh does not enter its folder as expected, so no copy of it can add an option")
        copy = self.out / f"serve-{self.rows}.sh"
        copy.write_text(own.rstrip() + f" --verify-rows {self.rows}\n")
        copy.chmod(0o755)
        return str(copy)

    def start(self, log):
        """Launch with nothing overridden, and read the size of its store from its log."""
        env = {name: value for name, value in os.environ.items() if name not in OVERRIDES}
        self.spawn([self.command()], log, cwd=self.folder, env=env)
        wait(lambda: serves(self.base), self.process, log)
        slots = slots_in(log.read_text(errors="replace"))
        if self.slots not in slots:
            raise Refused(f"Splash's log names {sorted(slots)} slots and not {self.slots}, read {log}. Free disk space decides it")
        status = self.report()
        if self.rows and status.get("verify_rows") != self.rows:
            raise Refused(f"Splash reports the rows {status.get('verify_rows')} and not {self.rows}")
        return splash.tree(status["instance"]["pid"]), {"slots": self.slots, "status": status}

    def report(self):
        return splash.call("/status")


class Lwie(Engine):
    """LWIE. `uses` is the frozen file of expert uses that a process of the second figure starts from.
    `shipped` loads it with its default settings, as a user does. Only the place of the draft is kept."""

    def __init__(self, args, plan, uses=None, shipped=False):
        self.args, self.uses, self.chosen = args, uses, settings(args.set)
        if shipped:
            self.chosen = {name: value for name, value in self.chosen.items() if name == "draft"}
        self.shipped = shipped
        self.base = f"http://127.0.0.1:{args.port}"

    def identity(self):
        args = self.args
        return {"commit": commit(Path(__file__).parent), "lwied_sha256": protocol.digest(args.lwied), "module_sha256": protocol.digest(args.module),
                "model": str(args.model), "settings": self.chosen, "uses_sha256": protocol.digest(self.uses) if self.uses else None}

    def start(self, log):
        # A short path, because the control socket lies in it.
        self.home = Path(tempfile.mkdtemp(prefix="lwie-versus-", dir="/tmp"))
        (self.home / "config.json").write_text(json.dumps({"listen": f"127.0.0.1:{self.args.port}", "embeddings": {"enabled": False}}))
        env = {**os.environ, "LWIE_HOME": str(self.home), "LWIE_MODULE_PATH": str(self.args.module), "LWIE_FAN_SOCKET": str(self.home / "no-fan-helper")}  # The testbed holds the fan for both engines, and LWIE's helper would give it back
        for name in ("LWIE_API_KEY", "LWIE_PROFILE_DIR"):
            env.pop(name, None)
        if self.args.profiles:
            env["LWIE_PROFILE_DIR"] = str(self.args.profiles)
        self.spawn([str(self.args.lwied)], log, cwd=self.home, env=env)
        wait((self.home / "control.sock").exists, self.process, log)
        chosen, own = dict(self.chosen), None
        if not self.shipped:  # By default LWIE keeps a file, and the main figure has none
            chosen["expert_uses"] = "off"
        if self.uses:
            # The engine adds every reply to its file. A copy that no other process loads keeps the measured prompts out.
            own = self.home / "expert-uses"
            shutil.copyfile(self.uses, own)
            chosen["expert_uses"] = str(own)
        loaded = self.control("load", path=str(self.args.model), settings=chosen)
        wait(lambda: serves(self.base), self.process, log)
        status = self.report()
        device = (status.get("model") or {}).get("device") or {}
        if not (guesses := device.get("speculation") or {}).get("enabled"):
            raise Refused(f"LWIE runs without its draft model: {guesses.get('reason', 'it reports none')}. Name the folder with --set draft=FOLDER")
        # The engine tries once, while it loads, whether its kernels can wait for the host. A GPU that is busy then leaves it slower until it ends.
        if (step := experts_in(status).get("mechanism")) != "spin":
            raise (Again if step else Refused)(f"LWIE reports the expert step {step} and not spin: {experts_in(status).get('mechanism_reason') or 'it gives no reason'}")
        found = uses_in(status)
        # As it ships LWIE chooses a file itself. It has to lie in the folder of this process, where no earlier reply wrote.
        private = self.shipped and found and self.home.resolve() in Path(found).resolve().parents
        if found != (own and str(own)) and not private:
            raise Refused(f"LWIE reports the file of expert uses {found} and not {own}")
        if refusal := re.search(r"^.*expert_uses: .*$", log.read_text(errors="replace"), re.M):  # LWIE then starts as if it had no file
            raise Refused(f"LWIE did not take the file of expert uses: {refusal[0]}")
        remembered = experts_in(status).get("remembered")
        if own and not remembered:
            raise Refused(f"LWIE reports {remembered} experts from the file of expert uses, so it started as if it had none")
        if not own and remembered:
            raise Refused(f"LWIE filled its store by {remembered} experts of a file that it should not have")
        return splash.tree(self.process.pid), {"loaded": loaded, "status": status}

    def stop(self):
        super().stop()
        shutil.rmtree(self.home, ignore_errors=True)

    def control(self, op, **fields):
        """The answer to a command. `chat` sends the tokens of its reply first, and then what the engine counted."""
        with socket.socket(socket.AF_UNIX) as link:
            link.settimeout(STARTUP)
            link.connect(str(self.home / "control.sock"))
            link.sendall((json.dumps({**fields, "op": op}) + "\n").encode())
            with link.makefile("rb") as replies:
                reply = next((line for line in map(json.loads, replies) if "id" not in line), {})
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


def uses_in(status):
    """The file of expert uses that LWIE says it reads and writes, or None."""
    return experts_in(status).get("uses")


def experts_in(status):
    """What LWIE says about its expert store."""
    return ((status.get("model") or {}).get("device") or {}).get("experts") or {}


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
    if engine == "lwie" and any(visit.get("details", True) for visit in visits):  # Splash draws a seed for each request and does not report it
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


def engine_of(arm):
    return arm.partition("-")[0]


def bed_of(plan, out):
    """What keeps the Mac at one speed and records it, if the plan asks for it. See steady.md."""
    return steady.Testbed(out / "testbed") if plan.get("testbed") else contextlib.nullcontext()


def judged(held, record):
    """Whether the Mac kept its speed during one visit."""
    ahead = steady.now() - time.monotonic_ns()  # The samples use a clock that also runs while a Mac sleeps
    start, end = record["start_ns"] + ahead, record["end_ns"] + ahead
    deadline = time.monotonic() + steady.GAP
    while time.monotonic() < deadline and not all(any(name in row and row["end_ns"] >= end for row in list(held.samples)) for name in ("mhz", "gpu_c")):
        time.sleep(0.1)
    return steady.judge(list(held.samples), [(start, end)])


def timed(held, file, verdicts, visits, again, prompts, process, pids, tokens, turn_tokens, apart, **common):
    """Makes the visits. One during which the Mac was not steady is kept, left out and made again.

    A visit of series T goes on from the one before it. It is made again after a new first turn, which does not count.
    With its default settings LWIE starts a prompt from what it kept of the last one, so `code` comes between two visits
    of one text to rewrite, and a whole prompt that still finds cached tokens stops the run.
    """
    before = None
    for one in visits:
        for left in reversed(range(TRIES)):
            if one[1] == "T":
                if left < TRIES - 1:
                    before, = splash.measure(file, [("again", "D", one[2])], prompts, process, pids, tokens, **common)
                if before is None or before["error"]:
                    raise Refused("A second turn has no first one to go on from")
                record, = splash.measure(file, [one], {one[2]: splash.second_turn(before, NEXT)}, process, pids, turn_tokens, **common)
            else:
                if apart and left < TRIES - 1 and one[1] in ("E", "EG"):  # The other prompts are new, or too short to be kept
                    splash.measure(file, [("again", "G", "code")], prompts, process, pids, turn_tokens, **common)
                before = record = splash.measure(file, [one], prompts, process, pids, tokens, **common)[0]
                if apart and "cached prompt tokens" in splash.problems(record, tokens, common["splash"]):
                    raise Refused(f"{one[1]}:{one[2]} started from a cached prompt")
            long = one[:2] == ("warm-up", "D")  # The report shows this one apart
            if held is None or not (isinstance(one[0], int) or long):
                break
            verdict = judged(held, record)
            with verdicts.open("a", encoding="utf-8") as notes:
                notes.write(json.dumps({"process": process, "start_ns": record["start_ns"], **verdict}) + "\n")
            if verdict["accepted"] or long:  # A second one would not be the first
                break
            reason = f"The Mac was not steady during a visit: {'; '.join(verdict['reasons'])}"
            if not again:
                raise Again(reason)
            if not left:
                raise Refused(reason)
            print(f"{reason}. Making it again", flush=True)


def drive(arm, name, stage, chosen, plan, prompts, args, first, discarded=False):
    """One process of an engine: its checks, its start, its visits and its end. Nothing of a `discarded` one counts."""
    engine = engine_of(arm)
    out, processes = args.out / "visits.jsonl", args.out / "processes.jsonl"
    before = clear(plan, args.out, args.bases)
    tries = sum(row["process"].split("~")[0] == name for row in lines(processes) if row["event"] == "start")
    process = f"{name}~{tries + 1}" if tries else name
    row = {"process": process, "engine": engine, "stage": stage, "before": before, "after": args.last}

    def note(event, **more):
        with processes.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"event": event, **row, **more, "wall": time.time()}) + "\n")

    server = args.engines[arm]
    if args.bed:
        row["testbed"] = args.bed.before(process)  # It waits until the GPU is cool and the fan turns
    row["wired_before_bytes"] = splash.wired()  # After that wait, so that the engine before is gone
    note("start", identity=server.identity())
    log = args.out / "logs" / f"{process}.log"
    log.parent.mkdir(exist_ok=True)
    with args.bed.during(process) if args.bed else contextlib.nullcontext() as held:
        try:
            started = time.monotonic()
            pids, state = server.start(log)
            load = time.monotonic() - started
            if engine == "splash" and args.lengths and (short := lacking(args, plan)):
                new_texts.make(args.out / TEXTS, short)
            cells = [tuple(cell.split(":")) for cell in chosen["cells"]]
            common = {"sampler": args.sampler, "pause": args.pause, "splash": engine == "splash", "engine": engine, "stage": stage, "details": "off" if plan.get("defaults") else "on"}
            with out.open("a", encoding="utf-8") as file:
                found = None
                if first:
                    pair = splash.measure(file, [("check", "L", cells[0][1])] * 2, prompts, process, pids, min(CHECK_TOKENS, plan["tokens"]), **common)
                    found = independent(engine, pair)
                    if found:
                        raise Refused(f"Two visits of one prompt are not independent in {engine}: {'; '.join(found)}")
                fresh = chosen.get("fresh", False)  # The first reply of the process counts, and each process begins with the next prompt
                place = int(name.rpartition("-")[2]) - 1 if fresh else 0
                visits = splash.order(cells, chosen["rounds"], place, chosen["rotate"], warm_up=not fresh)
                if chosen.get("warm_up") and not fresh:  # The first long visit of a process takes longer, most in Splash
                    visits[0] = ("warm-up", *chosen["warm_up"].split(":"))
                if discarded:  # It costs no new text
                    few = [tuple(cell.split(":")) for cell in chosen["discarded"]] if "discarded" in chosen else [cell for cell in cells if cell[0] != "T"]
                    visits = [("discarded", *cell) for cell in few if not chosen.get("new_texts") or cell[1] in prompts]
                own = pool(args, plan, prompts, stage) if chosen.get("new_texts") and not discarded else prompts
                timed(held, file, args.out / "verdicts.jsonl", visits, not fresh, own, process, pids, plan["tokens"], plan.get("turn_tokens"), plan.get("defaults", False), **common)
            after = versus_report.swap_bytes(splash.shell("sysctl -n vm.swapusage"))
            note("end", load_s=load, started=state, ended=server.report(), swap_after_bytes=after, checked=found)
        except BaseException as error:
            note("failed", reason=repr(error))
            raise
        finally:
            server.stop()
            args.last = arm


def wanted(plan):
    """How many new texts of each length the plan needs, as {name: (tokens, texts)}, with some for visits that are made again."""
    uses = Counter()
    for stage in plan["stages"].values():
        if stage.get("new_texts"):
            uses.update({cell.split(":")[1]: len(stage["processes"]) * stage["rounds"] * count for cell, count in Counter(stage["cells"]).items() if not cell.startswith("T:")})
            if "warm_up" in stage:
                uses[stage["warm_up"].split(":")[1]] += len(stage["processes"])
    return {name: (tokens, uses[name] + max(SPARES, uses[name] // 8)) for name, tokens in plan.get("new_texts", {}).items() if uses[name]}


def used_texts(args, plan):
    """How many new texts of each length the visits have read."""
    return Counter(row["prompt"] for row in lines(args.out / "visits.jsonl") if (plan["stages"].get(row["stage"]) or {}).get("new_texts") and row["round"] != "discarded" and row["series"] != "T")


def lacking(args, plan):
    """What `make` has to bring the texts to: all of the plan at first, and more where refused processes have left too few for the spares."""
    file, plan_needs = args.out / TEXTS, wanted(plan)
    if not file.exists():
        return plan_needs
    held, used = {name: len(texts) for name, texts in json.loads(file.read_text(encoding="utf-8")).items()}, used_texts(args, plan)
    return {name: (tokens, used[name] + 2 * SPARES) for name, (tokens, _) in plan_needs.items() if held.get(name, 0) - used[name] < SPARES}


def pool(args, plan, prompts, stage):
    """The prompts of a stage whose texts are new for each visit, also when a run continues."""
    file = args.out / TEXTS
    if not file.exists():
        raise Refused("The new texts are made while a Splash runs, and none has run")
    return new_texts.Pool(prompts, json.loads(file.read_text(encoding="utf-8")), used_texts(args, plan))


def run(args):
    plan = json.loads(args.plan.read_text())
    prompts = {}
    for path in args.prompts:
        prompts |= json.loads(path.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    stages = args.stages or list(plan["stages"])
    if missing := {cell.split(":")[1] for stage in stages for cell in plan["stages"][stage]["cells"]} - prompts.keys() - (plan.get("new_texts") or {}).keys():
        raise Refused(f"--prompts has no {', '.join(sorted(missing))}")
    if "expert_uses" in settings(args.set):
        raise Refused("Give the file of expert uses with --uses, which keeps it out of the main figure")
    if any("lwie-default" in plan["stages"][stage]["processes"] for stage in stages) and settings(args.set).get("prefix_snapshots") != 0:
        raise Refused("The stage of LWIE as it ships needs --set prefix_snapshots=0 for the other load, or both are the same")
    if plan.get("defaults") and set(settings(args.set)) - {"draft"}:
        raise Refused("The plan compares LWIE with its default settings, so --set may name the draft alone")
    if args.uses:
        frozen(args.uses, plan)
    elif any("lwie-uses" in plan["stages"][stage]["processes"] for stage in stages):
        raise Refused("The second figure of LWIE needs --uses FILE. Make it with `versus uses`, or name the other stages with --stages")
    args.engines = {"splash": Splash(args, plan), "splash-all": Splash(args, plan, rows="all"), "lwie": Lwie(args, plan, shipped=plan.get("defaults", False)), "lwie-uses": Lwie(args, plan, args.uses), "lwie-default": Lwie(args, plan, shipped=True)}
    args.bases = [args.engines[engine].base for engine in ("splash", "lwie")]
    args.last, args.lengths = None, any(plan["stages"][stage].get("new_texts") for stage in stages)
    copy = args.out / "plan.json"
    if copy.exists() and json.loads(copy.read_text()) != plan:
        raise Refused(f"{copy} holds another plan. Start a new folder")
    copy.write_text(json.dumps(plan, indent=2) + "\n")
    ends = [row for row in lines(args.out / "processes.jsonl") if row["event"] == "end"]
    done, checked = {row["process"].split("~")[0] for row in ends}, {row["engine"] for row in ends if row["checked"] is not None}

    def load(name, stage, arm, chosen, discarded=False):
        engine = engine_of(arm)
        first = engine not in checked and not chosen.get("fresh")
        behind = args.last
        for left in reversed(range(LOADS)):
            try:
                drive(arm, name, stage, chosen, plan, prompts, args, first, discarded)
                break
            except Again as error:  # Kept in processes.jsonl
                if not left:
                    raise
                print(f"{error}. Starting it again", flush=True)
                if behind not in (None, arm) and not discarded:  # Or it would start behind its own failed try
                    load(f"{stage}-discarded-{behind}-1", stage, behind, chosen, discarded=True)
        if first:
            checked.add(engine)

    def make(processes, chosen):
        behind = chosen.get("behind")  # The arm that runs before the first process of the stage
        for name, stage, arm in processes:
            if name in done:
                print(name, "is done", flush=True)
            elif (args.out / "stop").exists():
                raise Refused(f"{args.out / 'stop'} asks to stop. Remove it and call again to go on")
            else:
                if behind and args.last != behind:
                    load(f"{stage}-discarded-{behind}-1", stage, behind, chosen, discarded=True)
                load(name, stage, arm, chosen)
                done.add(name)
            behind = behind and arm

    try:
        with bed_of(plan, args.out) as args.bed:
            for stage in stages:
                whole = schedule(plan["stages"][stage]["processes"], stage)
                make(whole[: args.first], plan["stages"][stage])
                if stage == "main" and "extension" in plan and (args.first or len(whole)) >= len(whole):
                    extend(args.out, plan, make)
    except steady.Refused as error:
        raise Refused(f"The testbed: {error}") from error
    except new_texts.Spent as error:
        raise Refused(str(error)) from error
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


# What LWIE does for a request


ONCE = ("code-100k", "code-129k")  # Reading them is most of the time, and one count of each is enough


def requests(chosen):
    """The visits of a timed process of a stage in its own order, as `drive` makes them, without the second turns. What the expert store holds depends on what came before."""
    cells = [tuple(cell.split(":")) for cell in chosen["cells"]]
    visits, seen = splash.order(cells, chosen["rounds"], 0, chosen["rotate"]), set()
    if chosen.get("warm_up"):
        visits[0] = ("warm-up", *chosen["warm_up"].split(":"))
    for number, series, name in visits:
        if series == "T" or name in ONCE and name in seen:
            continue
        seen.add(name)
        yield number, series, name


def counted(engine, stage, plan, prompts):
    """Makes the requests of a stage through the control socket, whose answer has the engine's own counts."""
    model = splash.call("/v1/models")["data"][0]["id"]
    for number, series, name in requests(plan["stages"][stage]):
        overrides = {"max_tokens": plan["tokens"]} | ({} if series in ("L", "E") else {"temperature": 0}) | ({"enable_thinking": False} if series.startswith("E") else {})
        result = engine.control("chat", model=model, messages=[{"role": "user", "content": prompts[name]}], overrides=overrides)
        if result["cached_tokens"]:
            raise Refused(f"{series}:{name} started from a cached prompt")
        loop, experts = result["speculation"], result["experts"]
        yield {"stage": stage, "series": series, "prompt": name, "round": number, "prompt_tokens": result["prompt_tokens"], "tokens": result["completion_tokens"], "finish": result["finish_reason"],
               "cycles": loop["cycles"], "loop_tokens": loop["tokens"], "rows": loop["rows"], "missing_experts": loop["missing_experts"], "experts_read": experts["read"], "slots": experts["slots"]}


def cycles(args):
    """The service names no cycles to its HTTP clients, so one more process for each stage makes the requests and counts. Nothing in it is timed."""
    plan, prompts = json.loads(args.plan.read_text()), {}
    for path in args.prompts:
        prompts |= json.loads(path.read_text(encoding="utf-8"))
    file = args.out / CYCLES
    if file.exists():
        raise Refused(f"{file} exists")
    texts = json.loads((args.out / TEXTS).read_text(encoding="utf-8")) if plan.get("new_texts") else {}
    engine, found = Lwie(args, plan, shipped=True), []
    (args.out / "logs").mkdir(exist_ok=True)
    for stage in plan["stages"]:
        clear(plan, args.out, [splash.BASE, engine.base])
        try:
            engine.start(args.out / "logs" / f"cycles-{stage}.log")
            found += counted(engine, stage, plan, new_texts.Pool(prompts, texts, Counter()))
        finally:
            engine.stop()
    file.write_text("".join(json.dumps(row) + "\n" for row in found))
    return 0


# The file of expert uses


def recorded(folder, plan):
    """Which of the plan's texts a folder of recorded routes holds, in order. Any other text is refused."""
    known = {text["first_4000_sha256"]: name for name, text in plan["uses_texts"].items()}
    found = []
    for line in (folder / "sequences.txt").read_text().splitlines():
        name = known.get(hashlib.sha256(" ".join(line.split()[:4000]).encode()).hexdigest())
        if name is None:
            raise Refused(f"{folder} holds a text that is not in the plan. The file may see only {', '.join(plan['uses_texts'])}")
        found.append(name)
    return found


def make_uses(args):
    """Write the file of expert uses from the plan's texts and no others, with its digest beside it."""
    plan = json.loads(args.plan.read_text())
    note = args.file.with_name(args.file.name + ".json")
    if args.file.exists() or note.exists():
        raise Refused(f"{args.file} or its note exists. The file is made once")
    names = [name for folder in args.records for name in recorded(folder, plan)]
    if sorted(names) != sorted(plan["uses_texts"]):
        raise Refused(f"The records hold {', '.join(names) or 'no text'}, and the plan wants each of {', '.join(plan['uses_texts'])} once")
    prompts = ",".join(str(plan["uses_texts"][name]["prompt"]) for name in names)
    subprocess.run([str(args.program), "uses", str(args.file), str(args.model), *map(str, args.records), "--prompts", prompts], check=True)
    note.write_text(json.dumps({"texts": names, "sha256": protocol.digest(args.file)}, indent=2) + "\n")
    return 0


def frozen(file, plan):
    """Refuses a file of expert uses that `make_uses` did not write, or that changed since."""
    note = file.with_name(file.name + ".json")
    if not (file.exists() and note.exists()):
        raise Refused(f"{file} or its note is missing. Make both with `versus uses`")
    made = json.loads(note.read_text())
    if sorted(made["texts"]) != sorted(plan["uses_texts"]):
        raise Refused(f"{file} has seen {', '.join(made['texts'])}, which are not the texts of the plan")
    if made["sha256"] != protocol.digest(file):
        raise Refused(f"{file} changed after it was made")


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


def replies(path, texts, count):
    """`count` files of passes from replies that the example `speculate` made to the prompts of the texts."""
    of = {}
    for reply in lines(path):
        of.setdefault(reply["prompt"], []).append(reply)
    if short := [text["name"] for index, text in enumerate(texts) if len(of.get(index, [])) < count]:
        raise Refused(f"{path} has too few replies to {', '.join(short)} for {count} replays")
    return [[(index, of[index][turn]) for index in range(len(texts))] for turn in range(count)]


def sizes(table):
    """The positions that passes of each size scored, as `plain_step score` prints them."""
    rows = table.partition("rows of the pass\tscored positions\n")[2].splitlines()
    pairs = [row.split("\t") for row in rows]
    return {int(pair[0]): int(pair[1]) for pair in pairs if len(pair) == 2 and all(part.isdigit() for part in pair)}


def fidelity(args):
    """Score the reference texts through what the engine did, and compare each dump with Splash's."""
    finished = {row["process"] for row in lines(args.out / "processes.jsonl") if row["event"] == "end"}
    visits = [visit for visit in lines(args.out / "visits.jsonl")
              if visit["engine"] == "lwie" and visit["series"] == "L" and isinstance(visit["round"], int) and visit["stage"] != "start"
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
    if args.passes:
        turns = [([(index, reply["passes"]) for index, reply in chosen], [{"prompt": texts[index]["name"], "seed": reply["seed"], "rows_a_pass": statistics.mean(len(one["parents"]) for one in reply["passes"])} for index, reply in chosen]) for chosen in replies(args.passes, texts, args.replays)]
    else:
        turns = [([(index, visit["result"]["passes"]) for index, visit in chosen], [{"process": visit["process"], "round": visit["round"], "prompt": visit["prompt"], "seed": visit["result"].get("seed")} for _, visit in chosen]) for chosen in replays(visits, texts, args.replays)]
    for turn, (chosen, source) in enumerate(turns, 1):
        passes = folder / f"passes-{turn}.jsonl"
        passes.write_text("".join(json.dumps({"prompt": index, "passes": own_passes}) + "\n" for index, own_passes in chosen))
        plans.append(("mix", f"replay {turn}", ["--passes", str(passes), "--choices", str(choices)], source))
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
        (args.out / "fidelity.json").write_text(json.dumps({"own": own["overall"], "own_kinds": own["kinds"], "routes": routes}, indent=2) + "\n")
    return 0 if all(route.get("report", {}).get("passes") for route in routes if route["kind"] != "plain") else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    one = commands.add_parser("run")
    one.add_argument("out", type=Path)
    one.add_argument("--plan", type=Path, required=True)
    one.add_argument("--prompts", type=Path, nargs="+", required=True, help="files of prompts by name")
    one.add_argument("--stages", nargs="+", help="all of the plan by default")
    one.add_argument("--first", type=int, metavar="N", help="only the first N processes of each stage, and no added visits. A later call makes the rest")
    one.add_argument("--splash", type=Path, required=True, help="folder of serve.sh")
    one.add_argument("--lwied", type=Path, required=True)
    one.add_argument("--module", type=Path, required=True, help="library of the Qwen4 module")
    one.add_argument("--profiles", type=Path, help="folder of profiles, for a build that does not hold the one of Qwen4")
    one.add_argument("--model", type=Path, required=True)
    one.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="a load setting of LWIE")
    one.add_argument("--uses", type=Path, help="the file of expert uses for the second figure of LWIE. The main figure is loaded with it off")
    one.add_argument("--port", type=int, default=8124)
    one.add_argument("--sampler", choices=("on", "off"), default="on")
    one.add_argument("--pause", type=float, default=1)
    one.set_defaults(action=run)
    one = commands.add_parser("cycles")
    one.add_argument("out", type=Path, help="folder of a run")
    one.add_argument("--plan", type=Path, required=True)
    one.add_argument("--prompts", type=Path, nargs="+", required=True)
    one.add_argument("--lwied", type=Path, required=True)
    one.add_argument("--module", type=Path, required=True)
    one.add_argument("--model", type=Path, required=True)
    one.add_argument("--set", action="append", default=[], metavar="draft=FOLDER")
    one.add_argument("--port", type=int, default=8124)
    one.set_defaults(action=cycles, profiles=None)
    one = commands.add_parser("uses")
    one.add_argument("file", type=Path)
    one.add_argument("--plan", type=Path, required=True)
    one.add_argument("--program", type=Path, required=True, help="the built example expert_store")
    one.add_argument("--model", type=Path, required=True, help="its first file. The file of uses names the model")
    one.add_argument("--records", type=Path, nargs="+", required=True, help="folders of recorded routes")
    one.set_defaults(action=make_uses)
    one = commands.add_parser("fidelity")
    one.add_argument("out", type=Path, help="folder of a run")
    one.add_argument("--reference", type=Path, required=True, help="dump of Splash, see qwen4-fidelity.md")
    one.add_argument("--own", type=Path, required=True)
    one.add_argument("--program", type=Path, required=True, help="the built example plain_step")
    one.add_argument("--model", type=Path, required=True)
    one.add_argument("--passes", type=Path, help="replies of the example speculate to the prompts of the texts, in place of the passes of the L visits")
    one.add_argument("--replays", type=int, default=4, help="each takes the passes of other visits")
    one.add_argument("--vocabulary", type=int, default=248320, help="used to size the disk check")
    one.add_argument("--reserve", type=float, default=3, help="GB of disk to leave free")
    one.set_defaults(action=fidelity)
    versus_report.options(commands.add_parser("report"))
    args = parser.parse_args(argv)
    for name in ("out", "splash", "lwied", "module", "profiles", "model", "program", "file", "uses", "passes"):
        if getattr(args, name, None):
            setattr(args, name, Path(os.path.abspath(getattr(args, name))))
    try:
        return args.action(args)
    except Refused as error:
        print(f"Refused. {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
