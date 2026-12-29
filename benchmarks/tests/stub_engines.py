"""Stand-ins for Splash and lwied, which answer like them on any machine.

  python -m tests.stub_engines OUT --splash-visits FILE [FILE ...] [--rate 95]

makes the visits of a whole plan to a stub of lwied and writes the report against
recorded visits of Splash. It shows that the report comes out whole and that it says
"fails" when LWIE is slower. No figure of it is a result.
"""
import argparse
import hashlib
import json
import os
import random
import signal
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve()
RESULTS = HERE.parents[1] / "results"
PASS = {"parents": [-1, 0, 0], "kept": [0, 2], "missing": 1}  # Two tokens a cycle


# The servers


def port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class Handler(BaseHTTPRequestHandler):
    splash = False
    batches = 0
    slow = None  # Whether this load found a busy GPU, once it is known
    ready = threading.Event()

    def log_message(self, *_):
        pass

    def answer(self, value):
        data = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/models":
            self.answer({"data": [{"id": "stub"}] if self.ready.is_set() else []})
        else:
            pressure = {"memory_actual": {"current_bytes": 1}, "kv": {"allocated_bytes": 1}, "memory_governor": {"charged_bytes": 1}, "memory_pressure": 0, "thermal_state": 0}
            self.answer({"instance": {"pid": os.getpid()}, "scheduler": {"decode_batches": Handler.batches}, "verify_rows": sys.argv[-1] if "--verify-rows" in sys.argv else "auto", **pressure})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        count, rate = body["max_tokens"], float(os.environ["STUB_RATE"]) * random.uniform(0.97, 1.03)
        self.send_response(200)
        self.end_headers()

        def send(event):
            self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
            self.wfile.flush()

        words = random.Random(body["seed"]) if "seed" in body else random
        start, field = time.perf_counter(), "reasoning_content" if self.splash else "content"
        for index in range(count):
            time.sleep(max(0, start + (index + 1) / rate - time.perf_counter()))
            send({"choices": [{"delta": {field: f"{words.getrandbits(30)} "}, "finish_reason": None}]})
        cycles = count // 2
        Handler.batches += cycles
        last = {"choices": [{"delta": {}, "finish_reason": "length"}]}
        if self.splash:
            last |= {"timings": {"cache_n": 0}, "metrics": {"cache": {"deduplicated_tokens": 0}}}
        elif body.get("lwie_details"):
            seed = 5 if os.environ.get("STUB_SEED") == "fixed" else random.getrandbits(53)
            last["lwie_result"] = {"seed": seed, "speculation": {"cycles": cycles, "copied": [3, 1]}, "passes": [PASS] * cycles, "experts": {"read": count, "slots": 8265}}
        send(last)
        send({"choices": [], "usage": {"completion_tokens": count, "prompt_tokens_details": {"cached_tokens": int(os.environ.get("STUB_CACHED", 0))}}})
        self.wfile.write(b"data: [DONE]\n\n")


def control(path):
    """The control socket of lwied: `load` makes the model answer."""
    with socket.socket(socket.AF_UNIX) as server:
        server.bind(str(path))
        server.listen()
        while True:
            link, _ = server.accept()
            with link, link.makefile("rwb") as file:
                asked = json.loads(file.readline())
                op = asked["op"]
                if op == "load":
                    chosen = asked["settings"]
                    uses = asked["settings"].get("expert_uses", "auto")
                    uses = str(path.parent / "uses") if uses == "auto" else uses
                    uses = os.environ.get("STUB_USES") or (None if uses == "off" else uses)
                    remembered = None if uses is None else int(os.environ.get("STUB_REMEMBERS", 900)) if Path(uses).exists() else 0
                    if uses and Path(uses).exists():
                        Path(uses).write_text("It has seen a measured reply")
                    if os.environ.get("STUB_REFUSES") and uses:
                        print(f"expert_uses: {uses} does not hold the uses of this model's experts", file=sys.stderr, flush=True)
                    Handler.ready.set()
                if op == "chat":
                    count = asked["overrides"]["max_tokens"]
                    file.write(b'{"id": 1, "text": "a"}\n')
                    counts = {"cycles": count // 2, "tokens": count - 1, "rows": count, "missing_experts": 3}
                    result = {"prompt_tokens": 9, "cached_tokens": int(os.environ.get("STUB_CACHED", 0)), "completion_tokens": count, "finish_reason": "length", "speculation": counts, "experts": {"read": 5, "slots": 8265}}
                    file.write(json.dumps({"result": result}).encode() + b"\n")
                    continue
                result = {"model": {"device": {"experts": {"slots": 8265, "uses": uses, "remembered": remembered, **step()}, "settings": chosen, "speculation": {"enabled": "STUB_NO_DRAFT" not in os.environ, "reason": "no folder dflash2"}}}} if op == "status" else {"profile": "stub"}
                file.write(json.dumps({"result": result}).encode() + b"\n")


def step():
    """The expert step of this load. The first `STUB_SLOW` loads, counted in a file, find a busy GPU."""
    if "STUB_OLD" in os.environ:
        return {}
    slow = Path(os.environ["STUB_SLOW"]) if "STUB_SLOW" in os.environ else None
    if slow and Handler.slow is None:
        left = int(slow.read_text())
        slow.write_text(str(max(left - 1, 0)))
        Handler.slow = left > 0
    return {"mechanism": "host_step", "mechanism_reason": "the kernel saw no write"} if Handler.slow else {"mechanism": "spin", "mechanism_reason": None}


def serve():
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    if home := os.environ.get("LWIE_HOME"):
        address = json.loads((Path(home) / "config.json").read_text())["listen"].split(":")
        threading.Thread(target=control, args=[Path(home) / "control.sock"], daemon=True).start()
    else:
        address = ("127.0.0.1", os.environ["STUB_PORT"])
        Handler.splash = True
        Handler.ready.set()
        print(f"The store: 9 of 9 chunks hold {os.environ.get('STUB_SLOTS', '6614')} slots.", flush=True)
    ThreadingHTTPServer((address[0], int(address[1])), Handler).serve_forever()


# A run with them


def script(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


def shell(command):
    if command == "vm_stat":
        return "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages wired down:   100000."
    return "" if command.startswith("pgrep") else "total = 2048.00M  used = 280.69M  free = 1767.31M"


def uses_file(folder, plan):
    """A file of expert uses with its note, as `versus.py uses` leaves them."""
    file = script(folder / "uses", "The frozen file")
    note = {"texts": list(plan["uses_texts"]), "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}
    script(folder / "uses.json", json.dumps(note))
    return file


def run(out, plan, prompts, rates, uses=True, first=None, chosen=("prefix_snapshots=0",), **environment):
    """`versus.py run` with a stub for each engine, on any system. Returns its exit code."""
    from tools import splash, versus

    files = out.parent / "stubs"
    call = f'#!/bin/sh\ncd "$(dirname "$0")"; :\nexec {sys.executable} {HERE} serve\n'
    script(files / "splash" / "serve.sh", call.replace("exec", f"STUB_RATE={rates['splash']} exec"))
    daemon = script(files / "lwied", call.replace("exec", f"STUB_RATE={rates['lwie']} exec"))
    for name, value in (("plan.json", plan), ("prompts.json", prompts)):
        (files / name).write_text(json.dumps(value))
    own = port()
    arguments = ["run", out, "--plan", files / "plan.json", "--prompts", files / "prompts.json", "--splash", files / "splash", "--lwied", daemon, "--module", daemon,
                 "--profiles", files, "--model", files / "model.gguf", "--port", port(), "--pause", 0]
    arguments += [word for pair in chosen for word in ("--set", pair)]
    if first:
        arguments += ["--first", first]
    if uses and "uses_texts" in plan:
        arguments += ["--uses", uses_file(files, plan)]
    with (
        mock.patch.object(versus.Splash, "base", f"http://127.0.0.1:{own}"),
        mock.patch.object(splash, "usage", return_value={"phys_footprint": 18_000_000_000}),
        mock.patch.object(splash, "tree", side_effect=lambda pid: [pid]),
        mock.patch.object(splash, "display_asleep", return_value=False),
        mock.patch.object(splash, "shell", side_effect=shell),
        mock.patch.dict(os.environ, {"STUB_PORT": str(own), **environment}),
    ):
        return versus.main([str(argument) for argument in arguments])


def cycles(out, **environment):
    """`versus.py cycles` of a run made with `run`."""
    from tools import splash, versus

    files = out.parent / "stubs"
    arguments = ["cycles", out, "--plan", files / "plan.json", "--prompts", files / "prompts.json", "--lwied", files / "lwied", "--module", files / "lwied", "--model", files / "model.gguf", "--port", port(), "--set", "draft=x"]
    with (
        mock.patch.object(splash, "tree", side_effect=lambda pid: [pid]),
        mock.patch.object(splash, "display_asleep", return_value=False),
        mock.patch.object(splash, "shell", side_effect=shell),
        mock.patch.object(splash, "host", return_value={}),
        mock.patch.dict(os.environ, environment),
    ):
        return versus.main([str(argument) for argument in arguments])


def main():
    if sys.argv[1:2] == ["serve"]:
        return serve()
    from tools import versus

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--splash-visits", nargs="+", required=True)
    parser.add_argument("--rate", type=float, default=95)
    parser.add_argument("--tokens", type=int, default=32)
    args = parser.parse_args()
    plan = json.loads((RESULTS / "qwen4-m5-pro/plan.json").read_text()) | {"tokens": args.tokens, "free_disk_gib": 0}
    del plan["extension"]  # Splash's side is recorded, so no visits can be added to it
    for stage in plan["stages"].values():
        stage["processes"] = [engine for engine in stage["processes"] if not engine.startswith("splash")]
    prompts = dict.fromkeys(cell.split(":")[1] for stage in plan["stages"].values() for cell in stage["cells"])
    code = run(args.out / "run", plan, {name: name for name in prompts}, {"splash": 0, "lwie": args.rate})
    if code:
        return code
    return versus.main(["report", str(args.out / "run"), "--plan", str(args.out / "run/plan.json"), "--bets", str(RESULTS / "qwen4-m5-pro/bets.json"),
                        "--to", str(args.out / "report"), "--splash-visits", *args.splash_visits, "--title", "Dry run of the comparison"])


if __name__ == "__main__":
    sys.exit(main())
