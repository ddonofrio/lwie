"""Compare prompts.json with a running Splash. It renders and counts, without inference."""
import argparse
import json
import urllib.request
from pathlib import Path

CASES = Path(__file__).with_name("prompts.json")
# /tokenize reads a control token that a message only quotes as the token
# itself, so this case is compared by its text and count.
QUOTED = "quoted control token"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8123")
    base = parser.parse_args().base

    def call(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(base + path, data, {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=60) as reply:
            return json.load(reply)

    model = call("/v1/models")["data"][0]["id"]
    failed = 0
    for case in json.loads(CASES.read_text(encoding="utf-8")):
        body = {"model": model, **case["request"]}
        text = call("/apply-template", body)["prompt"]
        count = call("/v1/chat/completions/count_tokens", body)["input_tokens"]
        checks = {"text": text == case["text"], "count": count == case["input_tokens"]}
        if case["name"] != QUOTED:
            ids = call("/tokenize", {"content": text, "add_special": False})["tokens"]
            checks["ids"] = ids == case["ids"]
        failed += not all(checks.values())
        print(case["name"], checks)
    raise SystemExit(f"{failed} cases differ" if failed else 0)


if __name__ == "__main__":
    main()
