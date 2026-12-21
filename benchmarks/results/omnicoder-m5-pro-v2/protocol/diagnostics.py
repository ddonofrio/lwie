"""Build distinct narrative and dialogue tasks for block D from original text."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from tools.metrics import require
from tools.validate import digest, write

OPEN = "<|im_start|>user\n"
REPLY = "<|im_end|>\n<|im_start|>assistant\n"
NEXT = "<|im_end|>\n" + OPEN
READY = REPLY + "<think>\n\n</think>\n\n"


def parts(kind):
    sites = [
        "east pier",
        "ferry stop",
        "old fort",
        "fish market",
        "tidal pool",
        "light station",
        "railway arch",
    ]
    objects = [
        "a tin cup",
        "a heavy compass",
        "a faded photograph",
        "a white feather",
        "a page from a log",
        "a chipped oar",
        "a wet envelope",
        "a tiny bell",
    ]
    actions = [
        "check the tide",
        "find the owner",
        "wake the captain",
        "speak to the pilot",
        "study the shallow water",
        "submit a new chart",
    ]
    weather = [
        "as the fog lifted",
        "after the rain",
        "at low tide",
        "in the warm light",
        "during the storm",
    ]
    body = []
    for i in range(420):
        place = sites[i % len(sites)]
        obj = objects[i % len(objects)]
        when = weather[i % len(weather)]
        act = actions[i % len(actions)]
        if kind == "prose":
            body.append(
                f"On day {i + 1} Ada walked to the {place} {when}. She found {obj} where the waves had left a band of seaweed. "
                f"Jules wanted to {act} first. By evening the harbor had fallen silent and the two friends went home together.\n\n"
            )
        elif kind == "conversation":
            body.append(
                f"Where were you on day {i + 1}? What happened next?"
                + REPLY
                + f"I went to the {place} {when}. When I found {obj} I asked Jules to {act}. "
                "We recorded the find in the harbor log before going home." + NEXT
            )
        else:
            raise ValueError("Choose prose or conversation")
    if kind == "prose":
        prefix = OPEN + "Here are excerpts from Ada's diary.\n\n"
        suffix = (
            "\n\nWrite the next chapter of this novel in English. Tell the story in 4,000 words of continuous literary prose. "
            "Follow Ada and Jules on a single night as they take a fishing boat through the storm, rescue the missing pilot, "
            "and discover the history of the abandoned lighthouse. Build the scenes slowly, with sensory details."
            + READY
            + "The first sign of trouble came when the bell at the end of the pier rang twice. Ada"
        )
    else:
        prefix = OPEN
        suffix = (
            "Switch to an oral history interview. Write a dialogue of 100 question and answer pairs between a journalist "
            "and Ada about the history of the harbor, local families, discoveries, sailing and rescue work. "
            "Alternate their names and use two or more natural sentences for each answer. Start with childhood and work up to last night."
            + READY
            + "Journalist: What do you remember about your first morning here?\n\nAda: I remember"
        )
    return [dict(text=t, special=True) for t in (prefix, "".join(body), suffix)]


def stitch(token_lists):
    start, body, end, *notes = token_lists
    size = 10_000 - len(start) - len(end)
    require(0 < size <= len(body), "Sufficient source text for a 10K input")
    if not notes:
        return start + body[:size] + end, 0, size
    # Keep complete exchanges. An extract from the diary fills the first user turn.
    diary, separator = notes
    stop = size - len(separator)
    while stop >= len(start) and body[stop - len(start) : stop] != start:
        stop -= 1
    require(stop >= len(start), "Complete dialogue exchange")
    extract = diary[: size - stop - len(separator)] + separator
    return start + extract + body[:stop] + end, len(extract), stop


def build(work):
    out = work / "diagnostics.json"
    require(not out.exists(), "Use a fresh protocol for newly generated fixtures")
    meta = dict(parent=digest(work / "inputs.json"), cases={})
    for kind in ("prose", "conversation"):
        segments = parts(kind)
        inputs = segments.copy()
        if kind == "conversation":
            inputs += [parts("prose")[1], dict(text="\n\n", special=False)]
        output = subprocess.check_output(
            [work / "tokenize", work / "model.gguf"], input=json.dumps(inputs).encode()
        )
        tokens, lead, size = stitch([json.loads(line) for line in output.splitlines()])
        require(len(tokens) == 10_000, "10K diagnostic")
        key = f"{kind}-10000-lane1"
        path = Path("inputs", key + "-d.json")
        write(work / "source" / path, tokens, "xb")
        meta["cases"][key] = dict(
            input_ids=len(tokens),
            diary_lead=lead,
            prefix_length=size,
            user=segments[0]["text"],
            task=segments[2]["text"],
            source_sha256=hashlib.sha256(segments[1]["text"].encode()).hexdigest(),
            tokens=dict(path=str(path), sha256=digest(work / "source" / path)),
        )
    write(out, meta, "xb")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
