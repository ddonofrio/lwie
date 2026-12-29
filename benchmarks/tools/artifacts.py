"""Canonical JSON, digests and durable files. The verifier, the ledger and the plots build on it."""

import hashlib
import json
import os

from tools.metrics import require


def encode(data):
    return (
        json.dumps(
            data,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
            ensure_ascii=False,
        )
        + "\n"
    ).encode()


def parse(raw):
    def pairs(fields):
        result = dict(fields)
        require(len(fields) == len(result), "Duplicate JSON key")
        return result

    obj = json.loads(raw, object_pairs_hook=pairs)
    encode(obj)  # require finite numeric observations, including exponents
    return obj


def read(path):
    return parse(path.read_bytes())


def write(path, data, mode="wb"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(mode) as f:
        f.write(encode(data))
        f.flush()
        os.fsync(f.fileno())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checksum(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


def inside(root, name):
    path = (root / name).resolve()
    require(
        path.is_relative_to(root.resolve()) and path.is_file(), f"Evidence file {name}"
    )
    return path


def checked(root, ref):
    p = inside(root, ref["path"])
    require(digest(p) == ref["sha256"], f"Evidence digest {p}")
    return read(p)


def lines(path):
    if path.exists():
        with path.open("rb") as fh:
            for line in fh:
                require(line.endswith(b"\n"), "Incomplete ledger line")
                yield parse(line)
