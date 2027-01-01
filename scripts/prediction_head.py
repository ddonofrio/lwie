#!/usr/bin/env python3
"""Write the Qwen3.5-9B prediction head that LWIE loads beside OmniCoder-9B.

    python3 -B scripts/prediction_head.py MODEL.gguf
    python3 -B scripts/prediction_head.py MODEL.gguf --donor Qwen3.5-9B-Q8_0.gguf

Reads the 15 blk.32 tensors, 259 MB, from the pinned donor over HTTPS or from
a local copy. Writes nextn-only.gguf in MODEL's folder, or in MODEL if it is a
folder of safetensors, after its SHA-256 matches the identity record.
"""
import argparse
import hashlib
import os
import struct
import sys
import tempfile
import urllib.request
from pathlib import Path

DONOR = (
    "https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF/resolve/"
    "9716a636ee4bddc3fed678220b7a33dd2a4160ae/Qwen3.5-9B-Q8_0.gguf"
)
NAME = "nextn-only.gguf"
DIGEST = "457b709936561a2da5b4b69b26358ea895c2270d4203574c958dc8d19414a944"
# The donor's tensor data starts here. Its directory lies before this offset.
DATA = 10_969_440
PREFIX = b"blk.32."
F32, Q8_0 = 0, 8
CHUNK = 1 << 20


def fetch(donor, start, length):
    """Yield exactly `length` bytes of the donor from `start`."""
    if donor.startswith(("http://", "https://")):
        last = start + length - 1
        request = urllib.request.Request(
            donor, headers={"Range": f"bytes={start}-{last}", "User-Agent": "lwie"}
        )
        source = urllib.request.urlopen(request, timeout=60)
        expected = f"bytes {start}-{last}/"
        if source.status != 206 or not source.headers.get(
            "Content-Range", ""
        ).startswith(expected):
            source.close()
            raise ValueError("The server returned a different byte range")
    else:
        source = open(donor, "rb")
        source.seek(start)
    with source:
        while length:
            block = source.read(min(length, CHUNK))
            if not block:
                raise ValueError("The donor ended early")
            length -= len(block)
            yield block


def head_tensors(directory):
    """The head's (name, dimensions, type, offset) entries, sorted by name.

    Each entry is located by its length-prefixed name in the directory.
    """
    found = []
    at = directory.find(PREFIX)
    while at >= 0:
        (size,) = struct.unpack_from("<Q", directory, at - 8)
        name = directory[at : at + size]
        (rank,) = struct.unpack_from("<I", directory, at + size)
        if not 0 < rank <= 4:
            raise ValueError("Unexpected tensor directory")
        dims = struct.unpack_from(f"<{rank}Q", directory, at + size + 4)
        kind, offset = struct.unpack_from("<IQ", directory, at + size + 4 + 8 * rank)
        found.append((name, dims, kind, offset))
        at = directory.find(PREFIX, at + size)
    if len(found) != 15 or any(t[2] not in (F32, Q8_0) for t in found):
        raise ValueError("Expected the 15 F32 and Q8_0 tensors of the prediction head")
    return sorted(found)


def byte_length(dims, kind):
    count = 1
    for d in dims:
        count *= d
    return count * 4 if kind == F32 else count // 32 * 34


def text(value):
    return struct.pack("<Q", len(value)) + value


def write_head(donor, out):
    tensors = head_tensors(b"".join(fetch(donor, 0, DATA)))
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 2)
    header += text(b"general.architecture") + struct.pack("<I", 8) + text(b"qwen35")
    header += text(b"general.file_type") + struct.pack("<II", 4, 7)
    offset = 0
    for name, dims, kind, _ in tensors:
        header += text(name) + struct.pack(f"<I{len(dims)}Q", len(dims), *dims)
        header += struct.pack("<IQ", kind, offset)
        offset += -(-byte_length(dims, kind) // 32) * 32
    header += bytes(-len(header) % 32)
    digest = hashlib.sha256(header)
    out.write(header)
    for name, dims, kind, start in tensors:
        length = byte_length(dims, kind)
        print(f"{name.decode()}  {length / 1e6:.1f} MB", file=sys.stderr)
        for block in fetch(donor, DATA + start, length):
            digest.update(block)
            out.write(block)
        padding = bytes(-length % 32)
        digest.update(padding)
        out.write(padding)
    return digest.hexdigest()


def install(model, donor, expected=DIGEST):
    if not (model.is_file() or model.is_dir()):
        raise ValueError(f"{model} is missing")
    folder = model if model.is_dir() else model.parent
    target = folder / NAME
    if target.exists():
        with target.open("rb") as f:
            digest = hashlib.sha256()
            while block := f.read(CHUNK):
                digest.update(block)
        if digest.hexdigest() == expected:
            return target
        raise ValueError(f"{target} has another digest. Move it away and run again")
    handle, temporary = tempfile.mkstemp(dir=folder, prefix=NAME + ".")
    try:
        with os.fdopen(handle, "wb") as out:
            if write_head(donor, out) != expected:
                raise ValueError("The head differs from the identity record")
        os.chmod(temporary, 0o644)
        os.replace(temporary, target)
    except BaseException:
        os.unlink(temporary)
        raise
    return target


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", type=Path, help="GGUF the head goes beside")
    parser.add_argument("--donor", default=DONOR, help="URL or local donor file")
    args = parser.parse_args()
    try:
        print(install(args.model, args.donor))
    except (OSError, ValueError) as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
