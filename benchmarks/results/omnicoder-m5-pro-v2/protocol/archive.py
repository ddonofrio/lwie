"""Package reviewed text evidence in deterministic, independently readable volumes."""

import io
import re
import tarfile
from pathlib import Path

from tools.metrics import require
from tools.validate import digest, read, write

VOLUME_BYTES = 42 * 1024**2
PRIVATE = re.compile(
    rb"/(?:Users|home)/|\bBearer\s+\S+|(?:api[_-]?key|authorization|access[_-]?token|password)['\"]?\s*[:=]"
    rb"|-----BEGIN [^-]*PRIVATE KEY|github_pat_|ghp_[A-Za-z0-9]{10,}|sk-[A-Za-z0-9_-]{16,}",
    re.I,
)


def review(path):
    require(path.is_file() and not path.is_symlink(), "Regular file required")
    with path.open("rb") as f:
        last = b""
        while chunk := f.read(262144):
            require(
                not PRIVATE.search(last + chunk),
                "Review sensitive content in " + path.name,
            )
            last = chunk[-160:]


def member_name(path):
    require(
        path.parts and not path.is_absolute() and ".." not in path.parts,
        "Relative evidence path",
    )
    require(
        all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", p) for p in path.parts),
        "Evidence path segment",
    )
    require(
        path.suffix in (".json", ".jsonl", ".sha256")
        or path.name in ("pins", "final-pins", "stderr.txt")
        or path.as_posix()
        in {
            "qualification/inputs/code-10000-lane1.txt",
            "qualification/inputs/code-10000-lane2.txt",
            "qualification/visits.csv",
        },
        "Text evidence only",
    )
    return path.as_posix()


def pack(work, release, members):
    require(bool(members), "Evidence files required")
    root = work.resolve()
    reviewed = {}
    for path in members:
        relative = path.relative_to(work)
        name = member_name(relative)
        require(
            name not in reviewed and path.resolve() == root / relative,
            "Unique local evidence path",
        )
        require(path.stat().st_size <= VOLUME_BYTES, "Single evidence file size")
        review(path)
        reviewed[name] = path
    release.mkdir(exist_ok=True, parents=True)
    require(
        not (release / "volumes.json").exists(), "Choose a fresh evidence destination"
    )
    queue = sorted(reviewed, key=lambda k: (Path(k).name, k), reverse=True)
    volumes = []
    while queue:
        name = f"traces-{len(volumes) + 1:03d}.tar.xz"
        file = release / name
        size = 0
        count = 0
        with tarfile.open(file, "x:xz", preset=3) as archive:
            while queue:
                path = reviewed[queue[-1]]
                if size + path.stat().st_size > VOLUME_BYTES:
                    break
                data = path.read_bytes()
                entry = tarfile.TarInfo(queue.pop())
                entry.size = len(data)
                size += entry.size
                archive.addfile(entry, io.BytesIO(data))
                count += 1
        volumes.append(dict(name=name, sha256=digest(file), members=count, size=size))
    write(release / "volumes.json", dict(version=1, volumes=volumes), "xb")


def unpack(release, dest):
    index = read(release / "volumes.json")
    require(index["version"] == 1 and index["volumes"], "Evidence index version")
    sources = []
    for i, item in enumerate(index["volumes"], 1):
        require(item["name"] == f"traces-{i:03d}.tar.xz", "Consecutive volume names")
        volume = release / item["name"]
        require(
            volume.is_file()
            and not volume.is_symlink()
            and digest(volume) == item["sha256"],
            "Evidence volume checksum",
        )
        sources.append((volume, item))
    dest.mkdir(parents=True, exist_ok=True)
    require(
        not dest.is_symlink() and not any(dest.iterdir()),
        "Use an empty evidence directory",
    )
    for volume, item in sources:
        size = 0
        count = 0
        with tarfile.open(volume, "r:xz") as archive:
            for info in archive:
                require(
                    info.isfile() and info.name == member_name(Path(info.name)),
                    "Regular evidence member",
                )
                path = dest / info.name
                size += info.size
                count += 1
                require(
                    0 <= info.size and size <= VOLUME_BYTES and not path.exists(),
                    "Member size and uniqueness",
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(info) as src, path.open("xb") as file:
                    file.write(src.read())
        require(
            size == item["size"] and count == item["members"],
            "Evidence member count and size",
        )
