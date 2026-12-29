"""Create the deterministic offline test archive from synthetic records."""

import gzip
import tarfile
import tempfile
from pathlib import Path

from tools.artifacts import digest
from tools.fixture import generate
from tools.validate import HOME, Bundle, validate


def pack():
    dest = HOME / "fixtures/offline-v1.tar.gz"
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "offline-v1"
        generate(folder)
        validate(Bundle(folder))
        with (
            dest.open("wb") as file,
            gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as zipped,
            tarfile.open(fileobj=zipped, mode="w") as tar,
        ):
            for path in sorted(folder.rglob("*")):
                if path.is_file():
                    info = tarfile.TarInfo(path.relative_to(tmp).as_posix())
                    info.size = path.stat().st_size
                    with path.open("rb") as f:
                        tar.addfile(info, f)
    dest.with_suffix(".sha256").write_text(f"{digest(dest)}  {dest.name}\n")


if __name__ == "__main__":
    pack()
