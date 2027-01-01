"""Extract a head from a synthetic donor, locally and over HTTP ranges."""
import contextlib
import hashlib
import http.server
import io
import struct
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import prediction_head as head

SHAPES = [("nextn.eh_proj", (64, 32), head.Q8_0)] + [
    (f"part{i:02}", (7 + i,), head.F32) for i in range(14)
]


def donor():
    """A donor directory with trunk entries around the head's 15."""
    entries, data = [], b""
    shapes = [("blk.31.x", (32,), 0)] + [("blk.32." + n, d, k) for n, d, k in SHAPES]
    for i, (name, dims, kind) in enumerate(shapes):
        size = head.byte_length(dims, kind)
        entry = head.text(name.encode()) + struct.pack(f"<I{len(dims)}Q", len(dims), *dims)
        entries.append(entry + struct.pack("<IQ", kind, len(data)))
        data += bytes((i * 31 + j) % 251 for j in range(size)) + bytes(-size % 32)
    directory = b"GGUF" + b"".join(entries)
    directory += bytes(-len(directory) % 32)
    return directory, data


class Ranges(http.server.BaseHTTPRequestHandler):
    whole = False

    def do_GET(self):
        body = self.server.body
        first, last = map(int, self.headers["Range"][6:].split("-"))
        part = body if self.whole else body[first : last + 1]
        self.send_response(200 if self.whole else 206)
        self.send_header("Content-Range", f"bytes {first}-{last}/{len(body)}")
        self.send_header("Content-Length", str(len(part)))
        self.end_headers()
        with contextlib.suppress(OSError):
            self.wfile.write(part)

    def log_message(self, *_):
        pass


class Head(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.directory, self.data = donor()
        for patch in (
            mock.patch.object(head, "DATA", len(self.directory)),
            mock.patch.object(head.sys, "stderr", io.StringIO()),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.donor = self.dir / "donor.gguf"
        self.donor.write_bytes(self.directory + self.data)
        self.model = self.dir / "model.gguf"
        self.model.touch()

    def written(self, source):
        out = io.BytesIO()
        self.assertEqual(
            head.write_head(str(source), out), hashlib.sha256(out.getvalue()).hexdigest()
        )
        return out.getvalue()

    def test_every_tensor_keeps_its_bytes_and_alignment(self):
        out = self.written(self.donor)
        entries = head.head_tensors(out)
        self.assertEqual(len(entries), 15)
        last = entries[-1]
        size = -(-head.byte_length(*last[1:3]) // 32) * 32
        base = len(out) - last[3] - size
        self.assertEqual(base % 32, 0)
        source = {e[0]: e for e in head.head_tensors(self.directory)}
        for name, dims, kind, offset in entries:
            n, start = head.byte_length(dims, kind), source[name][3]
            self.assertEqual((dims, kind), source[name][1:3])
            self.assertEqual(out[base + offset :][:n], self.data[start:][:n])

    def test_http_ranges_equal_the_local_donor(self):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Ranges)
        server.body = self.directory + self.data
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}/donor"
        self.assertEqual(self.written(url), self.written(self.donor))
        with mock.patch.object(Ranges, "whole", True):
            with self.assertRaisesRegex(ValueError, "different byte range"):
                self.written(url)

    def test_only_a_verified_head_reaches_the_model_folder(self):
        target = self.dir / head.NAME
        before = sorted(self.dir.iterdir())
        with self.assertRaisesRegex(ValueError, "identity record"):
            head.install(self.model, str(self.donor))
        self.assertEqual(sorted(self.dir.iterdir()), before)
        digest = hashlib.sha256(self.written(self.donor)).hexdigest()
        for _ in range(2):
            self.assertEqual(head.install(self.model, str(self.donor), digest), target)
        folder = self.dir / "safetensors"
        folder.mkdir()
        inside = head.install(folder, str(self.donor), digest)
        self.assertEqual(inside, folder / head.NAME)
        target.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "another digest"):
            head.install(self.model, str(self.donor), digest)
        self.assertEqual(target.read_bytes(), b"other")


if __name__ == "__main__":
    unittest.main()
