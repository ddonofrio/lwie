import re
import tempfile
import json
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

from tools import new_texts, splash


def counted(path, body=None, **_):
    """A server whose tokens are words of up to six letters and signs."""
    if path == "/v1/models":
        return {"data": [{"id": "stub"}]}
    return {"input_tokens": len(re.findall(r"\w{1,6}|[^\w\s]", body["messages"][0]["content"]))}


class Texts(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for name, count in (("one-1.0.0", 60), ("one-1.2.0", 60), ("windows-sys-0.1.0", 9)):
            for number in range(count):
                file = self.folder / "index" / name / f"src/f{number}.rs"
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text("\n".join(f"let {name[-3]}_{number}_{line} = {number} * {line};" for line in range(20)))

    def test_every_text_has_its_length_and_code_of_its_own(self):
        with mock.patch.object(new_texts, "REGISTRY", self.folder), mock.patch.object(splash, "call", counted):
            new_texts.make(self.folder / "texts.json", {"short": (100, 5), "long": (900, 4)})
        found = json.loads((self.folder / "texts.json").read_text())
        lines = []
        for name, tokens in (("short", 100), ("long", 900)):
            for text in found[name]:
                size = counted("", {"messages": [{"content": text}]})["input_tokens"]
                self.assertTrue(tokens - 3 <= size <= tokens, size)
                code = text.removeprefix(new_texts.HEAD).removesuffix(splash.TASK)
                lines += [line for line in code.splitlines()[1:-1] if line]
        self.assertEqual([line for line, count in Counter(lines).items() if count > 1], [])
        self.assertTrue(all(line.startswith("let 2_") for line in lines), "one version of a crate and no generated one")

    def test_more_texts_keep_those_there_and_take_code_that_none_has(self):
        path = self.folder / "texts.json"
        with mock.patch.object(new_texts, "REGISTRY", self.folder), mock.patch.object(splash, "call", counted), mock.patch.object(new_texts, "OWN", 200):
            new_texts.make(path, {"short": (100, 5), "long": (900, 2)})
            before = json.loads(path.read_text())
            new_texts.make(path, {"long": (900, 4)})
        after = json.loads(path.read_text())
        self.assertEqual((after["short"], after["long"][:2], len(after["long"])), (before["short"], before["long"], 4))
        lines = Counter(line for texts in after.values() for text in texts for line in text.splitlines()[4:-1] if line.startswith("let") and line.endswith(";"))
        self.assertEqual([line for line, count in lines.items() if count > 1], [])

    def test_too_little_source_is_an_error(self):
        with mock.patch.object(new_texts, "REGISTRY", self.folder), mock.patch.object(splash, "call", counted), self.assertRaises(ValueError):
            new_texts.make(self.folder / "texts.json", {"long": (90_000, 1)})

    def test_a_pool_goes_on_where_a_run_stopped(self):
        pool = new_texts.Pool({"code": "a"}, {"new": ["b", "c"]}, Counter({"new": 1}))
        self.assertEqual((pool["code"], pool["new"], pool["code"]), ("a", "c", "a"))
        with self.assertRaises(new_texts.Spent):
            pool["new"]


if __name__ == "__main__":
    unittest.main()
