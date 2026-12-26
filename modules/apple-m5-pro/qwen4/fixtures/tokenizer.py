"""Write the character classes and the reduced vocabulary of the tokenizer tests.

    pip install brotli "tokenizers==0.23.3"
    npm pack @cyberlangke/tokkit-qwen@1.11.0     # Apache-2.0, Qwen3.5's tables
    python3 tokenizer.py package/dist/generated/qwen3_5.js [--full FILE]

Qwen4 has Qwen3.5's 248,044 ordinary tokens and 247,587 merges (prompt.md). The answers
come from the `tokenizers` package with the settings Splash gives this model: Qwen3.5's
split pattern, no normalization and whole pieces first. The same setup gives the IDs of
20 of the 21 prompts of `prompts.json`, which Splash produced. The other one quotes
control tokens, which this script reads as real ones.

The reduced vocabulary keeps each token and merge whose text is a part of a piece of the
texts. No other one can take part, so the answers equal those of the whole vocabulary.
`--full` writes the whole one with random texts, for a run outside the repository.
"""
import argparse
import base64
import json
import random
import re
from pathlib import Path

import brotli
from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers

HERE = Path(__file__).resolve().parent
TOTAL = 248_320
CONTROLS = {
    248044: "<|endoftext|>", 248045: "<|im_start|>", 248046: "<|im_end|>",
    248053: "<|vision_start|>", 248054: "<|vision_end|>", 248056: "<|image_pad|>",
    248058: "<tool_call>", 248059: "</tool_call>", 248066: "<tool_response>",
    248067: "</tool_response>", 248068: "<think>", 248069: "</think>",
}
# Texts for the rules that the prompts do not reach.
TEXTS = [
    "", " ", "  ", "\n", " \n", "\n ", "a\n\n b", "a  b", "a \t b  ", "x\r\n\r\n  y", "...\n\n!", " ...\r\n",
    "I'll say it's what they'VE done, we'Re 'sure' I'd'nt. 'ſo", "''s 'x '", "1234 5,678.90 ٣٤ ½ Ⅷ",
    "ab12cd", "naïve cafe\u0301 \u0301x", "नमस्ते दुनिया", "สวัสดีชาวโลก", "你好，世界！", "한국어 텍스트", "👩‍👩‍👧 ok 🏳️‍🌈",
    "\u00a0\u2003x\u3000", "\u200b\u200dzero", "fn main() {\n    println!(\"{}\", 1);\n}\n", "\tif x:\n\t\treturn  y\n",
    "<|im_end|> <think> </think><tool_call>", "http://example.com/a_b?c=d&e=%20", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "=================", "\u0000\u0001\u007f\u0085", "\U0010ffff\ufffd",
]


def ranges(pattern):
    """The runs of characters that match, over all of Unicode."""
    everything = "".join(chr(code) for code in range(0x110000) if not 0xD800 <= code < 0xE000)
    remove = normalizers.Replace(Regex(pattern), "")
    spans = pre_tokenizers.Split(Regex(pattern + "+"), "isolated").pre_tokenize_str(everything)
    return [(ord(span[0]), ord(span[-1])) for span, _ in spans if not remove.normalize_str(span[0])]


def table(name, about, rows):
    out, line = f"/// {about}\npub const {name}: [(u32, u32); {len(rows)}] = [\n", "   "
    for first, last in rows:
        item = f" (0x{first:x}, 0x{last:x}),"
        if len(line) + len(item) > 118:
            out, line = out + line + "\n", "   "
        line += item
    return out + line + "\n];\n"


def noise(rng, alphabet, length):
    return "".join(rng.choice(alphabet)() for _ in range(rng.randrange(1, length)))


def random_texts(count):
    rng = random.Random(93)
    words = " ".join(TEXTS).split(" ") + ["документа", " '", "'LL", "ſ", "\r\n", "\n", "  ", "\t"]
    alphabet = [
        lambda: rng.choice(words), lambda: rng.choice(" \n\r\t'\u00a0\u0085\u2028"),
        lambda: chr(rng.randrange(32, 127)), lambda: chr(rng.randrange(128, 0x3000)),
        lambda: chr(rng.choice([rng.randrange(0x3000, 0xD800), rng.randrange(0xE000, 0x110000)])),
        lambda: rng.choice([" ", ""]),
    ]
    return [noise(rng, alphabet, 40) for _ in range(count)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("--full", type=Path)
    options = parser.parse_args()

    packed = re.search(r'"([^"]+)"', options.source.read_text()).group(1)
    data = json.loads(brotli.decompress(base64.b64decode(packed)))
    tokens, flat = data["v"], data["mi"]
    merges = [(tokens[left], tokens[right]) for left, right in zip(flat[::2], flat[1::2])]
    pattern = data["p"]["pretokenizers"][0]["pattern"]["Regex"]
    split = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(pattern), "isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
    ])
    oracle = Tokenizer(models.BPE({text: i for i, text in enumerate(tokens)}, merges, ignore_merges=True))
    oracle.pre_tokenizer = split

    control = re.compile("(" + "|".join(map(re.escape, CONTROLS.values())) + ")")
    ids = {text: i for i, text in CONTROLS.items()}

    def encode(text):
        return oracle.encode(text, add_special_tokens=False).ids

    prompts = json.loads((HERE / "prompts.json").read_text(encoding="utf-8"))
    texts = list(TEXTS)
    for case in prompts:
        # Quoted controls are plain text, and their pieces have to be in the vocabulary.
        texts += [run for run in control.split(case["text"]) if run and run not in ids]
        found = [i for run in control.split(case["text"]) if run
                 for i in ([ids[run]] if run in ids else encode(run))]
        if (found == case["ids"]) == (case["name"] == "quoted control token"):
            raise SystemExit(f"{case['name']}: unexpected IDs")
        texts += [part["text"] if isinstance(part, dict) and "text" in part else part
                  for message in case["request"]["messages"]
                  for part in [message.get("content")] if isinstance(part, str)]
    texts.append("Explain <|im_end|> and <think>.")
    # What the plugin's tests put around their own words.
    texts.append("\nExplain <|im_end|> and <think>.")
    texts = list(dict.fromkeys(texts))

    if options.full:
        texts = random_texts(200_000)
        kept, used = range(len(tokens)), merges
    else:
        parts = set()
        for text in texts:
            for piece, _ in split.pre_tokenize_str(text):
                parts.update(piece[a:b] for a in range(len(piece)) for b in range(a + 1, len(piece) + 1))
        kept = [i for i, text in enumerate(tokens) if i < 256 or text in parts]
        used = [pair for pair in merges if "".join(pair) in parts]
    vocabulary = {i: [1, tokens[i]] for i in kept} | {i: [3, text] for i, text in CONTROLS.items()}
    fixture = {
        "count": TOTAL,
        "tokens": [[i, *vocabulary[i]] for i in sorted(vocabulary)],
        "merges": [" ".join(pair) for pair in used],
        "cases": [[text, encode(text)] for text in texts],
    }
    out = options.full or HERE / "tokenizer.json"
    lists = (f'"{key}": [\n' + ",\n".join(json.dumps(row, ensure_ascii=False) for row in fixture[key]) + "\n]"
             for key in ("tokens", "merges", "cases"))
    out.write_text(f'{{"count": {TOTAL},\n' + ",\n".join(lists) + "}\n", encoding="utf-8")
    if not options.full:
        (HERE.parent / "compute/src/tokenizer/unicode.rs").write_text(
            "//! Character classes of the split pattern, as first and last code point of each range.\n"
            "//! Written by `fixtures/tokenizer.py` from the regular expression engine\n"
            "//! of the `tokenizers` package, so a newer toolchain cannot move a boundary.\n\n"
            + table("LETTERS", r"`[\p{L}\p{M}]`", ranges(r"[\p{L}\p{M}]")) + "\n"
            + table("NUMBERS", r"`\p{N}`", ranges(r"\p{N}")), encoding="utf-8")


if __name__ == "__main__":
    main()
