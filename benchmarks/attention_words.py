"""Error of an attention read in FP32 when queries and weights are one or two FP16 numbers.

Compares each form with the split reader's order of operations, on random keys and
values. It says nothing about the order of a sum inside the matrix units: a product of
two FP16 numbers is exact in FP32, and the sums here run in NumPy's order.
"""
import sys

import numpy as np

HEAD, CHUNK = 256, 64


def words(x, count):
    """FP16 numbers whose sum is x, as closely as `count` of them can give it."""
    parts, rest = [], x.astype(np.float32)
    for _ in range(count):
        part = rest.astype(np.float16)
        parts.append(part.astype(np.float32))
        rest = (rest - parts[-1]).astype(np.float32)
    return parts


def split(q, k, v):
    """The split reader: chains of eight products, a tree over 32 lanes, one chain for each channel."""
    lanes = np.zeros((len(k), 32), np.float32)
    for part in range(8):
        lanes += q[32 * part:32 * part + 32] * k[:, 32 * part:32 * part + 32]
    while lanes.shape[1] > 1:
        lanes = lanes[:, ::2] + lanes[:, 1::2]
    s = lanes[:, 0] * np.float32(1 / 16)
    peaks, sums, outs = [], [], []
    for at in range(0, len(k), CHUNK):
        peak = s[at:at + CHUNK].max()
        p = np.exp(s[at:at + CHUNK] - peak)
        out = np.zeros(HEAD, np.float32)
        for weight, value in zip(p, v[at:at + CHUNK]):
            out += weight * value
        peaks.append(peak), sums.append(p.sum(dtype=np.float32)), outs.append(out)
    w = np.exp(np.array(peaks) - max(peaks)).astype(np.float32)
    out, total = np.zeros(HEAD, np.float32), np.float32(0)
    for weight, part, count in zip(w, outs, sums):
        out, total = out + weight * part, total + weight * count
    return out / total


def matrix(q, k, v, query_words, weight_words):
    s = sum((k @ part).astype(np.float32) for part in words(q, query_words)) * np.float32(1 / 16)
    p = np.exp(s - s.max()).astype(np.float32)
    return sum(part @ v for part in words(p, weight_words)) / p.sum(dtype=np.float32)


def main():
    length = int(sys.argv[1]) if len(sys.argv) > 1 else 9313
    draw = np.random.default_rng(63)
    forms = [(1, 1), (2, 1), (1, 2), (2, 2)]
    errors = {form: [] for form in forms}
    exact = []
    for trial in range(40):
        # From flat to sharp weights.
        scale = np.float32(1 + trial % 4)
        k = draw.standard_normal((length, HEAD)).astype(np.float16).astype(np.float32)
        v = draw.standard_normal((length, HEAD)).astype(np.float16).astype(np.float32)
        q = scale * draw.standard_normal(HEAD).astype(np.float32)
        want = split(q, k, v)
        size = np.sqrt((want**2).mean())
        s = (k.astype(np.float64) @ q.astype(np.float64)) / 16
        p = np.exp(s - s.max())
        exact.append(np.sqrt(((p @ v / p.sum() - want) ** 2).mean()) / size)
        for form in forms:
            errors[form].append(np.sqrt(((matrix(q, k, v, *form) - want) ** 2).mean()) / size)
    print(f"{length} keys, {len(exact)} reads, median and largest relative error against the split reader")
    print(f"FP64: {np.median(exact):.1e} {max(exact):.1e}")
    for (queries, weights), found in errors.items():
        print(f"query words {queries}, weight words {weights}: {np.median(found):.1e} {max(found):.1e}")


main()
