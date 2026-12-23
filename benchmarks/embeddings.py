"""Compare embedding services and measure generation beside embedding requests.

`agree` compares unit vectors for the same input IDs. `load` measures one
greedy generation request alone and with embedding requests arriving at a
fixed interval, in ABBA order. Both print one JSON record per line.
"""
import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import struct
import threading
import time
import urllib.request


def post(url, body):
    request = urllib.request.Request(url, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return urllib.request.urlopen(request, timeout=600)


def embed(base, model, ids):
    """The vector's little-endian 32-bit bytes and the request time."""
    start = time.monotonic_ns()
    with post(base + '/v1/embeddings', {'model': model, 'input': ids, 'encoding_format': 'base64'}) as reply:
        body = reply.read()
    elapsed = time.monotonic_ns() - start
    return vector(json.loads(body), len(ids)), elapsed


def vector(reply, tokens):
    """The one vector of a reply that counted exactly the supplied IDs."""
    counted = reply['usage']['prompt_tokens']
    if counted != tokens:
        raise ValueError(f'The service counted {counted} tokens for {tokens} IDs')
    return base64.b64decode(reply['data'][0]['embedding'])


def compare(a, b):
    """Cosine similarity and largest absolute difference of two vectors."""
    if len(a) != len(b) or not a or len(a) % 4:
        raise ValueError('Compare vectors of one size')
    x, y = (struct.unpack(f'<{len(v) // 4}f', v) for v in (a, b))
    norms = math.sqrt(math.fsum(v * v for v in x) * math.fsum(v * v for v in y))
    if not norms or not math.isfinite(norms):
        raise ValueError('Compare finite nonzero vectors')
    return {'cosine': math.fsum(p * q for p, q in zip(x, y)) / norms,
            'max_abs': max(abs(p - q) for p, q in zip(x, y))}


def agree(args):
    sdk = {}
    if args.sdk:
        for line in args.sdk.read_text().splitlines():
            record = json.loads(line)
            if 'unit_hex' in record:
                sdk[Path(record['input']).resolve()] = bytes.fromhex(record['unit_hex'])
    for path in args.inputs:
        ids = json.loads(path.read_text())
        rows = {'lwie': [], 'reference': []}
        for _ in range(args.visits):
            for name, base in (('lwie', args.lwie), ('reference', args.reference)):
                if base:
                    rows[name].append(embed(base, args.model, ids))
        record = {'input': str(path), 'tokens': len(ids)}
        for name, visits in rows.items():
            if visits:
                record[name + '_ns'] = [ns for _, ns in visits]
                record[name + '_stable'] = len({v for v, _ in visits}) == 1
        ours = rows['lwie'][0][0] if rows['lwie'] else sdk[path.resolve()]
        if rows['reference']:
            record.update(compare(ours, rows['reference'][0][0]))
        if rows['lwie'] and path.resolve() in sdk:
            record['sdk_identical'] = ours == sdk[path.resolve()]
        print(json.dumps(record), flush=True)


def generate(args, prompt):
    body = {'model': args.model, 'prompt': prompt, 'max_tokens': args.outputs, 'temperature': 0, 'stream': True,
            'stream_options': {'include_usage': True}}
    start = time.monotonic_ns()
    text, tokens, first, last = [], None, None, None
    with post(args.lwie + '/v1/completions', body) as reply:
        for line in reply:
            if not line.startswith(b'data:') or line[5:].strip() == b'[DONE]':
                continue
            part = json.loads(line[5:])
            if 'error' in part:
                raise RuntimeError(part['error'])
            if part.get('usage'):
                tokens = part['usage']['completion_tokens']
            if part.get('choices') and part['choices'][0].get('text'):
                last = time.monotonic_ns()
                first = first or last
                text.append(part['choices'][0]['text'])
    return {'first_text_ns': first - start, 'generation_ns': last - first, 'tokens': tokens,
            'sha256': hashlib.sha256(''.join(text).encode()).hexdigest()}


def load(args):
    prompt, ids = (json.loads(p.read_text()) for p in (args.prompt, args.input))
    embed(args.lwie, args.model, ids)
    generate(args, prompt)
    digests = set()
    for mixed in [False, True, True, False] * args.rounds:
        done, latencies, errors, workers = threading.Event(), [], [], []

        def one():
            try:
                latencies.append(embed(args.lwie, args.model, ids)[1])
            except Exception as error:
                errors.append(str(error))

        def arrivals():
            while not done.wait(args.interval):
                workers.append(threading.Thread(target=one))
                workers[-1].start()

        source = threading.Thread(target=arrivals)
        if mixed:
            source.start()
        try:
            record = generate(args, prompt)
        finally:
            done.set()
            if mixed:
                source.join()
            for worker in workers:
                worker.join()
        digests.add(record['sha256'])
        print(json.dumps(dict(record, mixed=mixed, embedding_ns=latencies, embedding_errors=errors)), flush=True)
    print(json.dumps({'generation_unchanged': len(digests) == 1}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--lwie', default='http://127.0.0.1:8080',
                        help='base URL of the daemon; empty compares the SDK output with the reference')
    parser.add_argument('--model', default='omnicoder-9b')
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser('agree')
    p.add_argument('--reference', help='base URL of llama-server --embeddings --pooling last')
    p.add_argument('--sdk', type=Path, help='output of the SDK embeddings example')
    p.add_argument('--visits', type=int, default=5)
    p.add_argument('inputs', type=Path, nargs='+', help='JSON arrays of token IDs')
    p.set_defaults(run=agree)
    p = commands.add_parser('load')
    p.add_argument('--interval', type=float, default=1, help='seconds between embedding arrivals')
    p.add_argument('--outputs', type=int, default=512)
    p.add_argument('--rounds', type=int, default=2)
    p.add_argument('prompt', type=Path, help='generation prompt IDs')
    p.add_argument('input', type=Path, help='embedding input IDs')
    p.set_defaults(run=load)
    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
