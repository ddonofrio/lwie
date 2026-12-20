"""Verify a deterministic reference through the local streaming endpoint."""
import argparse
import hashlib
import http.client
from itertools import zip_longest
import json
import os
from pathlib import Path
import time
from urllib.parse import urlsplit


def measure(url, model, prompt, expected, reference, key=None):
    target = urlsplit(url)
    if target.scheme != 'http' or target.hostname not in ('127.0.0.1', 'localhost', '::1'):
        raise ValueError('Use the loopback HTTP address of the test daemon')
    connection = http.client.HTTPConnection(target.hostname, target.port, timeout=600)
    headers = {'Content-Type': 'application/json'}
    if key:
        headers['Authorization'] = 'Bearer ' + key
    body = dict(model=model, prompt=prompt, max_tokens=len(expected), temperature=0,
                lwie_details=True, stream=True, stream_options={'include_usage': True})
    ids, text, stamps = [], [], []
    timing = usage = None
    finished = False
    try:
        start = time.monotonic_ns()
        connection.request('POST', target.path.rstrip('/') + '/completions',
                           json.dumps(body, separators=(',', ':')), headers)
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f'HTTP {response.status} from local completion endpoint')
        for line in response:
            if not line.startswith(b'data:'):
                continue
            if line[5:].strip() == b'[DONE]':
                finished = True
                break
            chunk = json.loads(line[5:])
            if 'error' in chunk:
                raise ValueError(chunk['error']['message'])
            if chunk.get('choices'):
                text.append(chunk['choices'][0]['text'])
            if 'lwie_token_id' in chunk:
                ids.append(chunk['lwie_token_id'])
                stamps.append(time.monotonic_ns() - start)
            if 'lwie_timing' in chunk:
                timing = chunk['lwie_timing']
            if chunk.get('usage'):
                usage = chunk['usage']
        elapsed = time.monotonic_ns() - start
    finally:
        connection.close()
    if not finished or not usage or not timing:
        raise ValueError('Expected final timing, usage and a completed stream')
    for index, (actual, wanted) in enumerate(zip_longest(ids, expected)):
        if actual != wanted:
            raise ValueError(f'Mismatched token ID at {index}')
    output = ''.join(text).encode()
    if output != reference:
        raise ValueError('Output bytes differ from reference')
    if usage['completion_tokens'] != len(ids) or usage['prompt_tokens'] != len(prompt):
        raise ValueError('Token accounting differs from reference')
    return dict(model=model, usage=usage, server=timing, times_ns=stamps, elapsed_ns=elapsed,
                output_sha256=hashlib.sha256(output).hexdigest(),
                ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8080/v1')
    parser.add_argument('--model', required=True)
    parser.add_argument('--prompt', type=Path, required=True, help='JSON input IDs')
    parser.add_argument('--expected', type=Path, required=True, help='JSON output IDs')
    parser.add_argument('--bytes', type=Path, required=True, help='Reference output bytes')
    args = parser.parse_args()
    prompt = json.loads(args.prompt.read_text())
    expected = json.loads(args.expected.read_text())
    reference = args.bytes.read_bytes()
    for visit in ('first', 'reset'):
        record = measure(args.url, args.model, prompt, expected, reference, os.getenv('LWIE_API_KEY'))
        print(json.dumps(dict(visit=visit, **record)), flush=True)


if __name__ == '__main__':
    main()
