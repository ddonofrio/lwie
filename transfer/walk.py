"""Requests of a client that works with Splash. walk.py OUT [short]"""
import json, sys, time, urllib.error, urllib.request

AT, NAME, OUT = 'http://127.0.0.1:8080/v1', 'qwen4-35b-a3b', sys.argv[1]
SHORT = sys.argv[2:] == ['short']
failed = 0

def send(body, path='/chat/completions'):
    data = json.dumps({'model': NAME, **body}).encode()
    request = urllib.request.Request(AT + path, data, {'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=300) as reply:
            return reply.status, reply.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()

def check(name, passed, seen):
    global failed
    failed += not passed
    print('ok  ' if passed else 'FAIL', name, '|', str(seen).replace('\n', ' ')[:500], flush=True)

def ready():
    for _ in range(300):
        try:
            with urllib.request.urlopen(AT + '/models', timeout=5) as reply:
                if any(one['id'] == NAME for one in json.load(reply)['data']):
                    return True
        except OSError:
            pass
        time.sleep(1)
    return False

started = time.monotonic()
check('the model loads', ready(), f'{time.monotonic() - started:.0f} s')
TEXT = [{'role': 'user', 'content': 'Write four sentences about the moons of Jupiter.'}]
BASE = {'messages': TEXT, 'max_tokens': 160, 'enable_thinking': False}

def reply(extra):
    status, text = send({**BASE, **extra})
    if status != 200:
        return status, text
    message = json.loads(text)['choices'][0]['message']
    return status, message.get('content') or ''

CASES = {
    'usual': {},
    'top_k 0, top_p 1': {'temperature': 0.7, 'top_k': 0, 'top_p': 1.0},
    'top_k 0, top_p 1, penalties': {'temperature': 0.7, 'top_k': 0, 'top_p': 1.0, 'presence_penalty': 0.5, 'repeat_penalty': 1.1},
}
if not SHORT:
    CASES |= {
        'top_k -1, top_p 0.9': {'temperature': 0.7, 'top_k': -1, 'top_p': 0.9},
        'top_k 1000': {'temperature': 0.7, 'top_k': 1000, 'top_p': 0.95},
        'presence and frequency': {'presence_penalty': 1.0, 'frequency_penalty': 0.5},
        'repetition, temperature 0': {'temperature': 0, 'repeat_penalty': 1.3},
    }
for name, extra in CASES.items():
    status, text = reply({**extra, 'seed': 7})
    check(name, status == 200 and len(text) > 80, (status, text))
    if not SHORT:
        again = reply({**extra, 'seed': 7})
        check(name + ', the same seed again', again == (status, text), again if again != (status, text) else 'equal')
if SHORT:
    sys.exit(failed > 0)

loop = {'messages': [{'role': 'user', 'content': 'Repeat the word yes 60 times, separated by spaces.'}], 'enable_thinking': False, 'temperature': 0}
plain, changed = (reply({**loop, **extra}) for extra in ({}, {'frequency_penalty': 2.0}))
check('a frequency penalty stops a repetition', changed[1].count('yes') < plain[1].count('yes'), (plain[1].count('yes'), changed[1].count('yes')))

for name, extra in {'a penalty of 3': {'presence_penalty': 3}, 'JSON': {'response_format': {'type': 'json_object'}},
                    'an image': {'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AAAA'}}]}]}}.items():
    status, text = reply(extra)
    check(f'{name} is refused', 400 <= status < 500, (status, text))

status, text = send({'messages': [{'role': 'user', 'content': 'Name a moon of Jupiter.'}], 'max_tokens': 512, 'stream': True})
open(f'{OUT}/stream.txt', 'w').write(text)
lines = [line[6:] for line in text.splitlines() if line.startswith('data: ')]
deltas = [choice['delta'] for line in lines if line != '[DONE]' for choice in json.loads(line).get('choices', [])]
parts = {key: ''.join(delta.get(key) or '' for delta in deltas) for key in ('reasoning_content', 'content')}
check('a stream has reasoning, an answer and an end', lines[-1:] == ['[DONE]'] and all(parts.values()), (status, parts))
sys.exit(failed > 0)
