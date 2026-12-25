"""Record replies that repeat their prompt or themselves, for the replay of issue 121.

  generate REQUESTS OUT              ask the Splash server on port 8123: 4 sampled and 4 greedy replies
  texts OUT --splash-source DIR --model-root DIR     OUT/{sampled,greedy}/texts, as fidelity.py writes them

Replies are asked for without reasoning. PYTHONPATH must name the checkout's benchmarks/ folder.
"""
import argparse, json, sys, urllib.request, uuid
from pathlib import Path
import fidelity

LIMIT = 2050  # prompt and reply: the captures hold 2,057 tokens


def ask(body):
    request = urllib.request.Request('http://127.0.0.1:8123/v1/chat/completions', json.dumps(body).encode(),
                                     {'Content-Type': 'application/json'})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=600) as reply:
        return json.load(reply)


def generate(requests, out):
    models = json.load(urllib.request.urlopen('http://127.0.0.1:8123/v1/models'))
    for kind, sampler in (('sampled', {}), ('greedy', {'temperature': 0})):
        visits = []
        for item in json.loads(requests.read_text()):
            body = {'model': models['data'][0]['id'], 'messages': item['messages'], 'max_tokens': 1000, 'stream': False,
                    'cache_salt': str(uuid.uuid4()), 'chat_template_kwargs': {'enable_thinking': False}, **sampler}
            reply = ask(body)
            choice, usage = reply['choices'][0], reply['usage']
            assert not (choice['message'].get('reasoning_content') or choice['message'].get('reasoning')), 'it reasoned'
            assert usage['prompt_tokens'] + usage['completion_tokens'] <= LIMIT, (item['name'], usage)
            visits.append({**item, 'name': kind[0] + '-' + item['name'], 'content': choice['message']['content'],
                           'reasoning': '', 'finish_reason': choice['finish_reason'],
                           'prompt_tokens': usage['prompt_tokens'], 'completion_tokens': usage['completion_tokens']})
            print(kind, item['name'], usage, choice['finish_reason'], reply.get('timings'), flush=True)
        (out / kind).mkdir(parents=True, exist_ok=True)
        (out / kind / 'visits.json').write_text(json.dumps(visits, indent=1))


def texts(out, source, model_root):
    _, encode = fidelity.splash_tokenizer(source, model_root)
    from server.chat_templates import render_chat_template, template_options
    from server.tokenization import load_tokenizer
    tokenizer = load_tokenizer(model_root / 'tokenizer')
    options = template_options(reasoning_effort=None, preserve_thinking=None, tools=None, add_generation_prompt=True,
                               enable_thinking=False)
    render = lambda messages: render_chat_template(tokenizer, messages, {'tokenize': False, **options})[0]
    fidelity.reply_text = lambda visit: visit['content'] + (fidelity.TURN_END if visit['finish_reason'] == 'stop' else '')
    for kind in ('sampled', 'greedy'):
        visits = json.loads((out / kind / 'visits.json').read_text())
        for entry in fidelity.prepare(visits, render, encode, out / kind / 'texts'):
            print(entry['name'], entry['prompt'], entry['reply'], 'emitted', entry['emitted'])


parser = argparse.ArgumentParser(description=__doc__)
commands = parser.add_subparsers(dest='command', required=True)
one = commands.add_parser('generate'); one.add_argument('requests', type=Path); one.add_argument('out', type=Path)
two = commands.add_parser('texts'); two.add_argument('out', type=Path)
two.add_argument('--splash-source', type=Path, required=True); two.add_argument('--model-root', type=Path, required=True)
args = parser.parse_args()
generate(args.requests, args.out) if args.command == 'generate' else texts(args.out, args.splash_source, args.model_root)
