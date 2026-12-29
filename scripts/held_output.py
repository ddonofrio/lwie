"""Check on a real model that replies keep to what each request declares.

Start a service with the model first, then: python3 -B scripts/held_output.py [URL]
LWIE_API_KEY gives the key of a service that asks for one."""
import json
import os
import sys
import time
import urllib.request

CITY = {'type': 'object', 'additionalProperties': False, 'required': ['city', 'people', 'coastal'],
        'properties': {'city': {'type': 'string'}, 'people': {'type': 'integer'}, 'coastal': {'type': 'boolean'}}}
TREE = {'type': 'object', 'additionalProperties': False, 'required': ['name', 'parts'], '$defs': {
    'part': {'type': 'object', 'additionalProperties': False, 'required': ['name', 'kind'], 'properties': {
        'name': {'type': 'string', 'maxLength': 30}, 'kind': {'enum': ['metal', 'rubber', 'other']}}}},
    'properties': {'name': {'type': 'string'}, 'parts': {
        'type': 'array', 'minItems': 2, 'maxItems': 4, 'items': {'$ref': '#/$defs/part'}}}}
WEATHER = {'type': 'object', 'additionalProperties': False, 'required': ['city', 'days'], 'properties': {
    'city': {'type': 'string'}, 'days': {'type': 'integer'}, 'unit': {'enum': ['celsius', 'fahrenheit']},
    'code': {'type': 'string', 'pattern': r'^[A-Z]{3}$'}}}


def is_city(v):
    return set(v) == set(CITY['required']) and isinstance(v['city'], str) and \
        type(v['people']) in (int, float) and isinstance(v['coastal'], bool)


def is_tree(v):
    return set(v) == {'name', 'parts'} and 2 <= len(v['parts']) <= 4 and all(
        set(p) == {'name', 'kind'} and len(p['name']) <= 30 and p['kind'] in ('metal', 'rubber', 'other')
        for p in v['parts'])


def is_weather(v):
    code = v.get('code', 'ABC')
    return {'city', 'days'} <= set(v) <= set(WEATHER['properties']) and isinstance(v['city'], str) and \
        type(v['days']) in (int, float) and v.get('unit', 'celsius') in ('celsius', 'fahrenheit') and \
        len(code) == 3 and code.isascii() and code.isupper()


def answer(schema):
    return {'response_format': {'type': 'json_schema', 'json_schema': {
        'name': 'answer', 'strict': True, 'schema': schema}}}


def tool(strict):
    return {'type': 'function', 'function': {'name': 'get_weather', 'strict': strict,
            'description': 'The weather forecast of a city.', 'parameters': WEATHER}}


NAMED = {'type': 'function', 'function': {'name': 'get_weather'}}
ASK = 'What will the weather in Madrid be like for the next 3 days?'
# Name, question, fields of the request, check of the JSON or of each call, and whether calls have to come.
CASES = [
    ('any JSON', 'Describe a bicycle in JSON.', {'response_format': {'type': 'json_object'}},
     lambda v: isinstance(v, dict), False),
    ('schema', 'Which city is the largest in Japan? Give its population and whether it is on the coast.',
     answer(CITY), is_city, False),
    ('nested schema', 'List some parts of a bicycle.', answer(TREE), is_tree, False),
    ('schema against the question', 'Write a poem about the sea. Do not use JSON.', answer(CITY), is_city, False),
    ('required call', ASK, {'tools': [tool(True)], 'tool_choice': 'required'}, is_weather, True),
    ('named call against the question', 'Say hello.', {'tools': [tool(True)], 'tool_choice': NAMED}, is_weather, True),
    ('strict call', ASK, {'tools': [tool(True)]}, is_weather, None),
    ('free call', ASK, {'tools': [tool(False)]}, lambda v: True, None),
    ('free text', 'Describe a bicycle in two sentences.', {}, None, False),
]


def post(url, body):
    head = {'Content-Type': 'application/json'}
    if os.environ.get('LWIE_API_KEY'):
        head['Authorization'] = 'Bearer ' + os.environ['LWIE_API_KEY']
    request = urllib.request.Request(url + '/v1/chat/completions', json.dumps(body).encode(), head)
    with urllib.request.urlopen(request, timeout=600) as reply:
        return json.load(reply)


def judge(choice, check, calls):
    """What is wrong with a reply, or None."""
    message = choice['message']
    if choice['finish_reason'] not in ('stop', 'tool_calls'):
        return 'ended with ' + choice['finish_reason']
    found = message.get('tool_calls') or []
    if calls is not None and bool(found) != calls:
        return f'{len(found)} calls'
    values = [call['function']['arguments'] for call in found]
    if check and not calls and calls is not None:
        # The Qwen3.5 module leaves the reasoning in the content.
        values = [message['content'].rpartition('</think>')[2]]
    for text in values:
        try:
            if check and not check(json.loads(text)):
                return 'breaks its schema: ' + text
        except (ValueError, TypeError, KeyError) as e:
            return f'{e}: {text}'
    return None


def main():
    url = (sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8080').rstrip('/')
    failed = 0
    for name, question, fields, check, calls in CASES:
        for temperature in (0, 1):
            for think in (False, True):
                body = {'messages': [{'role': 'user', 'content': question}], 'temperature': temperature, 'seed': 7,
                        'enable_thinking': think, 'max_tokens': 4096, **fields}
                start = time.monotonic()
                try:
                    reply = post(url, body)
                    wrong = judge(reply['choices'][0], check, calls)
                    tokens = reply['usage']['completion_tokens']
                except OSError as e:
                    detail = e.read().decode() if hasattr(e, 'read') else ''
                    wrong, tokens = f'{e} {detail}', 0
                failed += wrong is not None
                print(f'{"FAILED" if wrong else "ok":6} {name}, temperature {temperature}, '
                      f'{"reasoning" if think else "no reasoning"}: {tokens} tokens, '
                      f'{time.monotonic() - start:.1f} s{". " + wrong if wrong else ""}', flush=True)
    print(f'{failed} failed')
    sys.exit(failed > 0)


if __name__ == '__main__':
    main()
