"""Exercise the actual daemon, Unix control client protocol and local HTTP stack."""
import http.client
import json
import os
from pathlib import Path
import base64
import contextlib
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / 'target' / 'debug'
FIXTURE = BIN / ('liblwie_test_fixture.' + ('dylib' if sys.platform == 'darwin' else 'so'))


class LocalService(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir='/tmp')
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.socket = self.home / 'control.sock'
        profiles = self.home / 'profiles'
        profiles.mkdir()
        self.models = self.home / 'models'
        self.models.mkdir()
        for name in ('first', 'second'):
            profile = json.loads((ROOT / 'profiles' / 'omnicoder-9b.json').read_text())
            profile.update(id=name, model='test/' + name, header_sha256=name, architecture='fixture')
            (profiles / (name + '.json')).write_text(json.dumps(profile))
            (self.models / (name + '.gguf')).write_text(name)
        self.env = dict(os.environ, HOME=str(self.home), HF_HUB_CACHE=str(self.home / "hub"),
                        LWIE_HOME=str(self.home), LWIE_MODULE_PATH=str(FIXTURE),
                        LWIE_PROFILE_DIR=str(profiles), LWIE_API_KEY='unit-test-key',
                        LWIE_MODEL_PATH=str(self.models))
        self.config = {'listen': '127.0.0.1:0', 'auth': {'enabled': True, 'models': False},
                       'embeddings': {'enabled': True, 'listen': '127.0.0.1:0'}}
        (self.home / 'config.json').write_text(json.dumps(self.config))
        self.start()

    def start(self):
        self.daemon = subprocess.Popen([BIN / 'lwied'], env=self.env, cwd=self.home,
                                       stderr=subprocess.PIPE, text=True)
        self.addCleanup(self.close, self.daemon)
        for _ in range(300):
            if self.accepts() or self.daemon.poll() is not None:
                break
            time.sleep(.01)
        if self.daemon.poll() is not None:
            self.fail(self.daemon.stderr.read())
        self.base = self.call('status')['base_url'].split('/')[2]

    def accepts(self):
        """The file of the socket exists a moment before the daemon listens on it."""
        with socket.socket(socket.AF_UNIX) as s:
            return s.connect_ex(str(self.socket)) == 0

    def close(self, daemon):
        if daemon.poll() is None:
            daemon.terminate()
            daemon.wait(timeout=5)
        log = daemon.stderr.read()
        daemon.stderr.close()
        self.assertNotIn('unit-test-key', log)
        self.assertNotIn('private text', log)

    def call(self, op, key='unit-test-key', expect_error=False, **fields):
        with socket.socket(socket.AF_UNIX) as s:
            s.settimeout(4)
            s.connect(str(self.socket))
            s.sendall((json.dumps(dict(fields, op=op, key=key)) + '\n').encode())
            with s.makefile('rb') as f:
                result = json.loads(f.readline())
        if expect_error:
            self.assertIn('error', result)
            return result['error']
        self.assertIn('result', result)
        return result['result']

    def load(self, name='first'):
        return self.call('load', path=str(self.models / (name + '.gguf')), settings={})

    def http(self, path, body=None, key='unit-test-key', code=200, disconnect=False, base=None):
        conn = http.client.HTTPConnection(base or self.base, timeout=4)
        headers = {'Content-Type': 'application/json'}
        if key:
            headers['Authorization'] = 'Bearer ' + key
        try:
            conn.request('GET' if body is None else 'POST', '/v1/' + path,
                         json.dumps(body) if body is not None else None, headers)
            r = conn.getresponse()
            self.assertEqual(r.status, code)
            if disconnect:
                self.assertIn(b'data:', r.readline())
                return
            raw = r.read().decode()
            if r.getheader('Content-Type').startswith('text/event-stream'):
                lines = [line[5:].strip() for line in raw.splitlines() if line.startswith('data:')]
                if path in ('responses', 'messages'):
                    return [json.loads(v) for v in lines]
                self.assertEqual(lines[-1], '[DONE]')
                return [json.loads(v) for v in lines[:-1]]
            return json.loads(raw)
        finally:
            conn.close()

    def test_a_client_that_leaves_at_once_ends_no_service(self):
        for _ in range(50):
            self.assertTrue(self.accepts())
        self.assertIsNone(self.daemon.poll())
        self.assertIn('base_url', self.call('status'))

    def test_reasoning_has_its_own_field(self):
        self.load()

        def ask(text, path='chat/completions', **more):
            body = {'input': text} if path == 'responses' else {'messages': [{'role': 'user', 'content': text}]}
            return self.http(path, {**body, **more})
        reply = ask('think')
        message = reply['choices'][0]['message']
        self.assertEqual((message['reasoning_content'], message['content']), ('Why?', 'Yes.'))
        self.assertEqual(reply['usage']['completion_tokens_details'], {'reasoning_tokens': 3})
        cut = ask('think', max_tokens=2)['choices'][0]
        self.assertEqual((cut['message']['reasoning_content'], cut['message']['content']), ('Why?</th', ''))
        self.assertNotIn('reasoning_content', ask('hello')['choices'][0]['message'])
        # A client that times out needs a sign of life while the engine reads the prompt.
        for text in ('think', 'think late'):
            start = time.monotonic()
            chunks = ask(text, stream=True, stream_options={'include_usage': True})
            deltas = [c['choices'][0]['delta'] for c in chunks if c['choices']]
            self.assertEqual(deltas[0], {'role': 'assistant', 'content': ''})
            self.assertEqual([d for d in deltas[1:] if d],
                             [{'reasoning_content': 'Why'}, {'reasoning_content': '?'},
                              {'content': 'Yes'}, {'content': '.'}])
            self.assertEqual(chunks[-1]['usage']['completion_tokens_details']['reasoning_tokens'], 3)
            self.assertEqual(time.monotonic() - start > 2, text == 'think late')
        failed = ask('think fail', stream=True)
        self.assertEqual(failed[-1]['error']['message'], 'The fixture failed')
        items = ask('think', 'responses')['output']
        self.assertEqual([i['type'] for i in items], ['reasoning', 'message'])
        self.assertEqual(items[0]['content'], [{'type': 'reasoning_text', 'text': 'Why?'}])
        events = ask('think', 'responses', stream=True)
        self.assertEqual([e['sequence_number'] for e in events], list(range(len(events))))
        self.assertEqual(events[-1]['response']['output'][0], items[0] | {'id': events[-1]['response']['output'][0]['id']})
        places = [(e['type'].removeprefix('response.'), e['output_index']) for e in events if 'output_index' in e]
        self.assertEqual(places, [
            ('output_item.added', 0), ('content_part.added', 0), ('reasoning_text.delta', 0),
            ('reasoning_text.delta', 0), ('reasoning_text.done', 0), ('content_part.done', 0),
            ('output_item.done', 0), ('output_item.added', 1), ('content_part.added', 1),
            ('output_text.delta', 1), ('output_text.delta', 1), ('output_text.done', 1),
            ('content_part.done', 1), ('output_item.done', 1)])

    def test_token_scores(self):
        self.load()

        def ask(text='abc', path='chat/completions', code=200, **more):
            body = {'input': text, 'prompt': text} if path != 'chat/completions' else {
                'messages': [{'role': 'user', 'content': text}]}
            return self.http(path, body | more, code=code)

        def scores(reply):
            # The sampling holds every generation setting: compare the ones that this test sets or knows.
            sampling = reply.get('lwie_sampling')
            sampling = sampling and {key: sampling.get(key) for key in (
                'temperature', 'top_k', 'top_p', 'min_p', 'seed', 'rule')}
            return (reply['choices'][0]['logprobs'], reply.get('lwie_prompt_logprobs'), sampling)
        pieces = [(b'Hi ', 'Hi '), (b'\xc3', '\ufffd'), (b'\xa9', '\ufffd'), (b'!', '!')]
        # The fixture counts each byte of the question as a token.
        generated = {'content': [{
            'token': text, 'bytes': list(raw), 'logprob': -.25 * (i + 1), 'top_logprobs': [
                {'token': text, 'bytes': list(raw), 'logprob': -.25 * (i + 1), 'lwie_id': i},
                {'token': '?', 'bytes': [63], 'logprob': -.25 * (i + 2), 'lwie_id': 101}],
            'lwie_id': i, 'lwie_position': 3 + i, 'lwie_rank': 1, 'lwie_entropy': .5, 'lwie_margin': .25,
            'lwie_phase': 'text'} for i, (raw, text) in enumerate(pieces)]}
        prompt = {'first_position': 1, 'ids': [98, 99], 'bytes': [[98], [99]], 'text': ['b', 'c'],
                  'logprob': [-.25, -.5], 'rank': [1, 2], 'entropy': [.5, .5], 'margin': [.25, .25]}
        sampling = {'temperature': 0.6, 'top_k': 20, 'top_p': 0.95, 'min_p': 0.0, 'seed': 3, 'rule': False}
        for asked, expected in (
                ({'logprobs': True, 'top_logprobs': 2}, (generated, None)),
                ({'lwie_prompt_logprobs': True}, (None, prompt)),
                ({'logprobs': True, 'top_logprobs': 2, 'lwie_prompt_logprobs': True}, (generated, prompt))):
            reply = ask(seed=3, temperature=.6, **asked)
            self.assertEqual(reply['choices'][0]['message']['content'], 'Hi é!')
            self.assertEqual(scores(reply), expected + (sampling,))
            chunks = ask(seed=3, temperature=.6, stream=True, **asked)
            self.assertEqual(''.join(c['choices'][0]['delta'].get('content', '') for c in chunks), 'Hi é!')
            carrying = [i for i, c in enumerate(chunks) if 'lwie_sampling' in c]
            self.assertEqual(carrying, [len(chunks) - 2])
            self.assertEqual(scores(chunks[-2]), expected + (sampling,))
            self.assertEqual(chunks[-2]['choices'][0]['delta'], {})
            self.assertEqual(chunks[-1]['choices'][0]['finish_reason'], 'stop')
            self.assertEqual({scores(c) for c in chunks[:-2] + chunks[-1:]}, {(None, None, None)})
        phases = [i['lwie_phase'] for i in ask('think', logprobs=True)['choices'][0]['logprobs']['content']]
        self.assertEqual(phases, ['thinking'] * 3 + ['text'] * 2)

        # Without the fields nothing comes, and the same with their neutral values.
        plain = ask()
        self.assertEqual(sorted(plain), ['choices', 'created', 'id', 'model', 'object', 'usage'])
        for neutral in ({'logprobs': False}, {'logprobs': None, 'lwie_prompt_logprobs': None}):
            reply = ask(**neutral)
            self.assertEqual({**reply, 'id': 0, 'created': 0}, {**plain, 'id': 0, 'created': 0})
        for path in ('completions', 'responses'):
            for key in ('logprobs', 'lwie_prompt_logprobs'):
                self.assertIn(key, ask(path=path, code=400, **{key: True})['error']['message'])
        ask(code=400, logprobs=True, top_logprobs=21)

    def test_a_failure_before_the_first_token_says_whose_it_is(self):
        self.load()
        for text, status, code, kind in (('refuse', 400, 'invalid_request', 'invalid_request_error'),
                                         ('break', 500, 'server_error', 'api_error')):
            chat = {'messages': [{'role': 'user', 'content': text}]}
            for path, body in (('chat/completions', chat), ('responses', {'input': text})):
                self.assertEqual(self.http(path, body, code=status)['error']['code'], code)
            # The Anthropic format names the kind alone.
            failed = self.http('messages', chat | {'model': 'first', 'max_tokens': 50}, code=status)
            self.assertEqual(failed['error']['type'], kind)

    def test_messages(self):
        self.load()

        def ask(text='hello', code=200, **more):
            body = {'model': 'first', 'max_tokens': 50, 'messages': [{'role': 'user', 'content': text}]}
            return self.http('messages', body | more, code=code)
        reply = ask()
        self.assertTrue(reply.pop('id').startswith('msg_'))
        self.assertEqual(reply, {
            'type': 'message', 'role': 'assistant', 'model': 'first', 'content': [{'type': 'text', 'text': 'Hi é!'}],
            'stop_reason': 'end_turn', 'stop_sequence': None,
            'usage': {'input_tokens': 1, 'cache_creation_input_tokens': 0, 'cache_read_input_tokens': 0,
                      'output_tokens': 4}})
        self.assertEqual(ask(max_tokens=2)['stop_reason'], 'max_tokens')
        cut = ask(stop_sequences=['?', 'é'])
        self.assertEqual((cut['content'][0]['text'], cut['stop_reason'], cut['stop_sequence']),
                         ('Hi ', 'stop_sequence', 'é'))
        thought = ask('think')['content']
        self.assertEqual([b['type'] for b in thought], ['thinking', 'text'])
        self.assertEqual((thought[0]['thinking'], thought[1]['text']), ('Why?', 'Yes.'))

        tools = [{'name': name, 'input_schema': {'type': 'object'}} for name in ('read', 'write')]
        used = ask(tools=tools)
        self.assertEqual([b['type'] for b in used['content']], ['text', 'tool_use', 'tool_use'])
        self.assertEqual(used['content'][2]['input'], {'path': 'a.txt', 'n': 2})
        self.assertEqual(used['stop_reason'], 'tool_use')
        one = ask(tools=tools, tool_choice={'type': 'auto', 'disable_parallel_tool_use': True})
        self.assertEqual(len(one['content']), 2)

        def replay(events):
            """The message that a client builds from the events."""
            message = events[0]['message']
            for e in events[1:]:
                if e['type'] == 'content_block_start':
                    self.assertEqual(e['index'], len(message['content']))
                    message['content'].append(e['content_block'])
                elif e['type'] == 'content_block_delta':
                    block, delta = message['content'][e['index']], e['delta']
                    if delta['type'] == 'input_json_delta':
                        block['input'] = json.loads(delta['partial_json'])
                    else:
                        name = delta['type'].removesuffix('_delta')
                        block[name] += delta[name]
                elif e['type'] == 'message_delta':
                    message.update(e['delta'], usage=e['usage'])
            self.assertEqual(events[-1], {'type': 'message_stop'})
            return message
        for text, more in (('hello', {}), ('think', {}), ('hello', {'tools': tools}),
                           ('hello', {'stop_sequences': ['é']}), ('broken', {'tools': tools})):
            events = ask(text, stream=True, **more)
            whole = ask(text, **more)
            built = replay(events)
            for message in (whole, built):
                message.pop('id')
                for block in message['content']:
                    block.pop('id', None)
            self.assertEqual(built, whole)
        failed = ask('think fail', stream=True)[-1]
        self.assertEqual(failed, {'type': 'error', 'error': {'type': 'api_error', 'message': 'The fixture failed'}})

        def refuse(code, kind, **more):
            error = ask(code=code, **more)
            self.assertEqual((error['type'], error['error']['type']), ('error', kind))
            return error['error']['message']
        refuse(404, 'not_found_error', model='other')
        refuse(400, 'invalid_request_error', max_tokens=None)
        refuse(400, 'invalid_request_error', tool_choice={'type': 'any'})
        self.assertEqual(ask(tool_choice={'type': 'any'}, tools=tools)['stop_reason'], 'tool_use')
        format = {'type': 'json_schema', 'schema': {'type': 'object'}}
        held = json.loads(ask(output_config={'format': format})['content'][0]['text'])
        self.assertEqual(held['json_schema']['schema'], format['schema'])
        body = {'model': 'first', 'max_tokens': 5, 'messages': [{'role': 'user', 'content': 'hello'}]}
        self.assertEqual(self.http('messages', body, key='wrong', code=401)['error']['type'], 'authentication_error')

    def test_an_argument_starts_no_service(self):
        for word, code, says in (('--help', 0, 'Usage: lwied'), ('--version', 0, 'lwied '),
                                 ('--port', 2, 'unknown argument --port')):
            with tempfile.TemporaryDirectory() as home:
                run = subprocess.run([BIN / 'lwied', word], env=dict(self.env, LWIE_HOME=home),
                                     capture_output=True, text=True, timeout=4)
                self.assertEqual(run.returncode, code)
                self.assertIn(says, run.stderr if code else run.stdout)
                self.assertEqual(os.listdir(home), [])

    def test_the_fan_follows_the_work(self):
        """A socket of the test in place of the helper, whose connections it counts."""
        path = self.home / 'fan.sock'
        self.daemon.terminate()
        self.daemon.wait(timeout=5)
        self.env['LWIE_FAN_SOCKET'] = str(path)
        self.start()
        self.load()
        body = {'model': 'first', 'messages': [{'role': 'user', 'content': 'hello'}]}
        missing = 'The fan helper is not installed'
        self.until(lambda: (self.call('status')['fan'] or {}).get('reason') == missing)
        self.http('chat/completions', body)
        self.assertEqual(self.call('status')['fan']['reason'], missing)
        with socket.socket(socket.AF_UNIX) as helper:
            helper.bind(str(path))
            helper.listen()
            helper.settimeout(8)
            client = helper.accept()[0]
            with client:
                client.sendall(b'{"state":"held","rpm":4900,"before":"automatic"}\n')
                self.until(lambda: self.call('status')['fan']['state'] == 'held')
                self.call('eject', model='first')
                client.settimeout(4)
                self.assertEqual(client.recv(1), b'')
            self.load()
            self.http('chat/completions', body)
            client = helper.accept()[0]
            with client:
                config = self.call('config')['config']
                config['fan']['hold'] = False
                self.call('configure', config=config)
                client.settimeout(4)
                self.assertEqual(client.recv(1), b'')
            self.until(lambda: self.call('status')['fan'] == {'state': 'off'})
            config['fan']['hold'] = True
            self.call('configure', config=config)
            with helper.accept()[0] as client:
                client.sendall(b'{"state":"refused","reason":"unknown"}\n')
            self.until(lambda: self.call('status')['fan'].get('reason') == 'unknown')
            # It says so until another helper takes its place.
            self.call('eject', model='first')
            time.sleep(0.6)
            self.assertEqual(self.call('status')['fan']['reason'], 'unknown')
            path.touch()
            self.until(lambda: self.call('status')['fan'] == {'state': 'free'})
            self.load()
            config['fan']['hold'] = False
            self.call('configure', config=config)
            self.until(lambda: self.call('status')['fan'] == {'state': 'off'})
            config['fan']['hold'] = True
            self.call('configure', config=config)
            self.http('chat/completions', body)
            client = helper.accept()[0]
            with client:
                self.daemon.kill()
                self.daemon.wait()
                client.settimeout(4)
                self.assertEqual(client.recv(1), b'')

    def until(self, done):
        for _ in range(200):
            if done():
                return
            time.sleep(.02)
        self.fail('It did not happen')

    def test_the_key_of_an_anthropic_client(self):
        self.load()
        body = json.dumps({'max_tokens': 5, 'messages': [{'role': 'user', 'content': 'hello'}]})
        for key, code in (('unit-test-key', 200), ('wrong', 401)):
            with contextlib.closing(http.client.HTTPConnection(self.base, timeout=4)) as conn:
                conn.request('POST', '/v1/messages?beta=true', body,
                             {'Content-Type': 'application/json', 'x-api-key': key})
                self.assertEqual(conn.getresponse().status, code)

    def test_tokens_are_counted_beside_a_generation(self):
        count = {'model': 'first', 'messages': [{'role': 'user', 'content': 'hello'}], 'system': 'abc'}
        self.http('messages/count_tokens', count, code=404)
        self.load()
        with contextlib.closing(http.client.HTTPConnection(self.base, timeout=4)) as slow:
            slow.request('POST', '/v1/completions', json.dumps({'prompt': 'slow', 'max_tokens': 250, 'stream': True}),
                         {'Content-Type': 'application/json', 'Authorization': 'Bearer unit-test-key'})
            reply = slow.getresponse()
            self.assertIn(b'data:', reply.readline())
            start = time.monotonic()
            for _ in range(3):
                self.assertEqual(self.http('messages/count_tokens', count), {'input_tokens': 8})
            self.assertLess(time.monotonic() - start, .5)
            self.assertIn(b'[DONE]', reply.read())
            self.assertGreater(time.monotonic() - start, .5)
        self.load('second')
        self.http('messages/count_tokens', count, code=404)
        self.assertEqual(self.http('messages/count_tokens', count | {'model': 'second'}), {'input_tokens': 8})
        self.http('messages/count_tokens', count | {'model': 'second', 'messages': []}, code=400)

    def test_a_request_without_a_model_uses_the_resident_one(self):
        body = {'messages': [{'role': 'user', 'content': 'hello'}]}
        self.http('chat/completions', body, code=404)
        self.load()
        for name in ({}, {'model': None}, {'model': ''}, {'model': 'first'}):
            self.assertEqual(self.http('chat/completions', body | name)['model'], 'first')
        self.http('chat/completions', body | {'model': 'second'}, code=404)
        self.http('chat/completions', body | {'model': 7}, code=400)

    def test_permissions_and_persistence(self):
        self.assertEqual(self.http('models', key=None)['data'], [])
        self.call('load', key=None, expect_error=True)
        self.load()
        for key in (None, 'wrong'):
            self.http('chat/completions', {}, key=key, code=401)
        self.assertNotIn('unit-test-key', json.dumps(self.call('config')))
        config = self.call('config')['config']
        config['auth'].update(models=True, inference=False)
        self.call('configure', config=config, persist=False)
        self.http('models', key=None, code=401)
        self.http('completions', {'model': 'first', 'prompt': 'test'}, key=None)
        self.call('reload')
        self.http('models', key=None)
        self.call('configure', config=config, persist=True)
        self.call('configure', config={'listen': '0.0.0.0:1234'}, expect_error=True)
        self.assertEqual(self.call('config')['config'], config)
        self.call('stop')
        self.assertEqual(self.daemon.wait(timeout=4), 0)
        self.start()
        self.http('models', key=None, code=401)
        self.assertEqual(self.call('config')['config'], config)

    def restart(self, **embeddings):
        self.call('stop')
        self.assertEqual(self.daemon.wait(timeout=4), 0)
        config = dict(self.config)
        if embeddings:
            config['embeddings'] = embeddings
        else:
            del config['embeddings']
        (self.home / 'config.json').write_text(json.dumps(config))
        self.start()

    def test_embeddings_share_the_resident_model(self):
        port = self.call('status')['embeddings']['base_url'].split('/')[2]
        self.assertNotEqual(port, self.base)
        self.assertEqual(self.http('models', base=port)['data'], [])
        self.http('embeddings', {'model': 'first', 'input': 'abc'}, code=404)
        self.load()
        self.assertEqual(self.http('models', base=port)['data'][0]['id'], 'first')
        self.http('chat/completions', {'model': 'first', 'messages': []}, base=port, code=404)
        for key in (None, 'wrong'):
            self.http('embeddings', {'model': 'first', 'input': 'abc'}, key=key, base=port, code=401)
        for base in (port, self.base):
            reply = self.http('embeddings', {'model': 'first', 'input': 'abc'}, base=base)
            self.assertEqual(reply['object'], 'list')
            self.assertEqual(reply['model'], 'first')
            self.assertEqual(reply['usage'], {'prompt_tokens': 3, 'total_tokens': 3})
            unit = reply['data'][0].pop('embedding')
            self.assertEqual(reply['data'], [{'object': 'embedding', 'index': 0}])
            self.assertEqual(len(unit), 4)
            for value, expected in zip(unit, (.6, .8, 0, 0)):
                self.assertAlmostEqual(value, expected, places=6)
            self.assertAlmostEqual(sum(v * v for v in unit), 1, places=6)
        many = self.http('embeddings', {'model': 'first', 'input': ['a', 'private text'],
                                        'encoding_format': 'float', 'dimensions': 4}, base=port)
        self.assertEqual([d['index'] for d in many['data']], [0, 1])
        self.assertEqual([len(d['embedding']) for d in many['data']], [4, 4])
        for a, b in zip(many['data'][0]['embedding'], many['data'][1]['embedding']):
            self.assertAlmostEqual(a, b, places=6)
        self.assertEqual(many['usage']['prompt_tokens'], 13)
        packed = self.http('embeddings', {'model': 'first', 'input': [[5, 6], [7]],
                                          'encoding_format': 'base64'}, base=port)
        self.assertEqual(packed['usage']['total_tokens'], 3)
        plain = self.http('embeddings', {'model': 'first', 'input': [[5, 6], [7]]}, base=port)
        self.assertEqual([len(packed['data']), len(plain['data'])], [2, 2])
        for item, same in zip(packed['data'], plain['data']):
            self.assertEqual(base64.b64decode(item['embedding']), struct.pack('<4f', *same['embedding']))
        self.assertEqual(len(self.http('embeddings', {'model': 'first', 'input': [5, 6]}, base=port)['data']), 1)
        for bad in ({'input': 'abc'}, {'model': 'first'}, {'model': 'first', 'input': ''},
                    {'model': 'first', 'input': 'abc', 'dimensions': 8},
                    {'model': 'first', 'input': 'abc', 'encoding_format': 'hex'}):
            self.http('embeddings', bad, base=port, code=400)
        self.http('embeddings', {'model': 'missing', 'input': 'abc'}, base=port, code=404)
        for wrong in ('narrow', ['abc', 'narrow']):
            for encoding in ('float', 'base64'):
                error = self.http('embeddings', {'model': 'first', 'input': wrong, 'encoding_format': encoding},
                                  base=port, code=500)['error']
                self.assertEqual(error['code'], 'server_error')
                self.assertIn('declares 4', error['message'])
        self.call('eject', model='first')
        self.call('load', path=str(self.models / 'first.gguf'), settings={'context': 4})
        long = self.http('embeddings', {'model': 'first', 'input': [[1, 2, 3, 4, 5]]}, base=port, code=400)
        self.assertEqual(long['error']['code'], 'context_length_exceeded')
        self.http('embeddings', {'model': 'first', 'input': [[1, 2, 3, 4]]}, base=port)
        text = self.http('completions', {'model': 'first', 'prompt': [3], 'max_tokens': 4})
        self.assertEqual(text['choices'][0]['text'], 'Hi é!')
        self.assertIn('Embedded · 1 inputs · 4 tokens', self.stop_and_read_log())

    def stop_and_read_log(self):
        self.call('stop')
        self.assertEqual(self.daemon.wait(timeout=4), 0)
        log = self.daemon.stderr.read()
        self.assertNotIn('private text', log)
        return log

    def test_embeddings_follow_the_local_policy(self):
        config = self.call('config')['config']
        self.assertEqual(config['embeddings'], self.config['embeddings'])
        changed = json.loads(json.dumps(config))
        changed['embeddings']['listen'] = '127.0.0.1:1'
        self.assertIn('Restart', self.call('configure', config=changed, expect_error=True))
        self.restart()
        # Another process may own the default port, so accept its error too.
        self.assertIsNotNone(self.call('status')['embeddings'])
        self.assertEqual(self.call('config')['config']['embeddings'],
                         {'enabled': True, 'listen': '127.0.0.1:8081'})
        self.restart(enabled=False)
        self.assertIsNone(self.call('status')['embeddings'])
        self.load()
        off = self.http('embeddings', {'model': 'first', 'input': 'abc'}, code=404)
        self.assertIn('Enable embeddings', off['error']['message'])
        with socket.socket() as taken:
            taken.bind(('127.0.0.1', 0))
            taken.listen()
            address = '127.0.0.1:%d' % taken.getsockname()[1]
            self.restart(enabled=True, listen=address)
            self.assertIn(address, self.call('status')['embeddings']['error'])
            self.load()
            self.assertEqual(self.http('models')['data'][0]['id'], 'first')
            self.http('embeddings', {'model': 'first', 'input': 'abc'})

    def test_generation_controls_and_eject(self):
        self.assertFalse(self.load()['reused'])
        self.assertTrue(self.load()['reused'])
        self.assertEqual(self.http('models')['data'][0]['id'], 'first')
        self.assertEqual(self.http('models/first')['object'], 'model')
        self.http('models/missing', code=404)
        self.http('completions', {'model': 'missing', 'prompt': [1]}, code=404)
        data = dict(model='first', messages=[dict(role='user', content='private text')])
        self.assertEqual(self.http('chat/completions', data)['choices'][0]['message']['content'], 'Hi é!')
        chunks = self.http('chat/completions', dict(data, stream=True, stream_options={'include_usage': True}))
        self.assertEqual(chunks[-1]['usage']['completion_tokens'], 4)
        self.assertEqual(chunks[-1]['usage']['prompt_tokens_details'], {'cached_tokens': 0})
        self.assertEqual(chunks[0]['choices'][0]['delta']['role'], 'assistant')
        self.assertEqual(chunks[-2]['choices'][0]['finish_reason'], 'stop')
        self.assertEqual(''.join(c['choices'][0]['delta'].get('content', '') for c in chunks[:-1]), 'Hi é!')
        completion = self.http('completions', dict(model='first', prompt=[3, 5], lwie_details=True, stop=' é'))
        self.assertEqual(completion['choices'][0]['text'], 'Hi')
        self.assertEqual(completion['lwie_token_ids'], [0, 1, 2])
        self.http('completions', dict(model='first', prompt='slow', stream=True), disconnect=True)
        self.assertEqual(self.call('set', settings={'top_k': 25})['settings']['top_k'], 25)
        self.call('set', settings={'context': 1}, expect_error=True)
        self.assertEqual(self.call('reset')['settings']['top_k'], 20)
        self.assertEqual(self.load('second')['profile'], 'second')
        self.call('eject', model='first', expect_error=True)
        self.assertTrue(self.call('eject', model='second')['ejected'])
        self.assertIsNone(self.call('status')['model'])
        self.assertEqual(self.http('models')['data'], [])

    def test_a_client_that_falls_behind_reads_how_its_reply_ended(self):
        self.call('load', path=str(self.models / 'first.gguf'), settings={'context': 200000})
        for path, prompt in (('completions', 'prompt'), ('responses', 'input')):
            body = json.dumps({'model': 'first', prompt: 'flood', 'stream': True,
                               'max_output_tokens' if path == 'responses' else 'max_tokens': 100000})
            conn = http.client.HTTPConnection(self.base, timeout=4)
            conn.sock = socket.socket()
            conn.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
            conn.sock.settimeout(4)
            host, port = self.base.split(':')
            conn.sock.connect((host, int(port)))
            with contextlib.closing(conn):
                conn.request('POST', '/v1/' + path, body, {
                    'Content-Type': 'application/json', 'Authorization': 'Bearer unit-test-key'})
                reply = conn.getresponse()
                # The daemon runs this command after the generation, so the reply has
                # ended before its client reads it.
                self.call('set', settings={'top_k': 25})
                lines = [line[5:].strip() for line in reply.read().decode().splitlines()
                         if line.startswith('data:')]
            if path == 'responses':
                last = json.loads(lines[-1])
                self.assertEqual(last['type'], 'response.failed')
                error = last['response']['error']
            else:
                self.assertEqual(lines[-1], '[DONE]')
                error = json.loads(lines[-2])['error']
            self.assertEqual(error['code'], 'cancelled')
            self.assertEqual(error['message'], 'Generation cancelled or consumer too slow')

    def test_models_publish_loaded_context(self):
        path = str(self.models / 'first.gguf')
        for settings, expected in (({}, 256), ({'context': 512}, 512)):
            self.call('load', path=path, settings=settings)
            for entry in (self.http('models')['data'][0], self.http('models/first')):
                self.assertEqual(entry['context_length'], expected)
                self.assertEqual(entry['max_model_len'], expected)
            self.call('eject', model='first')

    def test_output_limit_fits_the_context(self):
        self.call('load', path=str(self.models / 'first.gguf'), settings={'context': 4})
        # Two prompt tokens leave room for three outputs: the last one is
        # returned without occupying the context.
        body = dict(model='first', prompt=[3, 5], max_tokens=32000)
        reply = self.http('completions', body)
        self.assertEqual(reply['usage']['completion_tokens'], 3)
        self.assertEqual(reply['usage']['prompt_tokens_details'], {'cached_tokens': 1})
        self.assertEqual(reply['choices'][0]['finish_reason'], 'length')
        self.assertEqual(self.http('completions', dict(body, max_tokens=2))['usage']['completion_tokens'], 2)
        for stream in (False, True):
            long = dict(body, prompt=[1] * 5, stream=stream)
            error = self.http('completions', long, code=400)['error']
            self.assertEqual(error['code'], 'context_length_exceeded')
            self.assertIn('maximum context length is 4 tokens', error['message'])
            self.assertIn('5 tokens', error['message'])

    def test_text_responses(self):
        self.load()
        req = dict(model='first', input='hello', instructions='reply briefly', store=False)
        self.http('responses', req, key=None, code=401)
        reply = self.http('responses', req)
        self.assertEqual(reply['status'], 'completed')
        self.assertEqual(reply['output'][0]['content'][0]['text'], 'Hi é!')
        self.assertEqual(reply['usage']['output_tokens'], 4)
        messages = [dict(role='user', content=[dict(type='input_text', text='test')])]
        events = self.http('responses', dict(req, input=messages, stream=True))
        self.assertEqual([x['sequence_number'] for x in events], list(range(len(events))))
        self.assertEqual(events[0]['type'], 'response.created')
        self.assertEqual(events[-1]['type'], 'response.completed')
        self.assertEqual(''.join(x['delta'] for x in events if x['type'] == 'response.output_text.delta'), 'Hi é!')
        short = self.http('responses', dict(req, max_output_tokens=1))
        self.assertEqual(short['status'], 'incomplete')
        self.assertEqual(short['incomplete_details']['reason'], 'max_output_tokens')
        self.http('responses', dict(req, previous_response_id='test'), code=400)

    def test_tool_calls(self):
        self.load()
        tool = dict(type='function', function=dict(name='write_file', parameters=dict(type='object')))
        history = [dict(role='user', content='Write a'),
                   dict(role='assistant', content=None, tool_calls=[dict(
                       id='c0', type='function', function=dict(name='write_file', arguments='{}'))]),
                   dict(role='tool', tool_call_id='c0', content='ok')]
        req = dict(model='first', messages=history, tools=[tool])
        reply = self.http('chat/completions', req)['choices'][0]
        self.assertEqual(reply['finish_reason'], 'tool_calls')
        self.assertEqual(reply['message']['content'], 'Hi é!')
        call = reply['message']['tool_calls'][0]
        self.assertEqual(call['function']['name'], 'write_file')
        self.assertEqual(json.loads(call['function']['arguments']), {'path': 'a.txt', 'n': 2})
        chunks = self.http('chat/completions', dict(req, stream=True))
        deltas = [c['choices'][0]['delta'] for c in chunks]
        self.assertEqual([d['tool_calls'][0]['index'] for d in deltas if 'tool_calls' in d], [0])
        self.assertEqual(chunks[-1]['choices'][0]['finish_reason'], 'tool_calls')
        plain = self.http('chat/completions', dict(req, tool_choice='none'))['choices'][0]
        self.assertEqual(plain['finish_reason'], 'stop')
        broken = self.http('chat/completions', dict(req, messages=[dict(role='user', content='broken')]))
        self.assertEqual(broken['choices'][0]['message']['content'], 'Hi é!<tool_call>\n<function=')
        broken = dict(req, messages=[dict(role='user', content='broken')])
        # A stop text inside the incomplete call, and one that starts in the last token.
        for stop, content in (('<function', 'Hi é!<tool_call>\n'), ('!<tool', 'Hi é')):
            choice = self.http('chat/completions', dict(broken, stop=stop))['choices'][0]
            self.assertEqual((choice['message']['content'], choice['finish_reason']), (content, 'stop'))
            chunks = self.http('chat/completions', dict(broken, stop=stop, stream=True))
            self.assertEqual(''.join(c['choices'][0]['delta'].get('content', '') for c in chunks), content)
            self.assertEqual(chunks[-1]['choices'][0]['finish_reason'], 'stop')
        # A complete call before the incomplete one stays, and so does its reason.
        half = dict(req, messages=[dict(role='user', content='half broken')], stop='<function')
        choice = self.http('chat/completions', half)['choices'][0]
        self.assertEqual((choice['message']['content'], choice['finish_reason']), ('Hi é!<tool_call>\n', 'tool_calls'))
        self.assertEqual(len(choice['message']['tool_calls']), 1)
        chunks = self.http('chat/completions', dict(half, stream=True))
        self.assertEqual(chunks[-1]['choices'][0]['finish_reason'], 'tool_calls')
        self.assertEqual(sum('tool_calls' in c['choices'][0]['delta'] for c in chunks), 1)
        self.http('chat/completions', dict(req, tool_choice='some'), code=400)
        forced = self.http('chat/completions', dict(req, tool_choice='required'))['choices'][0]
        self.assertEqual(forced['finish_reason'], 'tool_calls')
        format = dict(type='json_object')
        question = dict(model='first', messages=[dict(role='user', content='x')], response_format=format)
        held = self.http('chat/completions', question)['choices'][0]
        self.assertEqual(json.loads(held['message']['content']), format)

        tools = [dict(type='function', name='write_file', parameters=dict(type='object'))]
        items = [dict(role='user', content='Write a'),
                 dict(type='function_call', call_id='c0', name='write_file', arguments='{}'),
                 dict(type='function_call_output', call_id='c0', output='ok')]
        response = self.http('responses', dict(model='first', input=items, tools=tools, store=False))
        self.assertEqual([x['type'] for x in response['output']], ['message', 'function_call'])
        self.assertEqual(response['output'][1]['name'], 'write_file')
        self.assertEqual(response['tool_choice'], 'auto')
        events = self.http('responses', dict(model='first', input=items, tools=tools, stream=True))
        self.assertEqual([x['sequence_number'] for x in events], list(range(len(events))))
        done = [x for x in events if x['type'] == 'response.function_call_arguments.done']
        self.assertEqual((done[0]['output_index'], json.loads(done[0]['arguments'])), (1, {'path': 'a.txt', 'n': 2}))
        self.assertTrue(events[-1]['response']['output'][1]['call_id'].startswith('call_'))

    def test_replay_checks_every_token_and_byte(self):
        import replay
        self.load()
        address = f'http://{self.base}/v1'
        def run(ids, data):
            return replay.measure(address, 'first', [1, 2, 3], ids, data, 'unit-test-key')
        row = run([0, 1, 2, 3], 'Hi é!'.encode())
        self.assertEqual(len(row['times_ns']), 4)
        self.assertGreaterEqual(row['elapsed_ns'], row['times_ns'][-1])
        with self.assertRaisesRegex(ValueError, 'ID at 2'):
            run([0, 1, 8, 3], 'Hi é!'.encode())
        with self.assertRaisesRegex(ValueError, 'bytes'):
            run([0, 1, 2, 3], b'other')

    def test_only_local_http_authority(self):
        conn = http.client.HTTPConnection(self.base, timeout=4)
        try:
            conn.request('GET', '/v1/models', headers={'Host': 'external.example'})
            self.assertEqual(conn.getresponse().status, 403)
        finally:
            conn.close()

    def cli(self, *args, lines='', code=0):
        result = subprocess.run([BIN / 'lwie', *args], input=lines, cwd=self.home, env=self.env,
                                capture_output=True, text=True, timeout=6)
        self.assertEqual(result.returncode, code, result.stderr)
        return result.stdout + result.stderr

    def test_console_and_model_help(self):
        help_text = self.cli('-m', 'FIRST', '--help')
        self.assertIn('Step interval', help_text)
        self.assertIsNone(self.call('status')['model'])
        out = self.cli('-m', 'first', '--console', '--temp', '0.2',
                       lines='list\nset top-k=32\nset interval=6\nhello\nexport snapshot.json\nexit\n')
        self.assertIn('Hi é!', out)
        self.assertIn('lwie eject first', out)
        out = self.cli('--console', lines='think\nexit\n')
        self.assertIn('Why?\n\nYes.\n', out)
        self.assertNotIn('</th', out)
        # The error stands on a line of its own.
        self.assertIn('Why\n', self.cli('--console', lines='think fail\nexit\n'))
        cfg = json.loads((self.home / 'snapshot.json').read_text())
        self.assertEqual(cfg['settings']['temperature'], .2)
        self.assertEqual(cfg['settings']['top_k'], 32)
        self.assertEqual(cfg['settings']['interval'], 6)
        self.assertEqual(json.loads(self.cli('export'))['profile'], 'first')
        self.assertIn('Refreshed', self.cli('refresh'))
        self.assertEqual(self.call('status')['model']['settings']['top_k'], 32)
        self.assertIn('Reusing', self.cli('-m', 'first', '--console', lines='exit\n'))
        self.assertIn('Released first', self.cli('eject', 'first'))
        self.assertIsNone(self.call('status')['model'])
        self.assertIn('Several models matched', self.cli('-m', '.gguf', code=1))

    def test_interrupt_and_automatic_start(self):
        import signal
        self.cli('stop')
        self.daemon.wait(timeout=4)
        for args in (['-m', 'first'], ['--console']):
            client = subprocess.Popen([BIN / 'lwie', *args], cwd=self.home, env=self.env,
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, text=True)
            try:
                for _ in range(100):
                    if self.socket.exists() and self.call('status')['model']:
                        break
                    time.sleep(.025)
                time.sleep(.12)
                client.send_signal(signal.SIGINT)
                client.wait(timeout=4)  # Keep stdin open through delivery of SIGINT.
                out, err = client.communicate(timeout=4)
                self.assertIn('lwie eject first', err, (out, err))
                self.assertEqual(client.returncode, 130)
                self.assertEqual(self.call('status')['model']['profile'], 'first')
            except BaseException:
                if client.poll() is None:
                    client.kill()
                    client.wait()
                if self.socket.exists():
                    self.call('stop')
                raise
        self.cli('restart')
        self.assertIsNone(self.call('status')['model'])
        self.assertIn('Daemon stopped', self.cli('stop'))

    def test_choose_one_match_in_a_terminal(self):
        import pty
        master, slave = pty.openpty()
        try:
            with subprocess.Popen([BIN / 'lwie', '-m', '.gguf', '--console'],
                                  env=self.env, cwd=self.home, stdin=slave, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True) as client:
                try:
                    os.write(master, b'2\nexit\n')
                    out, err = client.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    client.kill()
                    client.wait()
                    raise
                self.assertEqual(client.returncode, 0, err)
                self.assertIn('Choose a model', err)
                self.assertIn('Ready · second', out)
                self.assertEqual(self.call('status')['model']['profile'], 'second')
        finally:
            os.close(slave)
            os.close(master)

    def test_close_reader_while_eject_waits(self):
        from concurrent.futures import ThreadPoolExecutor
        self.load()
        conn = http.client.HTTPConnection(self.base, timeout=4)
        conn.request('POST', '/v1/completions',
                     json.dumps(dict(model='first', prompt='slow', stream=True)),
                     {'Content-Type': 'application/json', 'Authorization': 'Bearer unit-test-key'})
        with conn.getresponse() as reply, ThreadPoolExecutor(max_workers=1) as pool:
            self.assertIn(b'data:', reply.readline())
            pending = pool.submit(self.call, 'eject', model='first')
            self.assertEqual(self.call('status')['model']['profile'], 'first')
            self.assertFalse(pending.done())
            reply.close()
            conn.close()
            self.assertTrue(pending.result(timeout=3)['ejected'])
        self.assertIsNone(self.call('status')['model'])

    def test_singleton(self):
        second = subprocess.run([BIN / 'lwied'], env=self.env, capture_output=True, timeout=4)
        self.assertNotEqual(second.returncode, 0)
        self.assertEqual(self.call('status')['pid'], self.daemon.pid)


if __name__ == '__main__':
    unittest.main()
