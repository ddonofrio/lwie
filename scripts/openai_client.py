"""Run against the isolated service fixture with the installed OpenAI Python client."""
import json
import unittest
from openai import AuthenticationError, NotFoundError, OpenAI
import service_test


class OpenAIClient(service_test.LocalService):
    def test_external_client(self):
        self.load()
        url = f'http://{self.base}/v1'
        opts = {'base_url': url, 'max_retries': 0, 'timeout': 5}
        with OpenAI(api_key='wrong', **opts) as client:
            with self.assertRaises(AuthenticationError):
                client.responses.create(model='first', input='hello')
        with OpenAI(api_key='unit-test-key', **opts) as client:
            model = client.models.list().data[0].id
            self.assertEqual(client.models.retrieve(model).id, 'first')
            with self.assertRaises(NotFoundError):
                client.models.retrieve('other')
            chat = {'model': model, 'messages': [{'role': 'user', 'content': 'hello'}]}
            response = client.chat.completions.create(**chat)
            self.assertEqual(response.choices[0].message.content, 'Hi é!')
            chunks = client.chat.completions.create(
                **chat, stream=True, stream_options={'include_usage': True})
            text = []
            for part in chunks:
                if part.choices:
                    text.append(part.choices[0].delta.content or '')
            self.assertEqual(''.join(text), 'Hi é!')
            self.assertEqual(part.usage.completion_tokens, 4)
            self.assertEqual(client.completions.create(model=model, prompt=[3, 5]).choices[0].text, 'Hi é!')
            # The client requests base64 and decodes it.
            vectors = client.embeddings.create(model=model, input=['a', 'hello']).data
            self.assertEqual([v.index for v in vectors], [0, 1])
            for vector in vectors:
                self.assertAlmostEqual(sum(x * x for x in vector.embedding), 1, places=6)
            params = {'model': model, 'input': 'hello', 'store': False}
            self.assertEqual(client.responses.create(**params).output_text, 'Hi é!')
            held = {'type': 'json_schema', 'name': 'n', 'strict': True, 'schema': {'type': 'object'}}
            reply = client.responses.create(**params, text={'format': held})
            self.assertEqual(json.loads(reply.output_text)['json_schema']['name'], 'n')
            events = list(client.responses.create(**params, stream=True))
            self.assertEqual(events[-1].type, 'response.completed')
            self.assertEqual(events[-1].response.output_text, 'Hi é!')
            self.assertEqual(''.join(e.delta for e in events if e.type == 'response.output_text.delta'), 'Hi é!')


if __name__ == '__main__':
    unittest.main(defaultTest='OpenAIClient.test_external_client')
