"""Run against the isolated service fixture with the installed Anthropic Python client."""
import unittest
from anthropic import Anthropic, AuthenticationError, BadRequestError
import service_test

TOOL = {'name': 'read', 'description': 'Read a file.', 'input_schema': {'type': 'object'}}


class AnthropicClient(service_test.LocalService):
    def test_external_client(self):
        self.load()
        opts = {'base_url': f'http://{self.base}', 'max_retries': 0, 'timeout': 5}
        ask = {'model': 'first', 'max_tokens': 50, 'messages': [{'role': 'user', 'content': 'hello'}]}
        with Anthropic(api_key='wrong', **opts) as client:
            with self.assertRaises(AuthenticationError):
                client.messages.create(**ask)
        with Anthropic(api_key='unit-test-key', **opts) as client:
            self.assertEqual(client.messages.create(**ask).content[0].text, 'Hi é!')
            self.assertEqual(client.messages.count_tokens(model='first', messages=ask['messages']).input_tokens, 5)
            with client.messages.stream(**ask) as stream:
                self.assertEqual(''.join(stream.text_stream), 'Hi é!')
                self.assertEqual(stream.get_final_message().usage.output_tokens, 4)
            think = ask | {'messages': [{'role': 'user', 'content': 'think'}],
                           'thinking': {'type': 'enabled', 'budget_tokens': 1024}}
            with client.messages.stream(**think) as stream:
                reply = stream.get_final_message()
            self.assertEqual([(b.type, getattr(b, b.type)) for b in reply.content],
                             [('thinking', 'Why?'), ('text', 'Yes.')])
            with client.messages.stream(**ask, tools=[TOOL]) as stream:
                reply = stream.get_final_message()
            self.assertEqual((reply.stop_reason, reply.content[1].input), ('tool_use', {'path': 'a.txt', 'n': 2}))
            forced = client.messages.create(**ask, tools=[TOOL], tool_choice={'type': 'tool', 'name': 'read'})
            self.assertEqual(forced.stop_reason, 'tool_use')
            ask['messages'] += [{'role': 'assistant', 'content': reply.content}, {'role': 'user', 'content': [
                {'type': 'tool_result', 'tool_use_id': reply.content[1].id, 'content': 'text'}]}]
            self.assertEqual(client.messages.create(**ask, tools=[TOOL]).stop_reason, 'tool_use')
            with self.assertRaises(BadRequestError):
                client.messages.create(**ask | {'messages': ask['messages'][:2]})


if __name__ == '__main__':
    unittest.main(defaultTest='AnthropicClient.test_external_client')
