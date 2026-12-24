import json
import unittest

from serve.local.stream_result import GenerationResult


class StreamResult(unittest.TestCase):
    def observe(self, wire, path='/v1/chat/completions', stream=True, step=1):
        result = GenerationResult(path, stream)
        raw = wire.encode()
        for i in range(0, len(raw), step):
            result.feed(raw[i:i + step])
        return result.success()

    def test_no_marker_in_generated_text_or_error_is_a_terminal(self):
        text = 'data: {"choices":[{"delta":{"content":"[DONE] response.completed message_stop"}}]}\n\n'
        finish = 'data: {"choices":[{"finish_reason":"stop"}]}\n\n'
        done = 'data: [DONE]\n\n'
        for wire in (text, text + done, text + finish, text + finish + done[:-1],
                     text + 'data: {"error":{"message":"[DONE]"}}\n\n' + finish + done,
                     finish + done + 'data: {"error":{}}\n\n', 'data: not-json\n\n' + finish + done):
            for step in (1, 65536):
                self.assertFalse(self.observe(wire, step=step))
        self.assertTrue(self.observe(text + finish + done + ':' + 'x' * 2048 + '\n\n'))

    def test_unicode_tools_after_prose_and_usage(self):
        frames = [{'choices': [{'delta': {'content': 'Проверяю'}}]},
                  {'choices': [{'delta': {'tool_calls': [{'function': {'arguments': '{}'}}]}}]},
                  {'choices': [{'finish_reason': 'tool_calls'}]}, {'choices': [], 'usage': {'completion_tokens': 12}}]
        wire = ''.join('data: ' + json.dumps(x, ensure_ascii=False) + '\r\n\r\n' for x in frames) + 'data: [DONE]\r\n\r\n'
        for step in (1, 2, 7, 65536):
            self.assertTrue(self.observe(wire, step=step))

    def test_responses_incomplete_failed_and_completed(self):
        for status in ('incomplete', 'failed', 'completed', 'cancelled'):
            body = {'status': status, 'output': ['response.completed']}
            event = {'type': 'response.' + status, 'response': body}
            wire = f'event: response.{status}\ndata: {json.dumps(event)}\n\n'
            self.assertEqual(self.observe(wire, '/v1/responses'), status == 'completed')
            self.assertEqual(self.observe(json.dumps(body), '/v1/responses', False), status == 'completed')

    def test_distinct_terminals(self):
        wire = 'event: message_stop\ndata: {"type":"message_stop"}\n\n'
        self.assertTrue(self.observe(wire, '/v1/messages'))
        self.assertFalse(self.observe(wire, '/v1/completions'))
        self.assertTrue(self.observe('data: {"text":"a","finish_reason":"length"}\n\n', '/api/extra/generate/stream'))
        self.assertFalse(self.observe('data: {"token":"finish_reason"}\n\n', '/api/extra/generate/stream'))

    def test_http_200_is_not_a_generation(self):
        for wire in ('{"error":{"message":"stop"}}', '{"choices":[]}', '{"choices":[', 'null', '{"choices":[{}]}'):
            self.assertFalse(self.observe(wire, stream=False))
        self.assertTrue(self.observe('{"choices":[{"finish_reason":"length"}]}', stream=False))
