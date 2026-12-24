"""Observe the first successful generation without changing the relayed bytes."""
import json
import re


_LINE_END = re.compile(rb'[\r\n]')
# Bound observation independently of transport. A very large event still reaches the client.
_LIMIT = 16 << 20


def _object(data):
    value = json.loads(data.decode('utf-8'))
    if not isinstance(value, dict) or value.get('error') is not None:
        raise ValueError('not a successful result')
    return value


def _finished(value):
    choices = value.get('choices')
    return (isinstance(choices, list) and bool(choices) and isinstance(choices[0], dict)
            and choices[0].get('finish_reason') in ('stop', 'length', 'tool_calls', 'function_call'))


class GenerationResult:
    def __init__(self, path, streaming):
        self.path = path
        self.streaming = streaming
        self.pending = bytearray()
        self.data = bytearray()
        self.event = b''
        self.cr = self.failed = self.finished = self.terminal = False

    def feed(self, block):
        if self.failed:
            return
        try:
            start = 0
            if self.streaming:
                for end in _LINE_END.finditer(block):
                    if not (self.cr and start == end.start() and block[start] == 10):
                        self.pending.extend(block[start:end.start()])
                        self._line(self.pending)
                        self.pending.clear()
                    self.cr = block[end.start()] == 13
                    start = end.end()
            if start < len(block):
                self.cr = False
                self.pending.extend(block[start:])
            if len(self.pending) + len(self.data) > _LIMIT:
                self.failed = True
        except (ValueError, RecursionError):
            self.failed = True

    def _line(self, line):
        if not line:
            if self.data:
                self._dispatch()
                self.data.clear()
            self.event = b''
        elif line.startswith(b'data:'):
            self.data.extend(line[5:].lstrip(b' '))
            self.data.append(10)
        elif line.startswith(b'event:'):
            self.event = bytes(line[6:].strip())
            if self.event in (b'error', b'response.failed', b'response.incomplete', b'response.cancelled'):
                self.failed = True

    def _dispatch(self):
        if self.data == b'[DONE]\n':
            if self.path in ('/v1/chat/completions', '/v1/completions') and self.finished:
                self.terminal = True
            return
        obj = _object(self.data)
        kind = obj.get('type')
        if self.terminal or kind in ('error', 'response.failed', 'response.incomplete', 'response.cancelled'):
            self.failed = True
        elif self.path == '/v1/responses':
            if kind == 'response.completed':
                result = obj.get('response')
                self.terminal = (isinstance(result, dict) and result.get('status') == 'completed'
                                 and result.get('error') is None)
        elif self.path == '/v1/messages':
            self.terminal = kind == 'message_stop'
        elif self.path == '/api/extra/generate/stream':
            self.terminal = isinstance(obj.get('text'), str) and obj.get('finish_reason') in ('stop', 'length', 'eos')
        elif _finished(obj):
            self.finished = True

    def success(self):
        if self.failed:
            return False
        if self.streaming:
            return self.terminal and not (self.pending or self.data or self.event)
        try:
            obj = _object(self.pending)
        except (ValueError, RecursionError):
            return False
        if self.path == '/v1/responses':
            return obj.get('status') == 'completed'
        if self.path == '/v1/messages':
            return obj.get('type') == 'message' and bool(obj.get('stop_reason'))
        if self.path == '/api/v1/generate':
            rows = obj.get('results')
            return isinstance(rows, list) and bool(rows) and isinstance(rows[0], dict) and isinstance(rows[0].get('text'), str)
        return _finished(obj)
