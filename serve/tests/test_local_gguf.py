"""Malformed GGUF must be rejected before starting a runtime or opening any tensor payload."""
from pathlib import Path
import struct
import tempfile
import unittest

from serve.local import Problem
from serve.local.gguf import inspect
from serve.local.llama import validate_request


def text(s):
    return struct.pack('<Q', len(s)) + s.encode()


def field(key, kind, data):
    return text(key) + struct.pack('<I', kind) + data


def tensor(name, width=32, quant=2, offset=0):
    return text(name) + struct.pack('<IQIQ', 1, width, quant, offset)


def shard(tensors, extra=(), size=32):
    fields = [field('general.architecture', 8, text('test')),
              field('test.block_count', 4, struct.pack('<I', 1)),
              field('test.context_length', 4, struct.pack('<I', 256)),
              field('test.embedding_length', 4, struct.pack('<I', 32)),
              field('tokenizer.ggml.model', 8, text('test')),
              field('tokenizer.ggml.tokens', 9, struct.pack('<IQ', 8, 1) + text('a')), *extra]
    header = struct.pack('<4sIQQ', b'GGUF', 3, len(tensors), len(fields)) + b''.join(fields + tensors)
    return header + bytes(-len(header) % 32 + size)


class LocalGGUF(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / 'test.gguf'

    def test_raw_only_without_chat_template(self):
        self.file.write_bytes(shard([tensor('output.weight')]))
        features = inspect(self.file)['features']
        self.assertIn('completion', features)
        self.assertNotIn('chat', features)

    def test_bounds_checked_before_loading(self):
        for data, code in (
            (shard([tensor('a', width=31)]), 'invalid_artifact'),
            (shard([tensor('a', width=2**63)]), 'invalid_artifact'),
            (shard([tensor('a', quant=999)]), 'unsupported_quant'),
            (shard([tensor('a'), tensor('b')]), 'invalid_artifact'),
            (shard([tensor('a')], size=17), 'invalid_artifact'),
            (shard([tensor('a')], [field('bad', 9, struct.pack('<IQ', 8, 2**63))]), 'invalid_artifact'),
        ):
            with self.subTest(code=code), self.assertRaises(Problem) as error:
                self.file.write_bytes(data)
                inspect(self.file)
            self.assertEqual(code, error.exception.code)

    def test_missing_or_repeated_shard(self):
        first = self.file.with_name('test-00001-of-00002.gguf')
        split = [field('split.no', 2, struct.pack('<H', 0)), field('split.count', 2, struct.pack('<H', 2)),
                 field('split.tensors.count', 5, struct.pack('<i', 2))]
        first.write_bytes(shard([tensor('a')], split))
        with self.assertRaises(Problem) as error:
            inspect(first)
        self.assertEqual(error.exception.code, 'missing_shard')
        first.with_name('test-00002-of-00002.gguf').write_bytes(shard([tensor('b')], split))
        with self.assertRaisesRegex(Problem, 'shard index'):
            inspect(first)

    def test_unreadable_runtime_is_not_a_corrupt_model(self):
        from unittest.mock import patch
        from serve.local import llama_runtime
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = llama_runtime._dir(root, False)
            folder.mkdir()
            (folder / ('llama-server' + llama_runtime._EXT)).touch()
            (folder / 'archive.sha256').touch()
            with patch.object(Path, 'read_bytes', side_effect=PermissionError('private directory')):
                with self.assertRaises(Problem) as caught:
                    llama_runtime.binary(root, False, 'llama-server')
            self.assertEqual(caught.exception.code, 'backend_missing')
            self.assertNotIn('private directory', caught.exception.message)

    def test_request_cannot_read_files_or_reach_network(self):
        for path, payload in (
            ('completions', {'prompt': 'x', 'grammar_file': '/file'}),
            ('responses', {'input': [{'role': 'user', 'content': [{'type': 'input_image', 'image_url': 'https://example.org/'}]}]}),
            ('chat/completions', {'messages': [{'role': 'user', 'content': 'x'}],
                                  'response_format': {'json_schema': {'schema': {'$ref': 'file:///file'}}}}),
        ):
            with self.subTest(path=path), self.assertRaises(Problem):
                validate_request('/v1/' + path, payload, {})
