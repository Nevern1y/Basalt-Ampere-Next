"""Checkpoint validation must work without importing or even installing PyTorch."""
import json
from pathlib import Path
import tempfile
import unittest

from serve.local import Problem
from serve.local.transformers import _inspect


class Checkpoint(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.index = self.root / 'model.safetensors.index.json'
        self.names = [f'model-{i:05d}-of-00002.safetensors' for i in (1, 2)]
        self.mapping = dict(zip(('a', 'b'), self.names))
        self.put('config.json', dict(model_type='causal'))
        self.put('tokenizer.json', dict(version='1.0', model=dict(type='WordLevel', vocab={'hello': 0})))
        self.put(self.index, dict(weight_map=self.mapping, metadata=dict(total_size=8)))
        for key, name in self.mapping.items():
            self.shard(name, {key: dict(dtype='F32', shape=[1], data_offsets=[0, 4])})

    def put(self, path, obj):
        (self.root / path).write_text(json.dumps(obj), encoding='utf-8')

    def shard(self, name, header, size=4):
        raw = json.dumps(header).encode()
        (self.root / name).write_bytes(len(raw).to_bytes(8, 'little') + raw + bytes(size))

    def reject(self, code='invalid_artifact', path=None):
        with self.assertRaises(Problem) as error:
            _inspect(path or self.root)
        self.assertEqual(error.exception.code, code)

    def test_incomplete_and_wrong_shards(self):
        facts = _inspect(self.root)['facts']
        self.assertEqual((facts['shards'], facts['tensors']), (2, 2))
        self.reject('missing_shard', self.root / self.names[0])
        self.put(self.index, dict(weight_map=dict(zip(self.mapping, reversed(self.names)))))
        self.reject()
        self.put(self.index, dict(weight_map=self.mapping))
        (self.root / self.names[1]).unlink()
        self.reject('missing_shard')

    def test_truncation_overlap_and_invalid_dimensions(self):
        for shape, offsets, size in [([1], [0, 4], 3), ([1], [1, 5], 5), ([-1], [0, 4], 4),
                                     ([2**62, 4], [0, 4], 4), ([True], [0, 4], 4), ([2], [0, 4], 4)]:
            with self.subTest(shape=shape, offsets=offsets):
                self.shard(self.names[0], dict(a=dict(dtype='F32', shape=shape, data_offsets=offsets)), size)
                self.reject()
        (self.root / self.names[0]).write_bytes(b'\xff' * 8)
        self.reject()

    def test_no_code_quant_or_external_paths(self):
        self.put('config.json', dict(auto_map={'AutoModel': 'custom.Model'}))
        self.reject('unsupported_arch')
        self.put('config.json', dict(quantization_config=dict(bits=4)))
        self.reject('unsupported_quant')
        self.put('config.json', {})
        for name in ('../other.safetensors', r'C:\other.safetensors', 'weights.bin'):
            self.put(self.index, dict(weight_map={'a': name}))
            self.reject()
        self.index.write_bytes(b'{"weight_map":{},"weight_map":{}}')
        self.reject()

    def test_named_shards_and_multiple_variants(self):
        for key, name in self.mapping.items():
            (self.root / name).rename(self.root / f'{key}.safetensors')
        self.put(self.index, dict(weight_map={key: f'{key}.safetensors' for key in self.mapping}))
        self.assertEqual(_inspect(self.root)['facts']['shards'], 2)
        (self.root / 'variant.safetensors').touch()
        self.reject('ambiguous_artifact')
        self.assertEqual(_inspect(self.index)['facts']['shards'], 2)

    def test_template_participates_in_identity(self):
        original = _inspect(self.index)['facts']
        self.assertFalse(original['chat_template'])
        self.put('tokenizer_config.json', dict(chat_template='{{ messages }}'))
        updated = _inspect(self.index)['facts']
        self.assertTrue(updated['chat_template'])
        self.assertNotEqual(original['artifact_id'], updated['artifact_id'])
        (self.root / 'tokenizer.json').unlink()
        self.reject()
