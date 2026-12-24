"""Numerical and container regressions for the Ampere execution image."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from tools.convert.modern import _fp8, inspect_pack, prepare
from tools.model_file import ENTRY, HEADER, ModelFile, ModelWriter


class ModernPackTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name) / 'cache'
        self.path = Path(tmp.name) / 'pack.basalt'

    def pack(self, quant=40):
        # Small shape exercises the converter, not a supported model geometry.
        w = ModelWriter(str(self.path))
        self.codes = np.arange(256, dtype=np.uint8).view('i1').reshape(2, 128)
        self.scales = np.array([.0002179827, 2 ** -27], '<f4')
        head = self.codes.tobytes() + self.scales.tobytes() + bytes(248)
        w.add_bytes('head_i8', head)
        w.add_bytes('dense', bytes(64))
        w.add_bytes('dense.index', b'output.weight 0 0 0 0 0 0 128 2 8 0 32 0 0 0 0 0 0 0\n')
        w.add_bytes('gguf', bytes(64))
        w.add_bytes('hc8', b'unmodified')
        n = 3 * 128 * 128
        size = n // 64 * 36 + 16 if quant == 40 else n // 128 * 132
        w.add_bytes('experts.layout', f'0 {quant} {quant} 0 {size}\n'.encode())
        w.add_bytes('experts', bytes(range(256)) * (size // 256) + bytes(size % 256))
        w.add_bytes('dflash2', struct.pack('<e32b', -.125, *range(-16, 16)))
        kv = {'general.architecture': 'qwen4exp', 'qwen4exp.block_count': 1,
              'qwen4exp.embedding_length': 128, 'qwen4exp.expert_count': 1,
              'qwen4exp.expert_feed_forward_length': 128}
        meta = {'gguf_kv': kv, 'tensors': {}, 'head_i8': {'section': 'head_i8', 'scale': 'fp32',
                'align': 256, 'bytes': len(head), 'in': 128, 'out': 2, 'scales_offset': 256},
                'dflash2': {'tensors': {'fc.weight': dict(type='Q8_0', offset=0, bytes=34, shape=[1, 32])}}}
        w.add_bytes('meta', json.dumps(meta).encode())
        w.close()
        return ModelFile(str(self.path)), meta

    def test_exact_head_logits_draft_and_expert_payloads(self):
        from tools.check_conversion import verify as check_conv
        for quant in (40, 46):
            source, meta = self.pack(quant)
            plan = inspect_pack(source, meta, self.cache)
            path = prepare(self.path, self.cache)
            self.assertEqual(path.stat().st_size, plan['cache_bytes'])
            self.assertEqual(inspect_pack(source, meta, self.cache)['cache_bytes'], 0)
            self.assertEqual(prepare(self.path, self.cache), path)
            image = ModelFile(str(path))
            self.assertEqual(image.version, 3)
            self.assertTrue(image.is_manifest)
            # Zero-copy: unchanged experts and gguf stay in source pack (part 2).
            self.assertEqual(Path(image.section_location('experts')[0]).resolve(), self.path.resolve())
            self.assertEqual(Path(image.section_location('gguf')[0]).resolve(), self.path.resolve())
            self.assertTrue(all(image.verify(k) for k in image.names()))
            self.assertEqual(source.read('experts'), image.read('experts'))
            self.assertTrue(source.verify('head_i8'))
            report = check_conv(self.path, path, full=True)
            self.assertEqual(report['runtime_version'], 3)
            output = json.loads(image.read('meta'))['tensors']['output.weight']
            self.assertEqual(output['section'], 'gguf_ampere')
            data = image.read('gguf_ampere')[output['offset']:]
            x = np.linspace(-1, 1, 128)
            ref = (self.codes.astype(float) @ x) * self.scales
            logits = np.zeros(2)
            for i, (scale, *codes) in enumerate(struct.iter_unpack('<f32b', data)):
                start = (i % 4) * 32
                logits[i // 4] += scale * (x[start:start + 32] @ codes)
            np.testing.assert_allclose(logits, ref, rtol=1e-12, atol=0)
            draft = np.frombuffer(image.read('dflash2'), '<u2').astype('<u4') << 16
            np.testing.assert_array_equal(draft.view('<f4'), np.arange(-16, 16) * -.125)

    def test_hc_signed_subnormals_saturation_and_nan(self):
        codes = np.array([[0, 1, 8, 56, 126, 129, 184, 254]], 'u1')
        scales = np.array([0x3f00], '<u2')  # 0.5, not an FP16 word
        decoded = (_fp8(codes, scales).astype('<u4') << 16).view('<f4')
        np.testing.assert_array_equal(decoded[0], [0, 2**-10, 2**-7, .5, 224, -2**-10, -.5, -224])
        with self.assertRaises(ValueError):
            _fp8(np.array([[127]], 'u1'), scales)

    def test_overlap_and_bad_scale_span(self):
        source, meta = self.pack()
        meta['head_i8']['scales_offset'] = 0
        with self.assertRaisesRegex(ValueError, 'overlapping tensor'):
            inspect_pack(source, meta)
        with self.path.open('r+b') as f:
            f.seek(HEADER.size + ENTRY.size + 64)
            f.write(struct.pack('<Q', source.section('head_i8')[0]))
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            ModelFile(str(self.path))

    def test_corrupt_codes_not_published(self):
        source, _ = self.pack()
        with self.path.open('r+b') as f:
            f.seek(source.section('head_i8')[0])
            f.write(b'bad')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            prepare(self.path, self.cache)
        self.assertFalse(list(self.cache.glob('*.basalt')))


if __name__ == '__main__':
    unittest.main()
