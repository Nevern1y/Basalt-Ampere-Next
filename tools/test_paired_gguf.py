import io
import json
import unittest
from argparse import Namespace
from pathlib import Path

from serve.local import llama
from tools.paired_gguf import _command, _observed, _settings, _summary


class GGUFComparison(unittest.TestCase):
    def test_profile_isolation(self):
        flags = llama._flags(Path('private.gguf'), dict(devices=[{}], gpu_layers=7, context=512, slots=1, shares=[]))
        flags += ['--alias', 'private', '--log-verbosity', '1', '--cache-ram', '0', '--ctx-checkpoints', '0']
        manual = Namespace(gpu_layers=0, fit='off', batch_size=128, ubatch_size=64, n_cpu_moe=5,
                           cache_ram=0, no_repack=False, no_cache_prompt=True)
        for name in ('basalt', 'stock', 'manual'):
            argv = _command(flags.copy(), name, manual)
            report = _settings(argv)
            self.assertNotIn('private', json.dumps(report))
            self.assertEqual(report['--ctx-size'], '512')
            self.assertEqual(report['--gpu-layers'], {'basalt': '7', 'stock': 'default', 'manual': '0'}[name])
            self.assertEqual(report['cache_prompt'], name != 'manual')
            self.assertEqual(report['repack'], name != 'basalt')
            self.assertEqual(report['--n-cpu-moe'], '5' if name == 'manual' else 'default')

    def test_actual_not_estimator_or_free_text(self):
        report = _observed(io.StringIO('private GPU-abc /path/to/model\nload_tensors: offloaded 7/31 layers to GPU\n'
                                       'load_tensors: CUDA0 model buffer size =  1.75 MiB\nllama_context: n_ctx_seq = 512\n'))
        self.assertEqual(report, dict(gpu_layers=7, total_layers=31, weights_mib={'CUDA0': 1.75}, n_ctx_seq=512))

    def test_mismatched_reuse_or_output_not_comparable(self):
        row = dict(route='direct', accepted=7, finish='stop', output_sha256='a', fresh=3, reused=0,
                   ttft_ms=1, prefill_ms=0, accepted_s=None, gap_p95_ms=None, total_ms=2)
        leg = dict(profile='basalt', observed={}, startup_ms=1, rows=[row] * 4)
        other = dict(leg, rows=[dict(row, route='gateway', fresh=1, reused=2, output_sha256='b')] * 4)
        summary = _summary([leg, other])['basalt']
        self.assertFalse(summary['same_cache'])
        self.assertFalse(summary['same_output'])
