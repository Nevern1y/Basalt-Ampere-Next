"""Native policy tests. No CUDA contexts or model weights required."""
from argparse import Namespace
from pathlib import Path
import struct
import tempfile
import unittest

from serve.local import Problem, basalt
from serve.models.admission import budget, protocol


class NativePlan(unittest.TestCase):
    def test_physical_order_must_match_narrowed_engine_uuids(self):
        cards = [dict(index=i, uuid=f'GPU-{i}', compute_cap=cc, total_mib=12000, free_mib=9000)
                 for i, cc in ((1, '8.9'), (0, '8.6'))]
        answer = dict(cards=[dict(token='GPU-1', visible=0, smi=1), dict(token='GPU-0', visible=1, smi=0)],
                      mode='split', shares=[.75, .25], build_archs='86-real,89-real')
        args = Namespace(gpu_mode='split', gpu_share='3,1', vram_tier='auto')
        basalt._map_cards(cards, answer, args)
        self.assertEqual([(c['index'], c['cuda'], c['share']) for c in cards], [(1, 0, .75), (0, 1, .25)])
        with self.assertRaisesRegex(Problem, 'order'):
            basalt._map_cards(cards[::-1], answer, args)
        with self.assertRaisesRegex(Problem, 'sm_89'):
            basalt._map_cards(cards, dict(answer, build_archs='86'), args)

    def test_cold_order_is_complete_and_wrong_geometry_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            facts = dict(profile='routing', profile_layers=3, experts=4)
            path = basalt._cold_profile(Path(d), facts)
            pairs = list(struct.iter_unpack('<HH', path.read_bytes()[20:20 + 12 * 4]))
            self.assertEqual(pairs[:3], [(0, 0), (1, 0), (2, 0)])
            self.assertEqual(set(pairs), {(i, j) for i in range(3) for j in range(4)})
            args = Namespace(expert_profile=str(path))
            self.assertEqual(basalt._profile(args, facts)[0], path)
            with self.assertRaisesRegex(Problem, 'ranking'):
                basalt._profile(args, dict(facts, experts=8))
            raw = bytearray(path.read_bytes())
            raw[24:28] = raw[20:24]
            path.write_bytes(raw)
            with self.assertRaisesRegex(Problem, 'duplicate'):
                basalt._profile(args, facts)

    def test_missing_template_only_permits_raw_unless_dialect_builds_it(self):
        kv = {'general.architecture': 'qwen35'}
        self.assertEqual(protocol({'gguf_kv': kv}, {})[2], ['completion'])
        with self.assertRaisesRegex(ValueError, 'template'):
            protocol({'gguf_kv': kv}, {'chat_template.jinja': b'{% if %}'})
        kv = {'general.architecture': 'qwen4exp', 'tokenizer.ggml.pre': 'qwen4'}
        self.assertIn('chat', protocol({'gguf_kv': kv}, {'tokenizer.json': b'{"pre":"qwen4"}'})[2])

    def test_loop_passes_own_their_kv_and_convolution_state(self):
        from serve.models.admission import _cache
        g = {'attention.sliding_window_pattern': [True, False, True, False], 'attention.sliding_window': 1024,
             'attention.head_count_kv': 8, 'attention.key_length': 128, 'shortconv.l_cache': 4,
             'embedding_length': 2304, 'expert_used_count': 8, 'loop.start': 1, 'loop.end': 3, 'loop.count': 3}
        before = _cache('inkling2', g, 4, 4096, 0)[0]
        after = _cache('inkling2', g, 4, 8192, 0)[0]
        self.assertEqual(after - before, 4096 * 4 * 8 * 128 * 4)
        self.assertGreater(before, 4 * (4096 + 1024) * 8 * 128 * 4)

    def test_dense_sliding_window_has_no_expert_or_hybrid_flags(self):
        args = Namespace(spec=0, kv_resident=None, max_context=4096, max_running=1, vision='auto',
                         scenario='agent', vram_reserve_mib=768, expert_profile='', gpu_mode=None, short_read=None,
                         adapt_swaps=None, queue_cost=None, vram_value=False, dm_a3b=False, q8_index=False,
                         ampere_top8=False, no_branch_cache=False, pool_workers=None, reproducible=True,
                         min_free_ram_gib=0, min_free_vram_mib=0)
        g = {'context_length': 65536, 'attention.sliding_window_pattern': [True, False],
             'attention.sliding_window': 512, 'attention.head_count_kv': 4, 'attention.key_length': 256}
        pack = dict(arch='gemma4', prefix='gemma4', layers=2, experts=0)
        meta = dict(gguf_kv={}, geometry=g, tensors={'blk.0.ffn_down.weight': {'bytes': 1 << 28}})
        adapter = dict(max_slots=8, vision=True, kv=['fp16', 'fp8'])
        card = dict(share=1., free_mib=8000, capacity_mib=10000)
        result = budget(args, pack, meta, {}, [card], 32000, None, adapter)
        self.assertEqual(result['kv'], 'fp16')
        for flag in ('--kv', '--exp', '--adapt-swaps', '--prefill', '--short-read'):
            self.assertNotIn(flag, result['flags'])
        first = card['load_mib']
        args.max_context += 4096
        budget(args, pack, meta, {}, [card], 32000, None, adapter)
        # The ring stays 512 positions. Only one layer grows: 4096 * 4 heads * 256 * 4 bytes.
        self.assertEqual(card['load_mib'] - first, 16)
        args.kv_resident = 512
        with self.assertRaisesRegex(Problem, 'kv-resident'):
            budget(args, pack, meta, {}, [card], 32000, None, adapter)
