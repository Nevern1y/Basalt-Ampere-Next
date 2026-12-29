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

    def test_restart_skips_deterministic_pool_and_oom_failures(self):
        from unittest import mock
        from serve.engine.process import EngineStartError, ProcessEngine
        self.assertTrue(ProcessEngine.is_non_retryable_start_error(
            EngineStartError('--checkpoint-pool-mib 371 fits fewer than two checkpoints of this model')))
        # Deterministic OOM / reserve refusal must fail fast without retrying or sleeping.
        self.assertTrue(ProcessEngine.is_non_retryable_start_error(
            EngineStartError('inkling2: --vram-reserve-mib 9500 MiB cannot be met after loading')))
        self.assertTrue(ProcessEngine.is_non_retryable_start_error(
            EngineStartError('out of device memory')))
        self.assertTrue(ProcessEngine.is_non_retryable_start_error(
            EngineStartError('inkling2: spill plan: even with every expert in RAM the card is 4917 MiB short (--max-context 4096)')))
        self.assertFalse(ProcessEngine.is_non_retryable_start_error(
            EngineStartError('engine exited before READY')))
        eng = object.__new__(ProcessEngine)
        eng.info, eng.spawn, eng.slot_cv = {}, ('basalt', []), mock.MagicMock()
        eng.slot_cv.__enter__.return_value = None
        eng.slot_cv.__exit__.return_value = False
        eng.proc = mock.MagicMock()
        eng.close = mock.MagicMock()
        calls = []

        def fake_init(*_a):
            calls.append(1)
            raise EngineStartError('CUDA out of memory while allocating arena')

        with mock.patch.object(ProcessEngine, '__init__', fake_init), \
             mock.patch('serve.engine.process.time.sleep') as m_sleep:
            with self.assertRaises(EngineStartError):
                ProcessEngine.restart(eng, tries=3)
        self.assertEqual(len(calls), 1)
        m_sleep.assert_not_called()

    def test_missing_template_only_permits_raw_unless_dialect_builds_it(self):
        kv = {'general.architecture': 'qwen35'}
        self.assertEqual(protocol({'gguf_kv': kv}, {})[2], ['completion'])
        with self.assertRaisesRegex(ValueError, 'template'):
            protocol({'gguf_kv': kv}, {'chat_template.jinja': b'{% if %}'})
        kv = {'general.architecture': 'qwen4exp', 'tokenizer.ggml.pre': 'qwen4'}
        self.assertIn('chat', protocol({'gguf_kv': kv}, {'tokenizer.json': b'{"pre":"qwen4"}'})[2])
        self.assertIn('chat', protocol({'gguf_kv': {'general.architecture': 'deepseek41'}}, {})[2])
        self.assertIn('chat', protocol({'gguf_kv': {'general.architecture': 'ernie55'}}, {})[2])
        self.assertEqual(protocol({'gguf_kv': {'general.architecture': 'gemma4'}}, {})[2], ['completion'])

    def test_embedded_vision_budget_without_mmproj_section(self):
        args = Namespace(spec=0, kv_resident=None, max_context=4096, max_running=1, vision='on',
                         scenario='agent', vram_reserve_mib=768, expert_profile='', gpu_mode=None, short_read=None,
                         adapt_swaps=None, queue_cost=None, vram_value=False, dm_a3b=False, q8_index=False,
                         ampere_top8=False, no_branch_cache=False, pool_workers=None, reproducible=True,
                         min_free_ram_gib=0, min_free_vram_mib=0)
        g = {'context_length': 65536, 'attention.sliding_window_pattern': [True, False],
             'attention.sliding_window': 512, 'attention.head_count_kv': 4, 'attention.key_length': 256}
        pack = dict(arch='gemma4', prefix='gemma4', layers=2, experts=0, vision=True)
        meta = dict(gguf_kv={}, geometry=g, tensors={'blk.0.ffn_down.weight': {'bytes': 1 << 28}, 'v.proj': {'bytes': 1 << 20}})
        adapter = dict(max_slots=8, vision=True, kv=['fp16'])
        defaults = dict(kv='fp16', spec=0, drafter='')
        card = dict(share=1., free_mib=8000, capacity_mib=10000)
        result = budget(args, pack, meta, {}, [card], 32000, None, adapter, defaults)
        self.assertTrue(result['vision'])

    def test_stq_opt_in_survives_worker_isolation_only_for_muse_stq(self):
        from unittest.mock import patch
        from launch import arguments
        from serve.local import catalog, manager
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = arguments(['--engine-bin', __file__])
            facts = dict(architecture='museglimmer', backend='basalt', artifact_id='model', version='release',
                         dialect='museglimmer', gpu_mode='single', flags=[], vision=False, profile_digest='',
                         devices=[], sections={'stq': 8192})
            item = catalog.Selection(root, args, facts)
            def worker(value):
                with patch.dict('os.environ', BASALT_STQ_PROMPT_Q8=value, BASALT_WORKER_KEY='private'):
                    env = manager._environment(item, root, root)
                    self.assertNotIn('BASALT_WORKER_KEY', env)
                    return env.get('BASALT_STQ_PROMPT_Q8')
            self.assertEqual(worker('1'), '1')
            for value in ('', '0', 'off', 'false', '10'):
                self.assertIsNone(worker(value))
            facts['sections'] = {'gguf': 8192}
            self.assertIsNone(worker('1'))

    def test_dense_stq_spill_counts_indexed_projections_once_and_keeps_head_on_gpu(self):
        from launch import arguments
        args = arguments(['--spec', '16', '--max-context', '32768', '--vision', 'on'])
        g = {'context_length': 65536, 'attention.sliding_window_pattern': [True, False],
             'attention.sliding_window': 2048, 'attention.head_count_kv': 2, 'attention.key_length': 128}
        pack = dict(arch='museglimmer', prefix='museglimmer', layers=2, experts=0, vision=True)
        mib = 1 << 20
        tensors = {'blk.0.ffn_down.weight': dict(section='stq', bytes=11000*mib, shape=[2048, 4096]),
                   'output.weight': dict(bytes=700*mib), 'token_embd.weight': dict(bytes=700*mib),
                   'dflash.fc.0.weight': dict(bytes=1800*mib), 'v.proj': dict(bytes=1600*mib)}
        meta = dict(gguf_kv={}, geometry=g, tensors=tensors)
        card = dict(share=1., free_mib=8000, capacity_mib=10000)

        def estimate():
            return budget(args, pack, meta, {'stq': 11000*mib}, [card], 22000, None,
                          dict(max_slots=64, vision=True), dict(kv='fp16', spec=16, drafter='dflash2', max_context=8192))

        first = estimate()
        self.assertLessEqual(card['load_mib'], card['free_mib'])
        self.assertGreater(card['load_mib'], 700 + 1800)
        self.assertLess(first['host_mib'], 22000)
        self.assertEqual(first['context'], 32768)
        args.max_context = 0
        self.assertEqual(estimate()['context'], 8192)
        args.max_context = 32768
        args.max_running = 10
        batched = estimate()
        args.max_context *= 2
        doubled = estimate()
        self.assertEqual(doubled['host_mib'] - batched['host_mib'], 32)  # 32768 rows × 2 heads × 128 × 4 bytes, once
        args.max_running = 1
        args.max_context = 32768
        args.vision = 'off'
        self.assertEqual(first['host_mib'] - estimate()['host_mib'], 1600)
        floor = card['load_mib']
        tensors['dflash.selector.pred'] = tensors['dflash.selector.succ'] = dict(bytes=100*mib, shape=[256, 204800])
        mapped = estimate()
        self.assertEqual(card['load_mib'], floor)
        self.assertEqual(mapped['host_mib'] + 1600, first['host_mib'] + 200)
        args.spec = 0
        estimate()
        self.assertEqual(card['load_mib'], floor - 1800)
        args.spec = 16
        args.resident_budget_gib = 2
        estimate()
        self.assertGreater(card['load_mib'], card['free_mib'])

    def test_launch_config_v2_and_cli_override(self):
        import json
        from launch import arguments
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / 'v2.json'
            cfg.write_text(json.dumps({
                'version': 2,
                'server': {'port': 19950},
                'engine': {'scenario': 'interactive', 'vision': 'dynamic'},
                'models': [{'model': 'm.basalt', 'alias': 'demo', 'max-running': 2, 'max-context': 4096}],
            }), encoding='utf-8')
            parsed = arguments(['--config', str(cfg), '--entry', 'demo'])
            self.assertEqual((parsed.port, parsed.scenario, parsed.vision, parsed.alias, parsed.max_running, parsed.max_context),
                             (19950, 'interactive', 'on', 'demo', 2, 4096))
            over = arguments(['--config', str(cfg), '--entry', 'demo', '--max-context', '8192', '--vision', 'off', '--spec', '0'])
            self.assertEqual((over.max_context, over.vision, over.spec), (8192, 'off', 0))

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
        adapter = dict(max_slots=8, vision=True, kv=['fp8', 'fp16'])
        defaults = dict(kv='fp16', spec=0)
        card = dict(share=1., free_mib=8000, capacity_mib=10000)
        result = budget(args, pack, meta, {}, [card], 32000, None, adapter, defaults)
        self.assertEqual(result['kv'], 'fp16')
        host = result['phases']['host']
        self.assertTrue(host['checkpoint_pool_auto'])
        for scenario, enabled in [('low-ram', True), ('benchmark', False)]:
            other = budget(Namespace(**{**vars(args), 'scenario': scenario}), pack, meta, {}, [card.copy()],
                           32000, None, adapter, defaults)['phases']['host']
            self.assertEqual(other['checkpoint_pool_auto'], enabled)
            self.assertEqual(host['total_mib'] - other['total_mib'],
                             host['checkpoint_pool_mib'] - other['checkpoint_pool_mib'])
        for flag in ('--kv', '--exp', '--adapt-swaps', '--prefill', '--short-read'):
            self.assertNotIn(flag, result['flags'])
        first = card['load_mib']
        args.max_context += 4096
        budget(args, pack, meta, {}, [card], 32000, None, adapter, defaults)
        # The ring stays 512 positions. Only one layer grows: 4096 * 4 heads * 256 * 4 bytes.
        self.assertEqual(card['load_mib'] - first, 16)
        args.spec = None
        auto = budget(args, dict(pack, drafter='assistant'), meta, {}, [card], 32000, None, adapter,
                      dict(defaults, spec=5))
        self.assertEqual((auto['spec'], auto['drafter']), (5, 'assistant'))
        self.assertNotIn('--spec', auto['flags'])
        args.kv_resident = 512
        with self.assertRaisesRegex(Problem, 'kv-resident'):
            budget(args, pack, meta, {}, [card], 32000, None, adapter, defaults)

    def test_v8_expert_layout_validation_and_multipart_grouping(self):
        import json
        from serve.local import catalog
        from tools.model_file import ModelFile, ModelWriter, MultiPartModelWriter
        with tempfile.TemporaryDirectory() as d:
            td = Path(d)
            # Multi-part grouping in catalog.variants()
            p1, p2 = td / 'BigModel-01.basalt', td / 'BigModel-02.basalt'
            mw = MultiPartModelWriter(str(p1), max_part_bytes=(64 << 10) + (2 << 20))
            mw.add_bytes('meta', b'{"gguf_kv":{},"tensors":{}}')
            mw.add_bytes('experts', b'x' * (3 << 20))
            mw.close()
            self.assertEqual([p.name for p in catalog.variants(td)], ['BigModel-01.basalt'])
            mf = ModelFile(str(p1))
            self.assertEqual((mf.version, mf.part_count), (3, 2))
            self.assertEqual(mf.read('experts'), b'x' * (3 << 20))

            # v8 per-expert layout accepted, malformed rejected
            v8 = (
                '# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert 2, total 300)\n'
                '0 14 8 0 200 14\n'
                'e 0 1 12 7 12 100\n'
                'e 0 0 14 8 14 200\n'
            ).encode()
            vp = td / 'v8.basalt'
            w = ModelWriter(str(vp))
            w.add_bytes('meta', json.dumps({
                'gguf_kv': {}, 'tensors': {'w': {'type': 'F32', 'offset': 0, 'bytes': 16, 'shape': [4]}}
            }).encode())
            w.add_bytes('gguf', bytes(16))
            w.add_bytes('experts', bytes(300))
            w.add_bytes('experts.layout', v8)
            w.close()
            mv = ModelFile(str(vp))
            meta = json.loads(mv.read('meta'))
            pack = {'layers': 1, 'experts': 2}
            sizes = {k: v[1] for k, v in mv.sections.items()}
            _, quants, largest = basalt._layout(mv, meta, pack, sizes)
            self.assertEqual((quants, largest), ([7, 8, 12, 14], 300))

            # Missing expert line rejected
            bad_p = td / 'v8_bad.basalt'
            w = ModelWriter(str(bad_p))
            w.add_bytes('meta', mv.read('meta'))
            w.add_bytes('gguf', bytes(16))
            w.add_bytes('experts', bytes(300))
            w.add_bytes('experts.layout', (
                '# experts v8: x (n_expert 2, total 300)\n'
                '0 14 8 0 200 14\n'
                'e 0 0 14 8 14 200\n'
            ).encode())
            w.close()
            with self.assertRaisesRegex(ValueError, 'missing per-expert'):
                basalt._layout(ModelFile(str(bad_p)), meta, pack, sizes)

    def test_explicit_spec_keeps_queue_cost_decoupled_from_draft_auto(self):
        from serve.models.admission import _optimized
        result = Namespace(kv_resident=4096, drafter='dflash2', spec=8)
        base_args = dict(short_read=None, adapt_swaps=None, no_branch_cache=False,
                         reproducible=False, scenario='agent', gpu_mode=None,
                         pool_workers=7, inspect=False, dm_a3b=False, q8_index=False,
                         max_running=1, vram_value=False, ampere_top8=False)
        flags_fixed = _optimized(Namespace(spec=8, queue_cost=None, **base_args), result, profile=True, modern=True)
        exp_fixed = flags_fixed[flags_fixed.index('--exp') + 1].split(',')
        self.assertNotIn('draft_auto=1', exp_fixed)
        self.assertIn('queue_cost=1', exp_fixed)
        self.assertIn('swap_auto=1', exp_fixed)

        flags_no_qc = _optimized(Namespace(spec=8, queue_cost=False, **base_args), result, profile=True, modern=True)
        exp_no_qc = flags_no_qc[flags_no_qc.index('--exp') + 1].split(',')
        self.assertNotIn('queue_cost=1', exp_no_qc)
        self.assertNotIn('draft_auto=1', exp_no_qc)
        self.assertIn('swap_auto=1', exp_no_qc)

    def test_launch_ram_controls_validate_and_pass_through(self):
        from launch import arguments
        parsed = arguments(['--resident-budget-gib', '9.5', '--ram-reserve-mib', '2048'])
        self.assertEqual((parsed.resident_budget_gib, parsed.ram_reserve_mib), (9.5, 2048))
        for bad in (['--resident-budget-gib', '0'], ['--resident-budget-gib', '-1'],
                    ['--resident-budget-gib', 'nan'], ['--ram-reserve-mib', '-1']):
            with self.assertRaises(SystemExit) as ctx:
                arguments(bad)
            self.assertEqual(ctx.exception.code, 2)
        g = {'context_length': 65536, 'attention.sliding_window_pattern': [True, False],
             'attention.sliding_window': 512, 'attention.head_count_kv': 4, 'attention.key_length': 256}
        pack = dict(arch='gemma4', prefix='gemma4', layers=2, experts=0)
        meta = dict(gguf_kv={}, geometry=g, tensors={'blk.0.ffn_down.weight': {'bytes': 1 << 28}})
        adapter = dict(max_slots=8, vision=True, kv=['fp16'])
        defaults = dict(kv='fp16', spec=0)
        card = dict(share=1., free_mib=8000, capacity_mib=10000)
        args = Namespace(spec=0, kv_resident=None, max_context=4096, max_running=1, vision='off',
                         scenario='agent', vram_reserve_mib=768, expert_profile='', gpu_mode=None, short_read=None,
                         adapt_swaps=None, queue_cost=None, vram_value=False, dm_a3b=False, q8_index=False,
                         ampere_top8=False, no_branch_cache=False, pool_workers=None, reproducible=True,
                         min_free_ram_gib=0, min_free_vram_mib=0, resident_budget_gib=9.5, ram_reserve_mib=2048)
        result = budget(args, pack, meta, {}, [card], 32000, None, adapter, defaults)
        self.assertIn('--resident-budget-gib', result['flags'])
        self.assertEqual(result['flags'][result['flags'].index('--resident-budget-gib') + 1], '9.5')
        self.assertIn('--ram-reserve-mib', result['flags'])
        self.assertEqual(result['flags'][result['flags'].index('--ram-reserve-mib') + 1], '2048')
