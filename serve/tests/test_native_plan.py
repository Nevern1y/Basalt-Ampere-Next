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
        self.assertTrue(ProcessEngine.is_non_retryable_start_error(
            EngineStartError('--resident-budget-gib 4.0 too high: 16.1 GiB free, 12.2 GiB reserve; max 3.8')))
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

    def test_dense_reserve_is_not_the_expert_tier_and_is_charged_once(self):
        from launch import arguments
        g = {'context_length': 65536, 'attention.sliding_window_pattern': [True, False],
             'attention.sliding_window': 2048, 'attention.head_count_kv': 2, 'attention.key_length': 128,
             'full_attention_interval': 1, 'ssm.state_size': 128, 'ssm.time_step_rank': 2,
             'ssm.group_count': 2, 'ssm.conv_kernel': 4}
        def price(arch, experts, default, floor, explicit=None):
            args = arguments(['--spec', '0', '--max-context', '4096', '--vision', 'off'])
            args.vram_reserve_mib = explicit
            card = dict(share=1., free_mib=8000, capacity_mib=10000)
            pack = dict(arch=arch, prefix=arch, layers=2, experts=experts)
            defaults = dict(spec=0, kv='fp16', vram_reserve_mib=default, min_vram_reserve_mib=floor)
            plan = budget(args, pack, dict(gguf_kv={}, geometry=g, tensors={}),
                          {'experts': 1024 * experts, 'experts.max_layer_bytes': 512 * experts},
                          [card], 20000, None, dict(max_slots=8, vision=False), defaults)
            self.assertEqual(plan['phases']['devices'][0]['reserve_mib'], card['reserve_mib'])
            return card['reserve_mib'], card['load_mib'], plan['flags']
        for arch in ('museglimmer', 'qwen35', 'gemma4'):
            for default, floor in ((384, 256), (256, 128)):
                params = (arch, 0, default, floor)
                reserve, price0, flags = price(*params)
                self.assertEqual(reserve, default)
                self.assertNotIn('--vram-reserve-mib', flags)
                for n in (floor, 300, 1152):
                    reserve, cost, flags = price(*params, n)
                    self.assertEqual((reserve, cost - price0), (n, n - default))
                    self.assertEqual(flags[flags.index('--vram-reserve-mib') + 1], str(n))
                for n in (0, floor - 1):
                    with self.assertRaisesRegex(Problem, '--vram-reserve-mib'):
                        price(*params, n)
        for arch in ('gemma4', 'qwen35moe'):
            self.assertEqual(price(arch, 128, 384, 256)[0], 800)
            self.assertEqual(price(arch, 128, 384, 256, 0)[0], 0)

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
        pack = dict(arch='museglimmer', prefix='museglimmer', layers=2, experts=0, vision=True, dflash2=True)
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

    def test_muse_precision_requests_are_not_generic_native_or_external_options(self):
        from launch import arguments
        from serve.local.catalog import _features
        for flag in ('--kv', '--atx-activations', '--dense-prefill'):
            args = arguments([flag, 'fp16'])
            for backend in ('llama', 'transformers'):
                with self.subTest(flag=flag, backend=backend), self.assertRaisesRegex(Problem, flag):
                    _features(args, backend)
            for arch in ('qwen4exp', 'gemma4'):
                with self.subTest(flag=flag, arch=arch), self.assertRaisesRegex(Problem, flag):
                    basalt._check_precision(args, dict(arch=arch), {'kv': ['fp16']})
        for arch in ('qwen35moe', 'qwen4exp', 'inkling2'):
            with self.assertRaisesRegex(Problem, '--kv'):
                basalt._check_precision(arguments(['--kv', 'rotated-lsa']), dict(arch=arch), {'kv': ['rotated-lsa']})
        with self.assertRaisesRegex(Problem, 'ATX pack'):
            basalt._check_precision(arguments(['--atx-activations', 'int8']), dict(arch='museglimmer'), {})
        with self.assertRaisesRegex(Problem, '--kv'):
            basalt._check_precision(arguments(['--kv', 'nvfp4']), dict(arch='museglimmer'), {'kv': ['fp16']})

    def test_compression_default_does_not_change_unrequested_or_explicit_precision(self):
        from launch import arguments
        self.assertIsNone(arguments([]).kv)
        self.assertEqual(arguments(['--kv', 'compressed']).kv, 'hybrid-kvarn7v6')
        for kv in ('fp16', 'int8', 'hybrid-kvarn4', 'hybrid-kvarn4-lsa'):
            self.assertEqual(arguments(['--kv', kv]).kv, kv)

    def test_muse_cache_prices_aligned_scales_and_hybrid_window(self):
        from serve.models.admission import _cache
        g = {'attention.sliding_window_pattern': [True, False], 'attention.sliding_window': 2048,
             'attention.head_count_kv': 2, 'attention.key_length': 128, 'native_gguf': True}
        for mode, full, window in [('fp16', 512, 512), ('fp8', 256, 256), ('int8', 272, 272), ('nvfp4', 144, 512),
                                   ('rotated', 256, 512), ('rotated-lsa', 256, 512), ('fp16-lsa', 512, 512)]:
            with self.subTest(kv=mode):
                self.assertEqual(_cache('museglimmer', g, 2, 65536, 0, mode),
                                 (2 * (65536 * full + 2304 * window), 0))

        g['attention.head_count'] = 32
        for mode, record, tail in [('hybrid-kvarn4', 17920, 4096), ('hybrid-kvarn3-qjl', 16128, 2048)]:
            # No sealed pages before the first absolute boundary. One journal for each global layer only.
            n = tail + 256
            self.assertEqual(_cache('museglimmer', g, 2, n, 0, mode), ((n + 2304) * 1024, 0))
            extra = (128 + 256 * 32) * 128 * 4 if tail == 2048 else 0
            self.assertEqual(_cache('museglimmer', g, 2, n + 1, 0, mode),
                             ((n + 1 + 2304) * 1024 + 2 * record + extra, 0))
        for n in (127, 128, 129, 4352, 4353, 4736, 4737, 65536):
            with self.subTest(refined=n):
                body = max(0, ((n - 1) // 256 * 256 - 4224) // 128)
                hot = min(n, 128) * 1024 + max(0, min(4608, n - 128)) * 544
                self.assertEqual(_cache('museglimmer', g, 2, n, 0, 'hybrid-kvarn7v6'),
                                 (2304 * 1024 + hot + body * 2 * 28160, 0))
        dense = {'attention.head_count_kv': 4, 'attention.key_length': 256, 'full_attention_interval': 1,
                 'ssm.state_size': 128, 'ssm.time_step_rank': 32, 'ssm.group_count': 4, 'ssm.conv_kernel': 4}
        self.assertEqual(_cache('qwen35', dense, 1, 8193, 0, 'hybrid-kvarn7v6'),
                         (128 * 4096 + 8065 * 2176 + 31 * 4 * 55552, 0))
        full, _ = _cache('museglimmer', g, 2, 65536, 0, 'hybrid-kvarn4')
        device, pinned = _cache('museglimmer', g, 2, 65536, 4096, 'hybrid-kvarn4-lsa')
        self.assertEqual(pinned, 477 * 2 * 17920)  # also backs the first 32 pages under pressure
        self.assertGreater(device + pinned, full)

    def test_atx_companion_is_optional_and_charged_only_when_active(self):
        from launch import arguments
        mib = 1 << 20
        g = {'context_length': 65536, 'embedding_length': 6656, 'native_gguf': True,
             'attention.sliding_window_pattern': [True] * 4 + [False], 'attention.sliding_window': 2048,
             'attention.head_count_kv': 2, 'attention.key_length': 128, 'dflash.block_count': 5,
             'dflash.sliding_window': 2048, 'dflash.attention.head_count_kv': 8, 'dflash.attention.key_length': 128}
        target = {'blk.0.ffn_down.weight': dict(bytes=9000*mib, shape=[2048, 4096]),
                  'output.weight': dict(bytes=700*mib), 'token_embd.weight': dict(bytes=700*mib)}
        draft = {'dflash.fc.0.weight': dict(bytes=600*mib, shape=[6656, 6656], type='AIT2_U2_512'),
                 'dflash.selector.pred': dict(bytes=28*mib, type='Q4_0'),
                 'dflash.selector.succ': dict(bytes=28*mib, type='Q4_0')}
        adapter = dict(max_slots=64, vision=False, kv=['fp16', 'int8', 'nvfp4'])
        defaults = dict(kv='fp16', spec=0, drafter='', atx_activations='fp16')
        def estimate(*flags, companion=True, available=22000, **facts_from_pack):
            args = arguments(['--max-context', '65536', '--vram-reserve-mib', '1024', *flags])
            pack = dict(arch='museglimmer', prefix='museglimmer', layers=5, experts=0, vision=False,
                        dflash2=companion, drafter='dflash2' if companion else '', atx_activations=['fp16', 'int8'],
                        **facts_from_pack)
            meta = dict(gguf_kv={}, geometry=g, tensors={**target, **draft} if companion else target)
            card = dict(share=1., free_mib=8000, capacity_mib=10000)
            facts = budget(args, pack, meta, {'dflash': 656*mib} if companion else {}, [card], available, None, adapter, defaults)
            return facts, card['load_mib']

        base, floor = estimate(companion=False)
        # RAM reserved for the OS cannot double as spill storage. Moving the budget one MiB
        # across the joint boundary must change the required GPU floor, not truncate context.
        required = base['host_mib'] + 2048
        raised, exact = estimate('--ram-reserve-mib', '6144', available=required)
        self.assertEqual((raised['host_mib'], raised['phases']['host']['os_floor_mib'], exact), (required, 6144, 8000))
        limited, short = estimate('--ram-reserve-mib', '6144', available=required - 1)
        self.assertEqual((limited['context'], short), (65536, 8001))
        self.assertEqual(estimate('--ram-reserve-mib', '0')[0]['host_mib'], base['host_mib'])
        for flags in ([], ['--spec', '0']):
            off, price = estimate(*flags)
            self.assertEqual((off['host_mib'], price, off['spec'], off['drafter']), (base['host_mib'], floor, 0, ''))
        # No staging planes or loss of SWA precision for the mixed codec.
        rotated, tiled_floor = estimate('--kv', 'rotated-lsa')
        self.assertEqual((floor - tiled_floor, base['host_mib'] - rotated['host_mib'], rotated['attention']),
                         (32, 32, 'bounded-lsa'))
        self.assertEqual(estimate('--kv', 'fp16-lsa')[1], floor)
        with self.assertRaisesRegex(Problem, 'groups of 128'):
            estimate('--kv', 'hybrid-kvarn4-lsa', '--kv-resident', '4097')
        hybrid = estimate('--kv', 'hybrid-kvarn4-lsa', '--kv-resident', '4096', '--dense-prefill', 'int8')[0]
        self.assertEqual((hybrid['attention'], hybrid['dense_prefill'], hybrid['atx_activations']), ('adaptive-lsa', 'int8', 'fp16'))
        self.assertIn('--kv-resident', hybrid['flags'])
        # One global layer saves 46 MiB, but staging adds 51 MiB beyond the shared prompt planes.
        compact, price = estimate('--kv', 'nvfp4')
        self.assertEqual((price - floor, compact['host_mib'] - base['host_mib']), (5, 5))
        # With 45.25 MiB reusable, only 18.75 MiB additional staging remains for the same active KV.
        compact, price = estimate('--kv', 'nvfp4', idle_stage_cells=46336)
        self.assertEqual((price - floor, compact['host_mib'] - base['host_mib']), (-27, -27))
        staged, price = estimate('--kv', 'int8', idle_stage_cells=46336)
        tiled, target_price = estimate('--kv', 'int8', idle_stage_cells=46336, inline_int8_kv=True)
        self.assertEqual((price - target_price, staged['host_mib'] - tiled['host_mib']), (19, 19))
        self.assertEqual((tiled['kv'], tiled['context']), ('int8', 65536))
        # A different format still needs its staging workspace on the same binary.
        self.assertEqual(estimate('--kv', 'nvfp4', idle_stage_cells=46336, inline_int8_kv=True)[0]['host_mib'],
                         compact['host_mib'])
        for mode in ('auto', 'lookup'):
            chosen, cost = estimate('--dense-draft', mode)
            self.assertEqual((chosen['drafter'], chosen['spec'], cost, chosen['host_mib']), ('lookup', 16, floor, base['host_mib']))
        with self.assertRaisesRegex(Problem, '--dense-draft'):
            estimate('--dense-draft', 'auto', '--spec', '0')
        with self.assertRaisesRegex(Problem, 'DFlash'):
            estimate('--dense-draft', 'dflash2', companion=False)
        active, price = estimate('--spec', '16')
        self.assertEqual((active['spec'], active['drafter']), (16, 'dflash2'))
        # Five FP16 draft rings occupy 41.25 MiB. The packed selector can move; FC cannot.
        self.assertEqual(price - floor, 642)
        self.assertEqual(active['host_mib'] - base['host_mib'], 698)
        with self.assertRaisesRegex(Problem, 'DFlash'):
            estimate('--spec', '2', companion=False)
        with self.assertRaisesRegex(Problem, '16'):
            estimate('--spec', '17')

    def test_atx_plan_must_confirm_the_mode_and_isolate_restarts(self):
        import json
        from unittest.mock import patch
        from launch import arguments
        from serve.config import build_parser, parse_settings
        from serve.engine.flags import flag_value
        from serve.local import catalog
        from tools.model_file import ModelWriter

        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'target.basalt'
        writer = ModelWriter(str(path))
        writer.add_bytes('meta', json.dumps(dict(gguf_kv={'general.architecture': 'museglimmer'},
                         geometry={'context_length': 65536, 'embedding_length': 6656, 'native_gguf': True,
                                   'attention.sliding_window_pattern': [False], 'attention.sliding_window': 2048,
                                   'attention.head_count_kv': 2, 'attention.key_length': 128},
                         tensors={'output.weight': dict(offset=0, bytes=16, shape=[4, 4], type='AIT2_U2_512')})).encode())
        writer.add_bytes('gguf', bytes(16))
        writer.add_bytes('tokenizer/vocab.json', b'{"a":0}')
        writer.add_bytes('tokenizer/merges.txt', b'a a')
        writer.add_bytes('tokenizer/token_type.json', b'[1]')
        writer.close()
        pack = dict(arch='museglimmer', prefix='museglimmer', layers=1, experts=0, width=6656, model='ATX',
                    quant='AIT2_U2_512', mtp=False, dflash2=False, vision=False, atx_activations=['fp16', 'int8'])
        adapter = dict(arch='museglimmer', registered=True, max_slots=64, vision=False, kv=['fp16', 'nvfp4'])
        cap = dict(schema=1, version='test', build_archs='86', models=[adapter], pack=pack)
        defaults = dict(kv='fp16', atx_activations='fp16', spec=0, drafter='', max_context=4096, slots=1,
                        cards=[dict(token='GPU-0', visible=0, smi=0)], build_archs='86', mode='', shares=[])
        card = dict(index=0, uuid='GPU-0', pci='0', compute_cap='8.6', total_mib=10000, free_mib=8000)
        self.enterContext(patch.object(basalt.devices, 'select', return_value=[card]))
        self.enterContext(patch.object(basalt.psutil, 'virtual_memory', return_value=Namespace(total=32 << 30, available=22 << 30)))

        def select(mode, answer):
            options = ['--kv', 'nvfp4', '--atx-activations', mode] if mode else []
            args = arguments(['--model', str(path), '--engine-bin', __file__, '--max-context', '4096', '--gpu', '0', *options])
            with patch.object(basalt, '_probe', side_effect=[cap, defaults, answer]):
                return catalog.plan(path, args)

        original = select(None, defaults)
        self.assertIsNone(original.facts['requested']['atx_activations'])
        self.assertIsNone(original.facts['requested']['kv'])
        self.assertEqual((original.facts['atx_activations'], original.facts['kv']), ('fp16', 'fp16'))
        planned = dict(defaults, kv='nvfp4')
        with self.assertRaisesRegex(Problem, '--atx-activations'):
            select('int8', planned)
        with self.assertRaisesRegex(Problem, '--atx-activations'):
            select('fp16', {k: v for k, v in planned.items() if k != 'atx_activations'})
        with self.assertRaisesRegex(Problem, 'KV'):
            select('fp16', defaults)
        fp = select('fp16', planned)
        quant = select('int8', dict(planned, atx_activations='int8'))
        self.assertNotEqual(original.state_key, fp.state_key)
        self.assertNotEqual(fp.state_key, quant.state_key)
        self.assertNotEqual(basalt.environment(path, fp.args, fp.facts)['BASALT_RUNTIME_KEY'],
                            basalt.environment(path, quant.args, quant.facts)['BASALT_RUNTIME_KEY'])
        for key, value in [('atx_activations', 'int8'), ('kv', 'nvfp4')]:
            self.assertEqual(quant.facts['requested'][key], value)
            self.assertEqual(quant.facts[key], value)
        cmd = basalt.command(path, quant.args, quant.facts, 12345)
        _, _, file_flags, cli_flags = parse_settings(build_parser(), cmd[3:])
        self.assertEqual(flag_value(file_flags + cli_flags, '--atx-activations'), 'int8')
        self.assertEqual(flag_value(file_flags + cli_flags, '--kv'), 'nvfp4')

    def test_launch_config_v2_and_cli_override(self):
        import json
        from launch import arguments
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / 'v2.json'
            cfg.write_text(json.dumps({
                'version': 2,
                'server': {'port': 19950},
                'engine': {'scenario': 'interactive', 'vision': 'dynamic', 'kv': 'nvfp4', 'atx_activations': 'int8'},
                'models': [{'model': 'm.basalt', 'alias': 'demo', 'max-running': 2, 'max-context': 4096}],
            }), encoding='utf-8')
            parsed = arguments(['--config', str(cfg), '--entry', 'demo'])
            self.assertEqual((parsed.port, parsed.scenario, parsed.vision, parsed.alias, parsed.max_running, parsed.max_context),
                             (19950, 'interactive', 'on', 'demo', 2, 4096))
            self.assertEqual((parsed.kv, parsed.atx_activations), ('nvfp4', 'int8'))
            over = arguments(['--config', str(cfg), '--entry', 'demo', '--max-context', '8192', '--vision', 'off',
                              '--spec', '0', '--kv', 'int8', '--atx-activations', 'fp16'])
            self.assertEqual((over.kv, over.atx_activations), ('int8', 'fp16'))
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

    def test_only_dense_qwen_can_use_resident_rotated_cells(self):
        from launch import arguments
        from serve.models.admission import _cache
        g = {'attention.head_count_kv': 4, 'attention.key_length': 256, 'full_attention_interval': 4,
             'ssm.state_size': 128, 'ssm.time_step_rank': 16, 'ssm.group_count': 4, 'ssm.conv_kernel': 4,
             'context_length': 262144}
        args = arguments(['--kv', 'rotated-lsa', '--kv-resident', '4096'])
        pack = dict(arch='qwen35', prefix='qwen35', layers=64, experts=0)
        cards = [dict(share=1., free_mib=8000, capacity_mib=10000)]
        with self.assertRaisesRegex(Problem, 'kv-resident'):
            budget(args, pack, dict(gguf_kv={}, geometry=g, tensors={}), {}, cards, 16000, None,
                   dict(max_slots=64, vision=False), dict(spec=0, kv='fp16'))
        def size(profile):
            return _cache('qwen35', g, 64, 262144, 0, profile)[0]
        self.assertEqual(size('fp16') - size('rotated-lsa'), 8 << 30)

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
