"""Resource planning: synthetic budgets are not hardware benchmarks."""
import unittest

from serve.models.ampere import MIB, STREAM_MIN, plan


class AmpereAdmission(unittest.TestCase):
    def setUp(self):
        self.meta = {'gguf_kv': {'general.architecture': 'qwen4exp', 'qwen4exp.block_count': 40,
                                'qwen4exp.context_length': 1048576, 'qwen4exp.expert_count': 256,
                                'qwen4exp.full_attention_interval': 4, 'qwen4exp.attention.head_count_kv': 2,
                                'qwen4exp.attention.key_length': 256, 'qwen4exp.attention.indexer.key_length': 128,
                                'qwen4exp.rope.dimension_count': 64},
                     'tensors': {'output.weight': {'type': 'Q8_0', 'bytes': 512 * MIB}},
                     'dflash2': {'block': 8}}
        self.sizes = {'dense': 768 * MIB, 'dense.index': 512, 'hc8': 350 * MIB, 'gguf': 14000 * MIB,
                      'experts': 18000 * MIB, 'experts.layout': 1024, 'dflash2': 768 * MIB,
                      'vision/mmproj': 860 * MIB}

    def fit(self, total=10240, free=8192, ram=20480, **kwargs):
        return plan(self.meta, self.sizes, total, free, ram, scenario='agent', **kwargs)

    def test_tight_card_keeps_the_model_and_disables_only_optional_draft(self):
        small = self.fit(4096, 3900)
        self.assertFalse(small.drafter)
        self.assertTrue(small.vision)
        self.assertLessEqual(small.load_mib, 3900)
        with self.assertRaisesRegex(ValueError, 'VRAM'):
            self.fit(4096, 3900, spec=7)
        with self.assertRaisesRegex(ValueError, 'VRAM'):
            self.fit(4096, 1800)

    def test_host_or_device_pressure_limits_auto_but_not_manual_context(self):
        large = self.fit(ram=32000)
        busy = self.fit(ram=13000)
        self.assertLess(busy.context, large.context)
        self.assertLess(self.fit(free=5400, ram=32000).context, large.context)
        with self.assertRaisesRegex(ValueError, 'RAM'):
            self.fit(ram=11000, context=524288)
        with self.assertRaisesRegex(ValueError, 'context'):
            self.fit(context=1048577)
        self.assertEqual(self.fit(context=393216, spec=7).context, 393216)
        self.assertEqual(self.fit(context=8192).kv_resident, 0)
        self.assertEqual(self.fit(context=32768, kv_resident=1).kv_resident, STREAM_MIN)
        self.assertEqual(self.fit(context=32768, kv_resident=0).kv_resident, 0)
        with self.assertRaisesRegex(ValueError, 'VRAM'):
            self.fit(context=524288, kv_resident=0)

    def test_large_reserve_is_not_available_for_pinned_history(self):
        options = dict(context=393216, kv_resident=STREAM_MIN)
        required = self.fit(**options).host_mib + 2048
        exact = self.fit(ram=required, host_floor_mib=6144, **options)
        self.assertEqual((exact.context, exact.host_mib), (393216, required))
        with self.assertRaisesRegex(ValueError, 'RAM'):
            self.fit(ram=required - 1, host_floor_mib=6144, **options)
        self.assertEqual(self.fit(ram=16000, host_floor_mib=6144).context, self.fit(ram=13952).context)

    def test_pinned_history_competes_with_experts_only_in_auto(self):
        first = self.fit(ram=24000)
        self.sizes['experts'] //= 4
        self.assertGreater(self.fit(ram=24000).context, first.context)
        self.assertEqual(self.fit(ram=24000, context=524288).context, 524288)

    def test_each_streamed_session_needs_its_own_host_kv(self):
        self.meta['gguf_kv'].update({'qwen4exp.ssm.state_size':128, 'qwen4exp.ssm.time_step_rank':32,
                                    'qwen4exp.ssm.group_count':16, 'qwen4exp.ssm.conv_kernel':4})
        self.meta['dflash2'].update(layers=5, window=2048, kv_heads=2, head_dim=128)
        one = self.fit(context=262144)
        two = self.fit(context=262144, slots=2)
        self.assertEqual(two.host_mib - one.host_mib, 262144 * 10560 // MIB)
        self.assertGreater(two.load_mib, one.load_mib)
        with self.assertRaisesRegex(ValueError, 'RAM'):
            self.fit(context=262144, slots=2, ram=one.host_mib)
        self.assertLess(self.fit(slots=2).context, self.fit().context)
        for n in (0, 65):
            with self.assertRaisesRegex(ValueError, 'max-running'):
                self.fit(slots=n)

    def test_large_card_and_different_pack(self):
        for gib in (4, 6, 8, 10, 12, 16, 24):
            with self.subTest(gib=gib):
                p = self.fit(gib * 1024, gib * 1024 - 128, 48000)
                self.assertLessEqual(p.load_mib, gib * 1024 - 128)
                self.assertTrue(1024 <= p.context <= 1048576)
                self.assertTrue(p.kv_resident == 0 or STREAM_MIN <= p.kv_resident < p.context)
        self.meta['gguf_kv']['qwen4exp.context_length'] = 32768
        self.meta['gguf_kv']['qwen4exp.expert_count'] = 512
        p = self.fit(24576, 23000, 48000)
        self.assertEqual(p.context, 32768)
        self.assertEqual(p.profile_key, 'qwen4exp-40x512')
        self.assertGreater(p.reserve_mib, self.fit().reserve_mib)

    def test_draft_and_vision_follow_pack_and_explicit_zero(self):
        self.assertEqual(self.fit(q8_index=True).drafter, 'dflash2')
        self.assertEqual(self.fit(spec=0).drafter, '')
        self.assertFalse(self.fit(vision='off').vision)
        self.meta['tensors']['output.weight']['type'] = 'Q6_K'
        with self.assertRaisesRegex(ValueError, 'Q8_0'):
            self.fit(q8_index=True)
        del self.sizes['dflash2'], self.sizes['vision/mmproj']
        self.assertFalse(self.fit().vision)
        self.assertEqual(self.fit().spec, 0)
        with self.assertRaisesRegex(ValueError, 'vision'):
            self.fit(vision='on')
        with self.assertRaisesRegex(ValueError, 'drafter'):
            self.fit(spec=7)
        self.sizes.update({'mtp/dense': 50 * MIB, 'mtp/dense.index': 1024, 'mtp/experts': 400 * MIB})
        self.assertEqual(self.fit().drafter, 'mtp')
        self.sizes.pop('mtp/experts')
        self.assertFalse(self.fit().drafter)

    def test_peer_draft_and_split_stage_budgets(self):
        kwargs = dict(fractions=(.75, .25), device_free=(8192, 4000), context=8192)
        self.assertEqual(self.fit(mode='peer', **kwargs).drafter, 'dflash2')
        self.assertFalse(self.fit(mode='split', **kwargs).drafter)
        with self.assertRaisesRegex(ValueError, 'drafter'):
            self.fit(mode='split', spec=4, **kwargs)
        self.sizes.update({'mtp/dense': 50 * MIB, 'mtp/dense.index': 1024, 'mtp/experts': 400 * MIB})
        self.assertEqual(self.fit(mode='peer', **kwargs).drafter, 'mtp')
        split = self.fit(mode='split', **kwargs)
        self.assertEqual(split.drafter, 'mtp')
        self.assertGreater(split.device_mib[0], split.device_mib[1])
        with self.assertRaisesRegex(ValueError, 'CUDA1'):
            self.fit(mode='split', **{**kwargs, 'device_free': (8192, 1400)})

    def test_converted_pack_charges_runtime_weights_not_source_bytes(self):
        self.sizes.pop('hc8')
        with self.assertRaisesRegex(ValueError, 'VRAM'):
            self.fit(modern={'static_bytes': 9 * 1024 * MIB})
        with self.assertRaisesRegex(ValueError, 'hc8'):
            self.fit()

    def test_invalid_limits_and_pack_are_refused(self):
        for kwargs in ({'spec': 9}, {'spec': -1}, {'reserve_mib': 100}, {'kv_resident': -1}, {'context': 64}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.fit(**kwargs)
        self.meta['dflash2']['block'] = 0
        with self.assertRaisesRegex(ValueError, 'DFlash2'):
            self.fit()
        self.sizes.pop('experts.layout')
        with self.assertRaisesRegex(ValueError, 'experts.layout'):
            self.fit()
