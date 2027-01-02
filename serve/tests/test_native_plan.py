"""Native admission, file identity and one-based ATX companion boundaries. No CUDA calls."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from launch import arguments
from serve.config import build_parser, parse_settings
from serve.local import Problem
from serve.local.basalt import MIB, command, describe, flags, placement, variant
from model_file import ENTRY, HEADER, HEADER_BYTES, ModelFile, ModelWriter


class NativePlan(unittest.TestCase):
    def test_split_order_and_reserve_not_charged_twice(self):
        args = arguments(['--gpu', '1,0', '--gpu-mode', 'split', '--vram-reserve-mib', '384'])
        cards = [dict(visible=i, name=f'Card {i}', token=f'GPU-{i}') for i in (1, 0)]
        memory = dict(context=32768, kv='int8', verdict='fits', experts={'total': 8},
                      host={'available': 4 * MIB, 'total': 2 * MIB},
                      cards=[dict(visible=i, used=3000 * MIB, reserve=384 * MIB, free=3384 * MIB) for i in (1, 0)])
        answer = dict(cards=cards, memory=memory, mode='split', spec=0)
        plan = placement(answer, args)
        self.assertEqual([g['uuid'] for g in plan['devices']], ['GPU-1', 'GPU-0'])
        self.assertEqual(plan['devices'][0]['load_mib'], 3000)
        memory['cards'].reverse()
        with self.assertRaisesRegex(Problem, 'order'):
            placement(answer, args)
        memory.update(verdict='no', why='KV floor underflow')
        with self.assertRaisesRegex(Problem, 'KV floor underflow'):
            placement(answer, args)

    def test_explicit_worker_precision_and_no_ui(self):
        for kv, placement_mode, reserve in [('compressed', '0', 384), ('zha', 'host', 256), ('k8v4', 'auto', 384)]:
            with self.subTest(profile=kv):
                args = arguments(['--model', 'base.basalt', '--alias', 'a', '--adapter', 'file.gguf,scale=0.5',
                                  '--no-ui', '--kv', kv, '--kv-resident', placement_mode, '--spec', '0',
                                  '--vram-reserve-mib', str(reserve)])
                words = command(Path(args.model), args, dict(flags=flags(args, 8192), vision=False), 8181)
                self.assertIn('--no-ui', words)
                server, _, _, engine = parse_settings(build_parser(), words[3:])
                self.assertTrue(server.no_ui)
                self.assertEqual(engine[engine.index('--kv') + 1], kv)
                self.assertEqual(engine[engine.index('--kv-resident') + 1], placement_mode)
                self.assertEqual(engine[engine.index('--spec') + 1], '0')
                for flag, wanted in [('--kv', kv), ('--kv-resident', placement_mode), ('--spec', '0'),
                                     ('--vram-reserve-mib', str(reserve))]:
                    self.assertEqual(words[words.index(flag) + 1], wanted)
                self.assertEqual(words[words.index('--adapter') + 1], str(Path('file.gguf').resolve()) + ',scale=0.5')
        self.assertNotIn('--kv', flags(arguments([]), 8192))

    def test_config_relative_adapter_and_command_line_precedence(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        config = root / 'demo.json'
        config.write_text(json.dumps(dict(version=2, engine={'kv': 'int8', 'kv-resident': 'auto'},
                                         models=[dict(model='base.basalt', alias='base', adapter={'file': 'control.gguf', 'scale': 0.25})])),
                          encoding='utf-8')
        args = arguments(['--config', str(config), '--kv', 'fp16'])
        self.assertEqual(args.kv, 'fp16')
        self.assertEqual(args.kv_resident, 'auto')
        self.assertEqual(args.adapter, [str(root / 'control.gguf') + ',scale=0.25'])

    def test_snapshot_relative_model_and_wrong_adapter_scope(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        snapshot = root / 'snapshot'
        snapshot.mkdir()
        blob = root / 'blob'
        cfg = snapshot / 'config.json'
        entry = dict(model='m.basalt', alias='base')
        blob.write_text(json.dumps(dict(version=2, models=[entry])), encoding='utf-8')
        try:
            cfg.symlink_to(blob)
        except OSError as exc:
            self.skipTest(f'symlink unavailable: {exc}')
        self.assertEqual(Path(arguments(['--config', str(cfg)]).model), snapshot / 'm.basalt')

    def test_shared_adapter_is_refused_and_hy4_float_is_available(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg = root / 'config.json'
        cfg.write_text(json.dumps(dict(version=2, engine={'adapter': 'wrong.gguf'},
                                       models=[dict(model='m.basalt', alias='base')])), encoding='utf-8')
        with self.assertRaises(SystemExit):
            arguments(['--config', str(cfg)])
        self.assertEqual(arguments(['--kv', 'f32']).kv, 'f32')

    def test_admission_reports_the_rejected_resource(self):
        for code in ('invalid_request', 'insufficient_pinned_ram', 'insufficient_vram'):
            memory = dict(verdict='no', why='rejected', refusal_code=code)
            with self.assertRaises(Problem) as caught:
                placement(dict(memory=memory), arguments([]))
            self.assertEqual(caught.exception.code, code)

    def test_unformatted_plan_errors_reach_the_client(self):
        from subprocess import CompletedProcess
        from unittest.mock import patch
        from serve.engine.vision import model_plan
        for result, detail in ((CompletedProcess([], 2, '', 'cudaErrorInsufficientDriver'), 'cudaErrorInsufficientDriver'),
                               (CompletedProcess([], 0xc0000135, '', ''), 'cublas64_13.dll'),
                               (OSError('bad binary'), 'bad binary')):
            with patch('serve.engine.vision.subprocess.run', side_effect=[result]), self.assertRaisesRegex(ValueError, detail):
                model_plan('basalt', 'path', None, [])

    def test_draft_variant_is_not_a_second_model_architecture(self):
        meta = {'hf_config': {'dfly_logit_correction_rank': 128}, 'dfly2': {'layers': 5}}
        self.assertEqual(variant('hy_v4_flash', meta, []), 'hy41flash + dfly21')
        del meta['dfly2']
        self.assertEqual(variant('hy4flash', meta, []), 'hy41flash')

    def test_muse_companion_rejects_escape_and_replaced_base(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        base, side = root / 'base.basalt', root / 'draft.basalt'
        writer = ModelWriter(str(base))
        writer.add_bytes('gguf', b'ATX-weight')
        writer.close()
        ref = ModelFile(str(base))
        with base.open('rb') as source:
            digest = hashlib.sha256(source.read(HEADER_BYTES)).hexdigest()

        def write(name):
            row = dict(path=name, part=2, file_bytes=base.stat().st_size, header_sha256=digest)
            meta = dict(arch='museglimmer', gguf_kv={'general.architecture': 'museglimmer'},
                        tensors={'output.weight': {'type_id': 157}, 'dflash.fc.0.weight': {'bytes': 23}})
            w = ModelWriter(str(side))
            w.add_bytes('meta', json.dumps(meta).encode())
            w.add_bytes('dflash', bytes(23))
            w.add_bytes('parts', json.dumps(dict(version=1, parts=[row])).encode())
            w.close()
            with side.open('r+b') as f:
                head = bytearray(f.read(HEADER_BYTES))
                head[8], head[12], head[24], head[28], head[48] = 3, 4, 1, 2, 1
                ENTRY.pack_into(head, HEADER.size + 3 * ENTRY.size, b'gguf', *ref.sections['gguf'], 2, bytes(15))
                f.seek(0)
                f.write(head)

        write('../base.basalt')
        with self.assertRaisesRegex(ValueError, 'invalid DFlash companion'):
            ModelFile(str(side))
        write(base.name)
        self.assertEqual(ModelFile(str(side)).read('gguf'), b'ATX-weight')
        facts = describe(side)
        self.assertEqual((facts['format'], facts['shards'], facts['draft_bytes']), ('ATX Compact', 2, 23))
        with base.open('r+b') as f:
            f.seek(HEADER_BYTES - 1)
            f.write(b'x')
        with self.assertRaisesRegex(ValueError, 'invalid DFlash companion'):
            ModelFile(str(side))
