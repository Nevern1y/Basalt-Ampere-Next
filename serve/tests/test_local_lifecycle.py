"""Loopback acceptance on installed weights. Set BASALT_TEST_GGUF and BASALT_TEST_SAFE for the integration cases."""
import http.client
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest

from serve.local import Problem
from serve.local.catalog import identify, select
from serve.local.gateway import Server
from serve.local.library import Library
from serve.local.manager import Manager, lease


class Catalog(unittest.TestCase):
    def test_explicit_variant_and_no_format_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp).resolve()
            a, b = d / 'a.gguf', d / 'b.gguf'
            a.write_bytes(b'BASALTMF')
            b.write_bytes(b'GG')
            with self.assertRaisesRegex(Problem, 'Choose'):
                select(d)
            self.assertEqual(identify(select(d, a.name)), 'basalt')
            for name in ('..', '../a.gguf', str(a)):
                with self.assertRaises(Problem):
                    select(d, name)
            with self.assertRaisesRegex(Problem, 'truncated'):
                identify(b)

    def test_only_matching_resource_is_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with lease(root, 'selected'), lease(root, 'unrelated'):
                with self.assertRaisesRegex(Problem, 'in use'):
                    with lease(root, 'selected'):
                        self.fail('double admission')
            with lease(root, 'selected'), self.assertRaises(Problem) as caught:
                with lease(root, 'selected'):
                    self.fail('concurrent writer after re-acquire')
            self.assertEqual(caught.exception.code, 'resource_busy')


class Loopback(unittest.TestCase):
    def setUp(self):
        from launch import arguments
        import sys
        from unittest.mock import patch
        with patch.object(sys, 'argv', ['launch.py', '--gpu', 'cpu', '--alias', 'shared', '--max-context', '512']):
            self.options = arguments()
        self.options.state = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'Изоляция и кэш'
        if components := os.getenv('BASALT_TEST_COMPONENTS'):
            self.options.components = Path(components).resolve()
        self.manager = Manager()
        self.addCleanup(self.manager.close)
        self.library = Library(self.options, self.manager)
        self.server = self.enterContext(Server(0, self.library))
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.shutdown)

    def _open(self, path, data, headers=None):
        c = http.client.HTTPConnection('127.0.0.1', self.server.server_port, timeout=150)
        h = {'X-Basalt-Library': '1', 'Content-Type': 'application/json', **(headers or {})}
        c.request('GET' if data is None else 'POST', path, json.dumps(data) if data is not None else None, h)
        r = c.getresponse()
        c.close()
        return r

    def send(self, path, data=None, *, headers=None, status=200) -> dict:
        with self._open(path, data, headers) as r:
            value = json.loads(r.read())
            self.assertEqual(r.status, status, value.get('error'))
            return value

    def test_no_ui_still_exposes_model_listing_but_not_controls(self):
        self.options.no_ui = True
        for path in ('/', '/library', '/web/library.js', '/api/library/status', '/native', '/api/config'):
            with self._open(path, None) as response:
                self.assertEqual(response.status, 404)
        self.assertEqual(self.send('/v1/models')['data'], [])

    def test_controls_are_loopback_only_and_confined(self):
        path = '/api/library/status'
        for headers in ({'Origin': 'http://example.org'}, {'Host': 'example.org'}, {'X-Forwarded-For': '127.0.0.1'},
                        {'X-Basalt-Library': '0'}, {'Origin': 'null'}, {'Sec-Fetch-Site': 'cross-site'}):
            self.assertEqual(self.send(path, headers=headers, status=403)['error']['code'], 'forbidden')
        for payload in ({'id': '/etc/passwd'}, {'path': 'secret'}, {'id': '../launch.py'}):
            self.assertEqual(self.send('/api/library/plan', payload, status=400)['error']['code'], 'invalid_artifact')
        self.assertEqual(self.send('/api/library/describe', {'repo': 'owner/model'}, status=400)['error']['code'], 'unsupported_feature')
        entry = {'id': self.library.add(self.options.state)}
        for field, value in (('max_running', True), ('max_running', 65), ('spec', -1), ('spec', '0'), ('vision', 'yes'),
                             ('kv', 'q8'), ('kv', True), ('kv_resident', 'nvfp4'), ('kv_resident', ['int8'])):
            reply = self.send('/api/library/plan', {**entry, field: value}, status=400)
            self.assertEqual(reply['error']['code'], 'invalid_request')
        self.assertEqual(self.send('/v1/models')['data'], [])
        with self.assertRaises(OSError):
            with Server(self.server.server_port, self.library):
                self.fail('port was not exclusive')

    def test_picker_can_clear_muse_precision_when_changing_backend(self):
        # A model-specific launcher override must not follow a picker change to a different backend.
        self.options.kv, self.options.kv_resident = 'int8', 'host'
        folder = self.options.state.resolve()
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / 'test.gguf'
        path.write_bytes(b'GGUF' + bytes(64))
        item = dict(id=self.library.add(path))
        for field in ('kv', 'kv_resident'):
            data = {**item, field: None}
            error = self.send('/api/library/plan', data, status=400)['error']
            self.assertEqual(error['code'], 'unsupported_feature')
            other = 'kv' if field == 'kv_resident' else 'kv-resident'
            self.assertEqual([word for word in error['message'].replace(',', '').split() if word.startswith('--')], ['--' + other])
        defaults = self.send('/api/library/status')['defaults']
        self.assertEqual((defaults['kv'], defaults['kv_resident']), ('int8', 'host'))

    def choose(self, path, backend):
        entry = {'id': self.library.add(path)}
        facts = self.send('/api/library/plan', entry)
        self.assertEqual(facts['backend'], backend)
        self.assertEqual(self.send('/api/library/select', {**entry, 'artifact_id': 'stale'}, status=400)['error']['code'], 'invalid_artifact')
        self.send('/api/library/select', {**entry, 'artifact_id': facts['artifact_id']})
        self.assertFalse(self.send('/health')['loaded'])
        self.assertFalse(self.send('/health')['generated'])
        self.assertEqual(self.send('/v1/models')['data'][0]['id'], 'shared')
        status = self.send('/v1/status')
        self.assertIsNone(status['actual'])
        self.assertEqual(status['requested'], facts['requested'])
        self.assertEqual(status['launch_plan']['context'], facts['context'])
        self.assertEqual(status['launch_plan']['slots'], facts['slots'])
        return facts

    def test_gateway_preserves_requested_over_native_status(self):
        from serve.local.catalog import Selection
        from unittest.mock import MagicMock
        facts = dict(backend='basalt', alias='demo', context=4096, slots=1, kv='int8', spec=0, drafter='',
                     vision=False, gpu_mode='single', devices=[], features=['completion'],
                     requested=dict(context=None, slots=None, spec=None, kv_resident=None, vision='auto',
                                    gpu=None, gpu_mode=None, gpu_share=None))
        sel = Selection(self.options.state, self.options, facts)
        worker = MagicMock()
        worker.selection = sel
        worker.alive.return_value = True
        worker.actual_at_load = {'context': 4096, 'slots': 1, 'kv': 'int8', 'spec': 0, 'drafter': None, 'vision': False}
        worker.fetch.return_value = (200, {
            'requested': {'context': 4096, 'slots': 1},
            'launch_plan': {'context': 4096, 'slots': 1, 'kv': 'int8', 'spec': 0, 'drafter': None, 'vision': False},
            'actual': worker.actual_at_load,
        })
        self.manager.selected = sel
        self.manager.worker = worker
        self.manager.state = 'ready'
        status = self.send('/v1/status')
        self.assertIsNone(status['requested']['context'])
        self.assertIsNone(status['requested']['slots'])
        self.assertEqual(status['launch_plan']['kv'], 'int8')
        self.assertEqual(status['actual']['slots'], 1)
        self.manager.state = 'registered'
        self.assertIsNone(self.send('/v1/status')['actual'])

    @unittest.skipUnless(os.getenv('BASALT_TEST_GGUF') and os.getenv('BASALT_TEST_SAFE'), 'requires installed GGUF and Safetensors')
    def test_switch_same_alias_cancel_and_reload(self):
        import psutil
        gguf, safe = (Path(os.environ[k]).resolve() for k in ('BASALT_TEST_GGUF', 'BASALT_TEST_SAFE'))
        request = {'model': 'shared', 'prompt': 'The capital of France is', 'max_tokens': 14, 'temperature': 0}
        path = '/v1/completions'
        evidence = []
        for file, backend in ((gguf, 'llama'), (safe, 'transformers'), (gguf, 'llama')):
            facts = self.choose(file, backend)
            invalid = self.send('/v1/chat/completions', {'stream': True, 'tools': [{}]}, status=400)
            self.assertEqual(invalid['error']['code'], 'unsupported_feature')
            self.assertFalse(self.send('/health')['loaded'])
            self.send(path, dict(request, model='other'), status=404)
            response = self.send(path, request)
            self.assertGreater(response['usage']['completion_tokens'], 0)
            self.assertEqual(response['model'], 'shared')
            self.assertTrue(self.send('/health')['generated'])
            evidence.append((facts['artifact_id'], response['choices'][0]['text']))
            data = dict(request, prompt='This is a book about science. Chapter 1:', max_tokens=480, stream=True)
            with self._open(path, data) as stream:
                self.assertEqual(stream.status, 200)
                self.assertEqual(stream.headers.get_content_type(), 'text/event-stream')
                self.assertTrue(stream.readline().startswith(b'data:'))
                self.assertEqual(self.send('/v1/unload', {}, status=409)['error']['code'], 'resource_busy')
            deadline = time.monotonic() + 15
            while self.send('/api/library/status')['active']:
                self.assertLess(time.monotonic(), deadline)
                time.sleep(.05)
            self.assertGreater(self.send(path, request)['usage']['completion_tokens'], 0)
            worker = self.manager.worker
            assert worker and worker.process
            proc = psutil.Process(worker.process.pid)
            tree = [proc, *proc.children(recursive=True)]
            if backend == 'transformers':
                self.assertFalse(self.send('/v1/unload', {})['loaded'])
                self.assertFalse(psutil.wait_procs(tree, timeout=2)[1])
                self.assertTrue(self.send('/v1/load', {})['loaded'])
        self.assertEqual(evidence[0], evidence[2])
        self.assertNotEqual(evidence[0][0], evidence[1][0])
        self.assertFalse(self.send('/v1/unload', {})['loaded'])
        self.assertFalse(psutil.wait_procs(tree, timeout=2)[1])


class NativeLoad(unittest.TestCase):
    def test_worker_cannot_silently_drop_context(self):
        from unittest.mock import Mock
        item = Mock(backend='basalt', facts=dict(context=4096, devices=[]))
        item.refresh.return_value = item
        worker = Mock()
        worker.fetch.return_value = (200, dict(loaded=True, context={'native': 2048}))
        manager = Manager()
        self.addCleanup(manager.close)
        manager.worker_type = Mock(return_value=worker)
        with self.assertRaisesRegex(Problem, 'planned context'):
            manager.register(item, load=True)
        self.assertIsNone(manager.status()['actual_at_load'])
        worker.close.assert_called_once()


    def test_reported_slots_and_vision_are_checked_not_inferred(self):
        from unittest.mock import Mock
        for slots, vision, error in ((1, True, 'slots'), (2, False, 'vision'), (2, True, None)):
            with self.subTest(slots=slots, vision=vision):
                item = Mock(backend='basalt', facts=dict(context=4096, devices=[], slots=2, vision=True, kv='int8'))
                item.refresh.return_value = item
                worker = Mock()
                worker.fetch.return_value = (200, dict(loaded=True, context={'native': 4096},
                                                        concurrency={'serving': slots}, vision={'enabled': vision}))
                manager = Manager()
                self.addCleanup(manager.close)
                manager.worker_type = Mock(return_value=worker)
                if error:
                    with self.assertRaisesRegex(Problem, error):
                        manager.register(item, load=True)
                    worker.close.assert_called_once()
                else:
                    manager.register(item, load=True)
                    self.assertEqual(manager.status()['actual_at_load'], dict(context=4096, slots=2, vision=True))


class ManagerIdleLock(unittest.TestCase):
    def test_unload_if_idle_for_rechecks_last_used(self):
        mgr = Manager()
        mgr.state = 'ready'
        mgr.last_used = time.monotonic() - 10
        self.assertFalse(mgr.unload(if_idle_for=300))
        self.assertEqual(mgr.state, 'ready')

        called = threading.Event()
        mgr.last_used = time.monotonic() - 400
        mgr._stop = lambda: called.set()
        mgr._check = lambda alias: None
        self.assertTrue(mgr.unload(if_idle_for=300))
        self.assertTrue(called.is_set())
        self.assertEqual(mgr.state, 'registered')


if __name__ == '__main__':
    unittest.main()
