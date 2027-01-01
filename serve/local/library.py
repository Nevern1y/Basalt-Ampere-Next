"""Dashboard operations take opaque item IDs, never filesystem paths or executable names."""
from __future__ import annotations

import argparse
import hashlib
import os
import secrets
import threading

from serve.local import Problem, hub
from serve.local.catalog import RUNNERS, plan, variants
from serve.local.manager import Manager


class Library:
    def __init__(self, args, manager: Manager):
        self.args = args
        self.manager = manager
        self.items = {}
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.transfer = {}
        self.thread = None
        self.download = None
        self.prefix = secrets.token_bytes(16)
        for folder in args.library:
            if not folder.is_dir():
                raise Problem('invalid_artifact', '--library must name a directory')
            for item in variants(folder):
                self.add(item)
            for child in folder.iterdir():
                if not child.name.startswith('.') and not child.is_symlink() and not child.is_junction() and child.is_dir():
                    for item in variants(child):
                        self.add(item)

    def add(self, path):
        key = hashlib.blake2b(os.fsencode(path), key=self.prefix, digest_size=16).hexdigest()
        with self.lock:
            self.items[key] = path
        return key

    def status(self):
        from serve.config import SCENARIOS
        current = self.manager.status()
        with self.lock:
            items = [{'id': key, 'name': path.name} for key, path in self.items.items()]
            return dict(current, items=items, transfer=self.transfer, downloads=self.args.allow_downloads,
                        examples=hub.EXAMPLES, backends=['auto', *RUNNERS.values()], scenarios=SCENARIOS,
                        defaults={key: getattr(self.args, key, None) for key in ('alias', 'backend', 'scenario', 'gpu', 'gpu_mode',
                                  'gpu_share', 'max_context', 'max_running', 'spec', 'vision', 'kv', 'kv_resident', 'atx_activations', 'dense_prefill', 'dense_draft')})

    def _selection(self, data):
        key = data.get('id')
        if not isinstance(key, str) or key not in self.items:
            raise Problem('invalid_artifact', 'Select a model from the local library')
        path = self.items[key]
        if path.resolve() != path:
            raise Problem('invalid_artifact', 'Library entry changed; rescan the model directory')
        args = argparse.Namespace(**vars(self.args))
        for field in ('backend', 'alias', 'gpu', 'gpu_mode', 'gpu_share', 'scenario'):
            if field in data:
                value = data[field]
                if not isinstance(value, str) or len(value) > 256 or value.startswith('-') or not value.isprintable():
                    raise Problem('invalid_request', f'Invalid {field}')
                setattr(args, field, value or None)
        from serve.config import SCENARIOS
        if args.scenario not in SCENARIOS or args.gpu_mode not in (None, 'peer', 'split'):
            raise Problem('unsupported_feature', 'Unknown scenario or GPU mode')
        context = data.get('max_context', args.max_context)
        if type(context) is not int or not 0 <= context < 2**31:
            raise Problem('invalid_request', 'Context must be a nonnegative integer')
        args.max_context = context
        for field, low, high in (('max_running', 1, 64), ('spec', 0, 2**31 - 1), ('kv_resident', 0, 2**31 - 1)):
            if field in data:
                value = data[field]
                if value is not None and (type(value) is not int or not low <= value <= high):
                    raise Problem('invalid_request', f'Invalid {field}')
                setattr(args, field, value)
        for field, modes in (('kv', ('fp16', 'int8', 'fp8', 'nvfp4', 'rotated', 'rotated-lsa', 'fp16-lsa',
                                     'hybrid-kvarn4', 'hybrid-kvarn4-lsa', 'hybrid-kvarn3-qjl', 'hybrid-kvarn7v6')),
                             ('atx_activations', ('fp16', 'int8')), ('dense_prefill', ('fp16', 'int8')),
                             ('dense_draft', ('auto', 'lookup', 'dflash2'))):
            if field in data:
                value = data[field]
                if value is not None and value not in modes:
                    raise Problem('invalid_request', f'Invalid --{field.replace("_", "-")} mode')
                setattr(args, field, value)
        if 'vision' in data:
            if data['vision'] not in ('auto', 'on', 'off'):
                raise Problem('invalid_request', 'Invalid vision mode')
            args.vision = data['vision']
        try:
            return plan(path, args)
        except Problem as exc:
            if exc.code in ('insufficient_ram', 'insufficient_vram') and self.manager.status()['state'] == 'ready':
                raise Problem(exc.code, f'{exc} Unload the current model to reclaim its memory before checking again.',
                              details=exc.details) from exc
            raise

    def control(self, action, data):
        if action in ('plan', 'select'):
            item = self._selection(data)
            if action == 'select':
                if data.get('artifact_id') != item.facts['artifact_id']:
                    raise Problem('invalid_artifact', 'Check this artifact again before switching')
                self.manager.register(item)
            return item.facts
        if not self.args.allow_downloads:
            raise Problem('unsupported_feature', 'Start with --allow-downloads to enable the Hub in the dashboard')
        if action == 'describe':
            for name in ('repo', 'revision', 'artifact'):
                value = data.get(name, '')
                if not isinstance(value, str) or len(value) > 1024:
                    raise Problem('invalid_request', f'Invalid {name}')
            info = hub.describe(data.get('repo', ''), data.get('revision', ''), data.get('artifact') or None)
            with self.lock:
                self.download = info
            return info
        if action == 'cancel':
            self.cancel.set()
            return {'status': 'cancelling'}
        if action == 'download':
            with self.lock:
                info = self.download
                if not info or not info.get('artifact') or any(info[k] != data.get(k) for k in ('sha', 'repo', 'artifact')):
                    raise Problem('invalid_artifact', 'Check the exact artifact and commit first')
                if self.thread and self.thread.is_alive():
                    raise Problem('resource_busy', 'Another download is in progress')
                self.cancel.clear()
                self.transfer = {'status': 'downloading', 'bytes': 0, 'size': info['size']}
                self.thread = threading.Thread(target=self._transfer, args=(info,), name='local-download')
                self.thread.start()
                return self.transfer
        raise Problem('invalid_request', 'Unknown library operation')

    def _transfer(self, info):
        def progress(done, total):
            with self.lock:
                self.transfer = {'status': 'downloading', 'bytes': done, 'size': total}
        try:
            path = hub.download(info, self.args.download_dir, progress, self.cancel)
            result = {'status': 'complete', 'id': self.add(path)}
        except Problem as exc:
            result = {'status': 'cancelled' if exc.code == 'cancelled' else 'error', **exc.payload()}
        except OSError:
            result = {'status': 'error', 'error': {'message': 'Download failed; check free space and permissions'}}
        with self.lock:
            self.transfer = result

    def stop(self):
        self.cancel.set()
        if self.thread:
            self.thread.join()
