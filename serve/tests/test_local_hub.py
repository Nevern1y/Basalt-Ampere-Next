"""Hub trust boundaries and durable snapshot behavior; no network or optional runtimes."""
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request

from serve.local import Problem, hub


class Response(io.BytesIO):
    def __init__(self, data, start=0):
        super().__init__(data[start:])
        self.status = 206 if start else 200
        self.headers = {'Content-Range': f'bytes {start}-{len(data)-1}/{len(data)}'} if start else {}


def metadata(files, sha='a' * 40):
    rows = []
    for name, data in files.items():
        row = dict(rfilename=name, size=len(data))
        if name.endswith('.json'):
            row['blobId'] = hashlib.sha1(f'blob {len(data)}\0'.encode() + data, usedforsecurity=False).hexdigest()
        else:
            row['lfs'] = dict(size=len(data), sha256=hashlib.sha256(data).hexdigest())
        rows.append(row)
    return json.dumps(dict(sha=sha, siblings=rows, cardData={'license': 'mit'})).encode()


class Hub(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())) / 'Новые модели'
        self.event = threading.Event()
        self.files = {'f.basalt': b'123456789'}
        self.sha = 'a' * 40
        self.requests = []
        self.enterContext(patch.object(hub, '_open', self.fetch))

    def fetch(self, url, offset=0):
        if '/api/models/' in url:
            return Response(metadata(self.files, self.sha))
        name = url.split('/resolve/' + self.sha + '/')[1]
        self.requests.append((name, offset))
        return Response(self.files[name], offset)

    def download(self, info, progress=lambda done, total: None):
        return hub.download(info, self.root, progress, self.event)

    def assert_problem(self, code, fn, *args):
        with self.assertRaises(Problem) as caught:
            fn(*args)
        self.assertEqual(caught.exception.code, code)

    def test_explicit_split_selection_and_missing_part(self):
        one, two = ('q/part-%05d-of-00002.gguf' % i for i in (1, 2))
        self.files.update({one: b'1', two: b'22', 'q/model.py': b'unsafe'})
        menu = hub.describe('o/r', 'main')
        self.assertEqual(menu['choices'], ['f.basalt', one])
        self.assert_problem('invalid_artifact', self.download, menu)
        self.assert_problem('invalid_artifact', hub.describe, 'o/r', 'main', two)
        plan = hub.describe('o/r', menu['sha'], one)
        self.assertEqual(plan['size'], 3)
        path = self.download(plan)
        self.assertEqual(path.read_bytes(), b'1')
        self.assertEqual({p.name for p in path.parent.iterdir()}, {Path(one).name, Path(two).name})
        del self.files[two]
        self.assert_problem('missing_shard', hub.describe, 'o/r', 'main', one)

    def test_only_indexed_weights_and_sibling_tokenizer(self):
        index = 'v/model.safetensors.index.json'
        self.files = {'v/config.json': b'{}', 'v/tokenizer.json': b'{}', 'v/chat_template.jinja': b'chat',
                      'v/x.safetensors': b'x', 'v/y.safetensors': b'y', 'v/unrelated.safetensors': b'z',
                      'v/modeling.py': b'python', 'v/pytorch_model.bin': b'pickle', 'tokenizer.json': b'wrong',
                      index: json.dumps({'weight_map': {'a': 'x.safetensors', 'b': 'y.safetensors',
                                                        'c': 'x.safetensors'}}).encode()}
        plan = hub.describe('o/r', 'v1', index)
        self.assertEqual(self.requests, [(index, 0)])
        path = self.download(plan)
        self.assertEqual({p.name for p in path.iterdir()}, {'config.json', 'tokenizer.json', 'chat_template.jinja',
                         'model.safetensors.index.json', 'x.safetensors', 'y.safetensors'})
        self.assertEqual((path / 'tokenizer.json').read_bytes(), b'{}')
        for bad in ('../other.safetensors', 'model.py', 'C:escape.safetensors', 'aux.safetensors'):
            self.files[index] = json.dumps({'weight_map': {'a': bad}}).encode()
            self.assert_problem('invalid_artifact', hub.describe, 'o/r', 'main', index)

    def test_cancel_resume_and_verify_before_publish(self):
        info = hub.describe('o/r', 'main', 'f.basalt')
        with patch.object(hub, '_CHUNK', 3):
            self.assert_problem('cancelled', self.download, info, lambda done, total: self.event.set() if done else None)
        self.assertFalse(any(not p.name.startswith('.') for p in self.root.iterdir()))
        self.event.clear()
        with patch.object(hub, '_open', return_value=Response(self.files['f.basalt'], 2)):
            self.assert_problem('integrity_error', self.download, info)
        path = self.download(info)
        self.assertEqual(self.requests, [('f.basalt', 0), ('f.basalt', 3)])
        self.assertEqual(path.read_bytes(), self.files['f.basalt'])
        path.write_bytes(b'corrupted')
        self.assert_problem('integrity_error', self.download, info)
        self.sha = 'b' * 40
        updated = self.download(hub.describe('o/r', 'main', 'f.basalt'))
        self.assertNotEqual(updated, path)
        self.assertEqual(path.read_bytes(), b'corrupted')

    def test_ordered_range_resume_and_wrong_range(self):
        info = hub.describe('o/r', 'main', 'f.basalt')
        def fetch(url, start, end):
            r = Response(self.files['f.basalt'][start:end + 1])
            r.status = 206
            r.headers = {'Content-Range': f'bytes {start}-{end}/9'}
            return r
        with patch.object(hub, '_RANGE', 2), patch.object(hub, '_PREFETCH', 2):
            with patch.object(hub, '_open', side_effect=fetch):
                self.assert_problem('cancelled', self.download, info, lambda n, _: self.event.set() if n == 2 else None)
            self.event.clear()
            with patch.object(hub, '_open', return_value=Response(b'bad')):
                self.assert_problem('integrity_error', self.download, info)
            with patch.object(hub, '_open', side_effect=fetch):
                self.assertEqual(self.download(info).read_bytes(), self.files['f.basalt'])

    def test_short_range_reopens_only_missing_suffix(self):
        starts = []
        def fetch(url, start, end):
            starts.append(start)
            r = Response(b'abc' if start == 0 else b'def')
            r.status = 206
            r.headers = {'Content-Range': f'bytes {start}-{end}/6'}
            return r
        with patch.object(hub, '_open', side_effect=fetch), patch.object(self.event, 'wait'):
            self.assertEqual(b''.join(hub._ranges('unused', 0, 6, self.event)), b'abcdef')
        self.assertEqual(starts, [0, 3])

    def test_ranges_retries_transient_open_errors_and_stops_on_non_retryable(self):
        calls = []
        def flaky_open(url, start, end):
            calls.append(start)
            if len(calls) <= 2:
                raise hub._RetryableHubError('hub_error', 'Cannot reach the Hub; check network and TLS settings')
            r = Response(b'abcdef')
            r.status = 206
            r.headers = {'Content-Range': f'bytes {start}-{end}/6'}
            return r
        with patch.object(hub, '_open', side_effect=flaky_open), patch.object(self.event, 'wait'):
            self.assertEqual(b''.join(hub._ranges('unused', 0, 6, self.event)), b'abcdef')
        self.assertEqual(calls, [0, 0, 0])

        # Non-retryable error in _ranges fails immediately without retrying.
        n_calls = [0]
        def forbidden(url, start, end):
            n_calls[0] += 1
            raise Problem('hub_access', 'denied')
        with patch.object(hub, '_open', side_effect=forbidden):
            with self.assertRaises(Problem) as ctx:
                list(hub._ranges('unused', 0, 6, self.event))
            self.assertEqual(ctx.exception.code, 'hub_access')
        self.assertEqual(n_calls[0], 1)

        # Cancel during backoff aborts cleanly.
        def always_flaky(url, start, end):
            raise hub._RetryableHubError('hub_error', 'down')
        def wait_cancel(_secs):
            self.event.set()
            return True
        with patch.object(hub, '_open', side_effect=always_flaky), patch.object(self.event, 'wait', side_effect=wait_cancel):
            with self.assertRaises(Problem) as ctx:
                list(hub._ranges('unused', 0, 6, self.event))
            self.assertEqual(ctx.exception.code, 'cancelled')
        self.event.clear()

    def test_single_stream_retries_transient_drop(self):
        info = hub.describe('o/r', 'main', 'f.basalt')
        attempts = [0]
        class DropOnceResponse(Response):
            def read(self, count):
                if attempts[0] == 1:
                    raise OSError('reset mid-stream')
                return super().read(count)
        def fetch(url, offset=0):
            attempts[0] += 1
            if attempts[0] == 1:
                return DropOnceResponse(self.files['f.basalt'], offset)
            if attempts[0] == 2:
                raise hub._RetryableHubError('hub_error', 'transient')
            return Response(self.files['f.basalt'], offset)
        with patch.object(hub, '_open', side_effect=fetch), patch.object(self.event, 'wait'):
            path = self.download(info)
        self.assertEqual(path.read_bytes(), self.files['f.basalt'])
        self.assertEqual(attempts[0], 3)

    def test_lock_space_and_hash_failure(self):
        info = hub.describe('o/r', 'main', 'f.basalt')
        with patch.object(hub.shutil, 'disk_usage') as usage:
            usage.return_value.free = 8
            self.assert_problem('insufficient_disk', self.download, info)
        self.assertFalse(self.requests)
        self.files['f.basalt'] = b'corrupted'
        def check_busy(done, total):
            if not done:
                self.assert_problem('busy', self.download, info)
        self.assert_problem('integrity_error', self.download, info, check_busy)
        self.assertFalse(any(not p.name.startswith('.') for p in self.root.iterdir()))
        self.files['f.basalt'] = b'123456789'
        self.assertEqual(self.download(info).read_bytes(), b'123456789')

    def test_wrong_revision_and_paths(self):
        self.assert_problem('revision_mismatch', hub.describe, 'o/r', 'c' * 40)
        for arg in ('/f.basalt', 'C:\\f.basalt', 'a/../f.basalt', 'CON.gguf', 'a:stream.gguf', 'b./f.basalt'):
            self.assert_problem('invalid_artifact', hub.describe, 'o/r', 'main', arg)
        for repo, revision in [('other:80/r', 'main'), ('host/o/r', 'v1'), ('o/r', '../main'), ('o/r', 'main?q')]:
            self.assert_problem('invalid_artifact', hub.describe, repo, revision)


class Credentials(unittest.TestCase):
    def test_cdn_redirect_strips_auth_and_keeps_range(self):
        req = Request('https://huggingface.co/o/r', headers={'Range': 'bytes=123-'})
        req.add_unredirected_header('Authorization', 'Bearer private')
        follow = hub._Redirect().redirect_request
        cdn = follow(req, None, 302, '', {}, 'https://us.aws.cdn.hf.co/weights')
        self.assertFalse(cdn.has_header('Authorization'))
        self.assertEqual(cdn.get_header('Range'), 'bytes=123-')
        for target in ('http://huggingface.co/a', 'https://localhost/a', 'https://host@huggingface.co/file'):
            with self.assertRaises(Problem):
                follow(req, None, 302, '', {}, target)

    def test_open_classifies_transient_vs_non_retryable_errors(self):
        with patch.dict(os.environ, HF_HUB_OFFLINE='0'), patch.object(hub, 'build_opener') as op:
            op.return_value.open.side_effect = OSError('connection reset')
            with self.assertRaises(hub._RetryableHubError):
                hub._open('https://huggingface.co/test')
            op.return_value.open.side_effect = HTTPError('https://huggingface.co/test', 503, 'unavailable', {}, None)
            with self.assertRaises(hub._RetryableHubError):
                hub._open('https://huggingface.co/test')
            op.return_value.open.side_effect = HTTPError('https://huggingface.co/test', 429, 'rate limit', {}, None)
            with self.assertRaises(hub._RetryableHubError):
                hub._open('https://huggingface.co/test')
            op.return_value.open.side_effect = HTTPError('https://huggingface.co/test', 404, 'missing', {}, None)
            with self.assertRaises(Problem) as ctx:
                hub._open('https://huggingface.co/test')
            self.assertNotIsInstance(ctx.exception, hub._RetryableHubError)
            self.assertEqual(ctx.exception.code, 'hub_not_found')

    def test_gated_diagnostic_excludes_tokens_and_signed_urls(self):
        with patch.dict(os.environ, HF_TOKEN='hf_private', HF_HUB_OFFLINE='0'), patch.object(hub, 'build_opener') as op:
            op.return_value.open.side_effect = HTTPError('https://host/?signature=secret', 403, 'denied', {}, None)
            with self.assertRaises(Problem) as caught:
                hub.describe('o/r', 'main')
            self.assertEqual(caught.exception.code, 'hub_access')
            self.assertNotIn('hf_private', str(caught.exception))
            self.assertNotIn('secret', str(caught.exception))

    def test_ranges_backoff_exits_promptly_on_cancel(self):
        cancel = threading.Event()
        calls = 0

        def fail_open(url, start=0, end=None):
            nonlocal calls
            calls += 1
            cancel.set()
            raise hub._RetryableHubError('transient')

        with patch.object(hub, '_open', side_effect=fail_open):
            started = time.monotonic()
            with self.assertRaises(Problem) as caught:
                list(hub._ranges('https://huggingface.co/test', 0, hub._RANGE, cancel))
            self.assertEqual(caught.exception.code, 'cancelled')
            self.assertLess(time.monotonic() - started, 1.0)
            self.assertEqual(calls, 1)


if __name__ == '__main__':
    unittest.main()
