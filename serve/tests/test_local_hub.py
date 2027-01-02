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
from tools import model_file as mf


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


def pack(sections, plan):
    layout = mf.PartPlan({k: (len(v), hashlib.sha256(v).digest()) for k, v in sections.items()}, plan)
    for part, names in enumerate(plan):
        data = bytearray(layout.sizes[part])
        data[:mf.HEADER_BYTES] = layout.header(part)
        for name in names:
            off = layout.where[name][1]
            data[off:off + len(sections[name])] = sections[name]
        yield bytes(data)


def companion(name='base.basalt'):
    base, = pack({'gguf': b'ATX-weight'}, [['gguf']])
    row = dict(path=name, part=2, file_bytes=len(base), header_sha256=hashlib.sha256(base[:mf.HEADER_BYTES]).hexdigest())
    sections = dict(meta=b'{}', dflash=b'draft', parts=json.dumps(dict(version=1, parts=[row])).encode())
    side, = pack(sections, [list(sections)])
    data = bytearray(side)
    data[8], data[12], data[24], data[28], data[48] = 3, 4, 1, 2, 1
    raw, off, size, digest, _, reserved = mf.ENTRY.unpack_from(base, mf.HEADER.size)
    mf.ENTRY.pack_into(data, mf.HEADER.size + 3 * mf.ENTRY.size, raw, off, size, digest, 2, reserved)
    return bytes(data), base


class Hub(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())) / 'Новые модели'
        self.event = threading.Event()
        self.single, = pack({'meta': b'{}'}, [['meta']])
        self.files = {'f.basalt': self.single}
        self.previews = []
        self.sha = 'a' * 40
        self.requests = []
        self.enterContext(patch.object(hub, '_open', self.fetch))

    def fetch(self, url, offset=0, end=None):
        if '/api/models/' in url:
            return Response(metadata(self.files, self.sha))
        name = url.split('/resolve/' + self.sha + '/')[1]
        if end is not None:
            self.previews.append((name, offset, end))
            response = Response(self.files[name][offset:end + 1])
            response.status = 206
            response.headers = {'Content-Range': f'bytes {offset}-{end}/{len(self.files[name])}'}
            return response
        self.requests.append((name, offset))
        return Response(self.files[name], offset)

    def download(self, info, progress=lambda done, total: None):
        return hub.download(info, self.root, progress, self.event)

    def assert_problem(self, code, fn, *args):
        with self.assertRaises(Problem) as caught:
            fn(*args)
        self.assertEqual(caught.exception.code, code)

    def multipart(self):
        first, second = 'q/m-01.basalt', 'q/m-02.basalt'
        a, b = pack({'meta': b'{}', 'gguf': b'weights'}, [['meta'], ['gguf']])
        self.files = {first: a, second: b, 'q/m-03.basalt': b'unrelated', 'm-02.basalt': b'wrong folder'}
        return first, second

    def test_multipart_cancel_second_part_resume_and_revalidate(self):
        first, second = self.multipart()
        info = hub.describe('o/r', 'branch', first)
        self.assertEqual(self.previews, [(first, 0, mf.HEADER_BYTES - 1)])
        self.assertEqual([f['name'] for f in info['files']], [first, second])
        self.assertEqual(info['size'], len(self.files[first]) + len(self.files[second]))
        def cancel_second(done, total):
            self.assertEqual(total, info['size'])
            if done > len(self.files[first]):
                self.event.set()
        self.assert_problem('cancelled', self.download, info, cancel_second)
        self.assertFalse(any(not p.name.startswith('.') for p in self.root.iterdir()))
        self.event.clear()
        path = self.download(info)
        self.assertEqual(self.requests, [(first, 0), (second, 0), (second, hub._CHUNK)])
        self.assertEqual({p.name for p in path.parent.iterdir()}, {'m-01.basalt', 'm-02.basalt'})
        self.assertEqual(mf.ModelFile(str(path)).read('gguf'), b'weights')
        path.with_name('m-02.basalt').unlink()
        self.assert_problem('integrity_error', self.download, info)

    def test_multipart_missing_misnamed_or_inconsistent_metadata(self):
        first, second = self.multipart()
        self.assert_problem('invalid_artifact', hub.describe, 'o/r', 'main', second)
        self.files['q/wrong.basalt'] = self.files[first]
        self.assert_problem('invalid_artifact', hub.describe, 'o/r', 'main', 'q/wrong.basalt')
        self.files[second] = self.files[second][:-1]
        self.assert_problem('integrity_error', hub.describe, 'o/r', 'main', first)
        del self.files[second]
        self.assert_problem('missing_shard', hub.describe, 'o/r', 'main', first)
        self.assertEqual(self.requests, [])

    def test_multipart_pinned_but_corrupt_part_never_published(self):
        first, second = self.multipart()
        valid = self.files[second]
        for pos in (32, mf.HEADER.size, -1):  # foreign pack, conflicting local table, wrong section bytes
            with self.subTest(pos=pos):
                self.sha = hashlib.sha256(str(pos).encode()).hexdigest()[:40]
                data = bytearray(valid)
                data[pos] ^= 1
                self.files[second] = bytes(data)
                self.assert_problem('integrity_error', self.download, hub.describe('o/r', self.sha, first))
                self.assertFalse(any(not p.name.startswith('.') for p in self.root.iterdir()))

    def test_malformed_basalt_header_and_metadata_range(self):
        first, _ = self.multipart()
        valid = self.files[first]
        for offset in (0, 12, 25, 32, mf.HEADER.size + 80):  # magic, count, parts, pack id, section digest
            with self.subTest(offset=offset):
                data = bytearray(valid)
                data[offset] ^= 0xff
                self.files[first] = bytes(data)
                self.assert_problem('invalid_artifact', hub.describe, 'o/r', 'main', first)
        self.files[first] = valid
        def wrong_range(url, offset=0, end=None):
            if end is not None:
                return Response(valid)
            return self.fetch(url, offset, end)
        with patch.object(hub, '_open', side_effect=wrong_range):
            self.assert_problem('integrity_error', hub.describe, 'o/r', 'main', first)
        self.assertEqual(self.requests, [])

    def test_preview_must_match_verified_first_file_before_fetching_siblings(self):
        first, second = self.multipart()
        real = self.files[first]
        preview = bytearray(real)
        preview[mf.HEADER_BYTES - 1] ^= 1
        def swapped(url, offset=0, end=None):
            if end is not None:
                self.files[first] = preview
            try:
                return self.fetch(url, offset, end)
            finally:
                self.files[first] = real
        with patch.object(hub, '_open', side_effect=swapped):
            info = hub.describe('o/r', 'main', first)
        self.assert_problem('integrity_error', self.download, info)
        self.assertEqual(self.requests, [(first, 0)])
        self.assertEqual(self.download(hub.describe('o/r', 'main', first)).with_name('m-02.basalt').read_bytes(),
                         self.files[second])

    def test_companion_binds_sibling_and_verifies_actual_gguf(self):
        side, base = companion()
        first, second = 'q/draft.basalt', 'q/base.basalt'
        self.files = {first: side, second: base, 'base.basalt': b'wrong folder'}
        info = hub.describe('o/r', 'main', first)
        self.assertEqual(self.previews, [(first, 0, mf.HEADER_BYTES - 1), (first, 3 * mf.SECTION_ALIGN, len(side) - 1)])
        self.assertEqual(info['size'], len(side) + len(base))
        path = self.download(info)
        self.assertEqual(self.requests, [(first, 0), (second, 0)])
        self.assertEqual(mf.ModelFile(str(path)).read('gguf'), b'ATX-weight')
        corrupt = base[:-1] + bytes([base[-1] ^ 1])
        path.with_name('base.basalt').write_bytes(corrupt)
        with self.assertRaisesRegex(ValueError, 'invalid DFlash companion'):
            mf.ModelFile(str(path))
        self.sha = 'b' * 40
        self.files[second] = corrupt  # even the pinned Hub file hash now matches the damaged bytes
        self.assert_problem('integrity_error', self.download, hub.describe('o/r', 'main', first))
        self.assertEqual([p for p in self.root.iterdir() if not p.name.startswith('.')], [path.parent])

    def test_companion_invalid_manifest_wrong_base_and_escape(self):
        first = 'q/draft.basalt'
        for name in ('../base.basalt', 'dir/base.basalt', 'C:base.basalt', 'dir\\base.basalt', 'CON.basalt', 'DRAFT.basalt'):
            with self.subTest(name=name):
                self.files[first], self.files['q/' + name] = companion(name)
                self.assert_problem('invalid_artifact', hub.describe, 'o/r', 'main', first)
        side, base = companion()
        self.files = {first: side[:-1] + b'!'}
        self.assert_problem('invalid_artifact', hub.describe, 'o/r', 'main', first)
        self.files[first] = side
        self.assert_problem('missing_shard', hub.describe, 'o/r', 'main', first)
        self.files['q/base.basalt'] = base[:mf.HEADER_BYTES - 1] + b'x' + base[mf.HEADER_BYTES:]
        self.assert_problem('integrity_error', self.download, hub.describe('o/r', 'main', first))
        self.assertFalse(any(not p.name.startswith('.') for p in self.root.iterdir()))

    def test_reparse_point_and_linked_part_are_never_followed(self):
        first, _ = self.multipart()
        info = hub.describe('o/r', 'main', first)
        outside = self.root.parent / 'outside'
        outside.mkdir()
        if os.name == 'nt':
            import _winapi
            _winapi.CreateJunction(str(outside), str(self.root))
        else:
            self.root.symlink_to(outside, target_is_directory=True)
        self.assert_problem('invalid_artifact', self.download, info)
        self.assertEqual(list(outside.iterdir()), [])
        self.root = self.root.parent / 'clean'
        self.assert_problem('cancelled', self.download, info, lambda done, _: self.event.set() if done else None)
        self.event.clear()
        folder, = self.root.glob('.*.partial')
        target = outside / 'keep'
        target.write_bytes(b'unchanged')
        (folder / 'm-02.basalt').hardlink_to(target)
        self.assert_problem('invalid_artifact', self.download, info)
        self.assertEqual(target.read_bytes(), b'unchanged')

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
        damaged = self.single[:-1] + b'!'
        path.write_bytes(damaged)
        self.assert_problem('integrity_error', self.download, info)
        self.sha = 'b' * 40
        updated = self.download(hub.describe('o/r', 'main', 'f.basalt'))
        self.assertNotEqual(updated, path)
        self.assertEqual(path.read_bytes(), damaged)

    def test_ordered_range_resume_and_wrong_range(self):
        self.files = {'f.gguf': b'123456789'}
        info = hub.describe('o/r', 'main', 'f.gguf')
        def fetch(url, start, end):
            r = Response(self.files['f.gguf'][start:end + 1])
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
                self.assertEqual(self.download(info).read_bytes(), self.files['f.gguf'])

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
        self.files['f.basalt'] = self.single[:-1] + b'!'
        def check_busy(done, total):
            if not done:
                self.assert_problem('busy', self.download, info)
        self.assert_problem('integrity_error', self.download, info, check_busy)
        self.assertFalse(any(not p.name.startswith('.') for p in self.root.iterdir()))
        self.files['f.basalt'] = self.single
        self.assertEqual(self.download(info).read_bytes(), self.single)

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
