"""Bounded Hub discovery and explicit, immutable local snapshots. No Hub SDK or executable repo code."""
from __future__ import annotations

import errno
import hashlib
import http.client
import json
import os
import re
import shutil
import stat
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from serve.local import Problem
from serve.local.catalog import RUNNERS
from tools.model_file import HEADER_BYTES, ModelFile, ModelHeader

EXAMPLES = [
    dict(repo='EleutherAI/pythia-14m', revision='cf967c0a9a04383db6f7b1108d86b2962634b4ac',
         artifact='model.safetensors'),
    dict(repo='bartowski/SmolLM2-135M-Instruct-GGUF', revision='09816acd5d99df7be770d85ea30822623dab342c',
         artifact='SmolLM2-135M-Instruct-Q4_K_M.gguf'),
    dict(repo='mistralai/Mistral-7B-Instruct-v0.3', revision='c170c708c41dac9275d15a8fff4eca08d52bab71',
         artifact='model.safetensors.index.json'),
]

_HOST = 'https://huggingface.co'
_MAX_JSON = 8 << 20
_CHUNK = 1 << 20
_RANGE = 16 << 20
_PREFETCH = 8
_RANGE_ATTEMPTS = 6
_STREAM_ATTEMPTS = 5
_META_ATTEMPTS = 3
_RETRYABLE_HTTP = frozenset((408, 429, 500, 502, 503, 504))
_SHA = re.compile('[a-f0-9]{40}')


class _RetryableHubError(Problem):
    """Transient Hub connection or HTTP error eligible for retry with backoff."""
_SPLIT = re.compile(r'-(\d{5})-of-(\d{5})\.(gguf|safetensors)$', re.I)
_INDEX = '.safetensors.index.json'
_REQUIRED = ('config.json', 'tokenizer.json')
_OPTIONAL = ('tokenizer_config.json', 'special_tokens_map.json', 'generation_config.json',
             'chat_template.jinja', 'added_tokens.json')


def _invalid(message):
    return Problem('invalid_artifact', message)


def _safe(name):
    return (isinstance(name, str) and 0 < len(name) <= 512 and
            all(re.fullmatch(r'[\w(][\w .()+@-]*', part) and not part.endswith((' ', '.'))
                and len(part.encode()) <= 255 and not PureWindowsPath(part).is_reserved()
                for part in name.split('/')))


class _Redirect(HTTPRedirectHandler):
    # Follow only HTTPS Hub and signed Hub CDN redirects. Never forward a bearer to the CDN.
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urlsplit(newurl)
        if url.scheme != 'https' or not re.fullmatch(
                r'huggingface\.co|cdn-lfs\.huggingface\.co|cdn-lfs(?:-[a-z0-9-]+)?\.hf\.co|'
                r'(?:[a-z0-9-]+\.)+(?:cdn|xethub)\.hf\.co', url.netloc):
            raise Problem('hub_error', 'Refused unexpected Hub redirect')
        result = super().redirect_request(req, fp, code, msg, headers, newurl)
        if result is not None and url.netloc == 'huggingface.co' and req.has_header('Authorization'):
            result.add_unredirected_header('Authorization', req.get_header('Authorization'))
        return result


def _open(url, offset=0, end=None):
    if os.getenv('HF_HUB_OFFLINE', '').lower() in ('1', 'true', 'yes', 'on'):
        raise Problem('offline', 'HF_HUB_OFFLINE is set; select a local model')
    req = Request(url, headers={'Accept-Encoding': 'identity'})
    token = os.getenv('HF_TOKEN', '').strip()
    if token:
        if not re.fullmatch('[A-Za-z0-9_-]+', token):
            raise Problem('hub_error', 'Invalid HF_TOKEN format')
        req.add_unredirected_header('Authorization', 'Bearer ' + token)
    if offset or end is not None:
        req.add_header('Range', f'bytes={offset}-{end if end is not None else ""}')
    try:
        return build_opener(_Redirect()).open(req, timeout=20)
    except HTTPError as exc:
        exc.close()
        if exc.code in (401, 403):
            raise Problem('hub_access', 'Repository unavailable or restricted; check the name, accept any '
                          'gated license on Hugging Face and set HF_TOKEN with read access') from None
        if exc.code == 404:
            raise Problem('hub_not_found', 'Check Hub repository, revision and selected files') from None
        if exc.code in _RETRYABLE_HTTP:
            raise _RetryableHubError('hub_error', f'Hub HTTP {exc.code}; retry with the same commit') from None
        raise Problem('hub_error', f'Hub HTTP {exc.code}; retry with the same commit') from None
    except Problem:
        raise
    except (OSError, http.client.HTTPException):
        raise _RetryableHubError('hub_error', 'Cannot reach the Hub; check network and TLS settings') from None
    except ValueError:
        raise Problem('hub_error', 'Cannot reach the Hub; check network and TLS settings') from None


def _read(response, count):
    try:
        return response.read(count)
    except (OSError, http.client.HTTPException):
        raise _RetryableHubError('hub_error', 'Hub transfer interrupted; retry with the same commit') from None


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise _invalid('Duplicate Hub metadata or index key')
        result[key] = value
    return result


def _digest(file):
    if 'sha256' in file:
        return hashlib.sha256()
    # Non-LFS files are addressed by Git blob ID, not a digest of the raw bytes alone.
    return hashlib.sha1(f"blob {file['size']}\0".encode(), usedforsecurity=False)


def _matches(file, digest):
    return digest.hexdigest() == file.get('sha256', file.get('blob_id'))


def _url(info, file):
    return f"{_HOST}/{info['repo']}/resolve/{info['sha']}/{quote(file['name'])}"


def _metadata(url, file=None):
    import time
    if file and file['size'] > _MAX_JSON:
        raise _invalid('Index exceeds the Hub metadata limit')
    for attempt in range(_META_ATTEMPTS):
        try:
            with _open(url) as response:
                data = _read(response, _MAX_JSON + 1)
            break
        except _RetryableHubError:
            if attempt + 1 >= _META_ATTEMPTS:
                raise
            time.sleep(0.5 * (attempt + 1))
    if len(data) > _MAX_JSON:
        raise _invalid('Hub metadata exceeds 8 MiB')
    if file:
        digest = _digest(file)
        digest.update(data)
        if len(data) != file['size'] or not _matches(file, digest):
            raise Problem('integrity_error', 'Hub index does not match pinned metadata')
    try:
        result = json.loads(data, object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        raise _invalid('Malformed Hub metadata or index') from None
    if not isinstance(result, dict):
        raise _invalid('Expected Hub metadata or index object')
    return result


def _file(entries, name):
    if not _safe(name):
        raise _invalid('Unsafe Hub file name')
    if name not in entries:
        raise Problem('missing_shard', f'Missing required file: {name}')
    row = entries[name]
    size = row.get('size')
    if type(size) is not int or not 0 <= size < 1 << 63:
        raise _invalid('Missing or invalid Hub file size')
    lfs = row.get('lfs')
    if lfs is not None:
        if (not isinstance(lfs, dict) or lfs.get('size') != size or not isinstance(lfs.get('sha256'), str)
                or not re.fullmatch('[a-f0-9]{64}', lfs['sha256'])):
            raise _invalid('Inconsistent Hub LFS metadata')
        return dict(name=name, size=size, sha256=lfs['sha256'])
    if not isinstance(row.get('blobId'), str) or not _SHA.fullmatch(row['blobId']):
        raise _invalid('Missing Hub Git blob ID')
    return dict(name=name, size=size, blob_id=row['blobId'])


def _choice(name):
    if not (name.lower().endswith(('.basalt', '.gguf', '.safetensors')) or name.endswith(_INDEX)) or not _safe(name):
        return False
    match = _SPLIT.search(name)
    return not match or (match[3].lower() == 'gguf' and int(match[1]) == 1)


def _basalt_files(info, entries, prefix):
    first = _file(entries, info['artifact'])
    if first['size'] < HEADER_BYTES:
        raise _invalid('Truncated Basalt header')

    def read(start, count):
        end = start + count - 1
        with _open(_url(info, first), start, end) as response:
            if response.status != 206 or response.headers.get('Content-Range') != f"bytes {start}-{end}/{first['size']}":
                raise Problem('integrity_error', 'Unexpected Basalt metadata range')
            data = _read(response, count + 1)
        if len(data) != count:
            raise Problem('integrity_error', 'Unexpected Basalt metadata size')
        return data

    # The preview never fetches tensor data. Bind it to the hash-checked first file before fetching siblings.
    head = read(0, HEADER_BYTES)
    try:
        header = ModelHeader(first['name'].rsplit('/', 1)[-1], head, first['size'], read)
        header.check_layout()
    except Problem:
        raise
    except (ValueError, RecursionError):
        raise _invalid('Invalid Basalt header or companion manifest; select the first part') from None
    info['header_sha256'] = hashlib.sha256(head).hexdigest()
    files = [first] + [_file(entries, prefix + name) for name in header.parts[1:]]
    if any(file['size'] != size for file, size in zip(files, header.part_bytes)):
        raise Problem('integrity_error', 'Basalt part size differs from pinned Hub metadata')
    return files


def _files(info, entries):
    artifact = info['artifact']
    prefix = artifact.rpartition('/')[0]
    prefix = prefix + '/' if prefix else ''
    if info['format'] == 'basalt':
        return _basalt_files(info, entries, prefix)
    names = [artifact]
    if match := _SPLIT.search(artifact):
        count = int(match[2])
        if not 1 <= count <= len(entries):
            raise Problem('missing_shard', 'Incomplete GGUF shard set')
        names.extend(artifact[:match.start(1)] + f'{i:05}' + artifact[match.end(1):] for i in range(2, count + 1))
    elif info['format'] == 'safetensors':
        if artifact.endswith(_INDEX):
            index = _file(entries, artifact)
            weights = _metadata(_url(info, index), index).get('weight_map')
            if not isinstance(weights, dict) or not weights:
                raise _invalid('Empty or missing Safetensors weight_map')
            if not all(isinstance(s, str) and '/' not in s and s.endswith('.safetensors') and _safe(s)
                       for s in weights.values()):
                raise _invalid('Index must reference sibling Safetensors files only')
            names.extend(prefix + s for s in sorted(set(weights.values())))
        names.extend(prefix + s for s in _REQUIRED)
        names.extend(prefix + s for s in _OPTIONAL if prefix + s in entries)
    if len({name.casefold() for name in names}) != len(names):
        raise _invalid('Conflicting Hub file names')
    return [_file(entries, name) for name in names]


def describe(repo: str, revision: str, artifact: str | None = None) -> dict:
    """Resolve a mutable ref once. Selection may read bounded indexes and headers but never weight data."""
    if not isinstance(repo, str) or not re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9_-][A-Za-z0-9_.-]{0,95}', repo):
        raise _invalid('Expected owner/repository, not a URL')
    if not isinstance(revision, str) or not re.fullmatch(r'[A-Za-z0-9_+./-]{1,200}', revision) or not _safe(revision):
        raise _invalid('Specify a Hub commit, branch or tag')
    if artifact is not None and (not isinstance(artifact, str) or not _choice(artifact)):
        raise _invalid('Select a model file, first GGUF shard or Safetensors index')
    data = _metadata(f'{_HOST}/api/models/{repo}/revision/{quote(revision, safe="")}?blobs=true')
    sha = data.get('sha')
    if not isinstance(sha, str) or not _SHA.fullmatch(sha) or (_SHA.fullmatch(revision.lower()) and sha != revision.lower()):
        raise Problem('revision_mismatch', 'Hub returned a missing or unexpected commit')
    entries = {}
    rows = data.get('siblings')
    if not isinstance(rows, list):
        raise _invalid('Missing Hub file list')
    for row in rows:
        if not isinstance(row, dict) or not isinstance(name := row.get('rfilename'), str) or name in entries:
            raise _invalid('Malformed or duplicate Hub file entry')
        entries[name] = row
    card = data.get('cardData')
    license_id = card.get('license') if isinstance(card, dict) else None
    if isinstance(license_id, list) and all(isinstance(i, str) for i in license_id):
        license_id = ', '.join(license_id)
    if not isinstance(license_id, str) or not re.fullmatch(r'[\w .,+()-]{1,256}', license_id):
        license_id = 'unknown'
    warnings = []
    if license_id in ('unknown', 'other'):
        warnings.append('Check the repository license and terms before downloading.')
    gated = bool(data.get('gated'))
    if gated:
        warnings.append('Gated repository: accept the terms on Hugging Face and set HF_TOKEN.')
    choices = sorted(n for n in entries if _choice(n))
    info = dict(repo=repo, revision=revision, sha=sha, license=license_id, gated=gated, choices=choices,
                artifact=artifact, size=0, files=[], warnings=warnings)
    if artifact is None:
        return info
    if artifact not in entries:
        raise _invalid('Selected artifact not found at this commit')
    fmt = 'safetensors' if artifact.endswith(_INDEX) else artifact.rsplit('.', 1)[1].lower()
    info.update(format=fmt, backend=RUNNERS[fmt])
    files = _files(info, entries)
    size = sum(f['size'] for f in files)
    weight_bytes = sum(f['size'] for f in files if f['name'].lower().endswith('.' + fmt))
    if any(not f['size'] for f in files if f['name'].lower().endswith('.' + fmt)):
        raise _invalid('Empty weight file')
    # Hub summaries can describe a different variant, even a different architecture in the same repo.
    summary = data.get(fmt)
    if fmt != 'basalt' and isinstance(summary, dict) and summary.get('totalFileSize') == weight_bytes:
        config = data.get('config')
        arch = summary.get('architecture') if fmt == 'gguf' else (
            config.get('model_type') if isinstance(config, dict) else None)
        if isinstance(arch, str) and re.fullmatch('[a-zA-Z0-9_.-]{1,96}', arch):
            info['architecture'] = arch
        count = summary.get('total')
        if type(count) is int and 0 < count < 1 << 53:
            info['parameters'] = count
            if fmt == 'safetensors':
                info['fp32_weight_mib'] = (count * 4 + (1 << 20) - 1) >> 20
                warnings.append('FP32 estimate covers CPU weights only, excluding source mapping, KV and workspace.')
    warnings.append('Backend and repository architecture are hints only. Run a local plan after download '
                    'to verify compatibility, RAM/VRAM, context and runtime availability.')
    info.update(files=files, size=size, weight_mib=(weight_bytes + (1 << 20) - 1) >> 20)
    if fmt == 'gguf':
        warnings.append('GGUF weight size estimates combined CPU/GPU weight storage only, excluding KV and workspace.')
    return info


def _check(cancel):
    if cancel.is_set():
        raise Problem('cancelled', 'Download cancelled; repeat with the same commit to resume')


def _snapshot_stat(path):
    try:
        st = path.lstat()
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(st.st_mode) or getattr(st, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise _invalid('Unsafe snapshot link or reparse point')
    return st


def _directory(path):
    st = _snapshot_stat(path)
    if st is not None and not stat.S_ISDIR(st.st_mode):
        raise _invalid('Unsafe snapshot directory')
    return st is not None


def _regular(path):
    st = _snapshot_stat(path)
    if st is None:
        return None
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        raise _invalid('Unsafe snapshot file')
    return st.st_size


@contextmanager
def _lock(path):
    # The OS releases the lock even on a killed download. Keep the same inode between attempts.
    _regular(path)
    with path.open('a+b') as stream:
        try:
            if os.name == 'nt':
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise Problem('busy', 'Snapshot already being downloaded') from None
        yield


def _ranges(url, start, size, cancel):
    """Read ahead at most eight ranges. Hash the contiguous prefix in file order before publication."""
    stop = threading.Event()

    def fetch(left):
        right = min(left + _RANGE, size)
        data = bytearray()
        for attempt in range(_RANGE_ATTEMPTS):
            _check(cancel)
            _check(stop)
            at = left + len(data)
            short = False
            try:
                with _open(url, at, right - 1) as response:
                    if response.status != 206 or response.headers.get('Content-Range') != f'bytes {at}-{right - 1}/{size}':
                        raise Problem('integrity_error', 'Hub did not honor the requested range; check the network proxy')
                    while len(data) < right - left:
                        _check(cancel)
                        _check(stop)
                        try:
                            block = response.read(min(_CHUNK, right - left - len(data)))
                        except (TimeoutError, ConnectionError, http.client.IncompleteRead, http.client.HTTPException, OSError):
                            short = True
                            break
                        if not block:
                            short = True
                            break
                        data.extend(block)
                    if len(data) == right - left:
                        if _read(response, 1):
                            raise Problem('integrity_error', 'Oversized Hub range')
                        return data
            except (_RetryableHubError, TimeoutError, ConnectionError, http.client.HTTPException, OSError):
                if attempt + 1 >= _RANGE_ATTEMPTS:
                    raise
                short = True
            if attempt + 1 < _RANGE_ATTEMPTS:
                delay = min(16, 1 << attempt)
                end = time.monotonic() + delay
                while time.monotonic() < end:
                    _check(cancel)
                    _check(stop)
                    if cancel.wait(min(0.25, max(0.0, end - time.monotonic()))):
                        break
                _check(cancel)
                _check(stop)
            elif not short:
                break
        raise Problem('hub_error', 'Short Hub range; repeat the same command to resume')

    with ThreadPoolExecutor(max_workers=_PREFETCH, thread_name_prefix='hub-range') as pool:
        pending = deque()
        try:
            for left in range(start, size, _RANGE):
                _check(cancel)
                pending.append(pool.submit(fetch, left))
                if len(pending) == _PREFETCH:
                    yield pending.popleft().result()
            while pending:
                _check(cancel)
                yield pending.popleft().result()
        finally:
            stop.set()
            for fut in pending:
                fut.cancel()


def _transfer(info, file, path, offset, done, progress, cancel, published):
    size = file['size']
    digest = _digest(file)
    if offset:
        with path.open('rb') as stream:
            while block := stream.read(_CHUNK):
                _check(cancel)
                digest.update(block)
    _check(cancel)
    if size - offset >= _RANGE * _PREFETCH and 'sha256' in file:
        with path.open('ab') as stream:
            for block in _ranges(_url(info, file), offset, size, cancel):
                _check(cancel)
                stream.write(block)
                digest.update(block)
                offset += len(block)
                progress(done + offset, info['size'])
    elif offset < size:
        for attempt in range(_STREAM_ATTEMPTS):
            _check(cancel)
            try:
                with _open(_url(info, file), offset) as response:
                    if response.status == 206:
                        if response.headers.get('Content-Range') != f'bytes {offset}-{size - 1}/{size}':
                            raise Problem('integrity_error', 'Unexpected Hub byte range')
                    elif response.status == 200:
                        if offset:  # Some proxies ignore Range. Never append a full response to a prefix.
                            offset = 0
                            digest = _digest(file)
                    else:
                        raise Problem('hub_error', 'Unexpected Hub response')
                    if response.headers.get('Content-Length', str(size - offset)) != str(size - offset):
                        raise Problem('integrity_error', 'Unexpected Hub content length')
                    with path.open('ab' if offset else 'wb') as stream:
                        while offset < size:
                            _check(cancel)
                            block = _read(response, min(_CHUNK, size - offset))
                            if not block:
                                raise _RetryableHubError('hub_error', 'Short Hub transfer; repeat with the same commit to resume')
                            stream.write(block)
                            digest.update(block)
                            offset += len(block)
                            progress(done + offset, info['size'])
                        if _read(response, 1):
                            raise Problem('integrity_error', 'Oversized Hub response')
                break
            except _RetryableHubError:
                if attempt + 1 >= _STREAM_ATTEMPTS:
                    raise
                cancel.wait(min(16, 1 << attempt))
                _check(cancel)
    elif not size and not published:
        path.touch()
    if not _matches(file, digest):
        if not published:
            path.unlink()
        raise Problem('integrity_error', 'File hash differs from pinned Hub metadata; check storage before retrying')


def download(info: dict, root: Path, progress: Callable[[int, int], None], cancel: threading.Event) -> Path:
    """Use only server-side describe() output. Publish the whole verified directory in one rename."""
    artifact = info.get('artifact')
    if not _safe(artifact) or not info.get('files') or not all(_safe(f['name']) for f in info['files']):
        raise _invalid('Choose an explicit Hub artifact first')
    files = {f['name'].rsplit('/', 1)[-1]: f for f in info['files']}
    if (info['files'][0]['name'] != artifact or len({n.casefold() for n in files}) != len(info['files'])
            or any(f['name'].rpartition('/')[0] != artifact.rpartition('/')[0] for f in files.values())):
        raise _invalid('Expected distinct sibling files')
    _check(cancel)
    key = hashlib.sha256(json.dumps([info['repo'], info['sha'], artifact]).encode()).hexdigest()[:32]
    final = root / key
    try:
        for parent in reversed(root.parents):
            _directory(parent)
        if not _directory(root):
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with _lock(root / f'.{key}.lock'):
            published = _directory(final)
            folder = final if published else root / f'.{key}.partial'
            if not published and not _directory(folder):
                folder.mkdir(mode=0o700)
            if any(p.name not in files for p in folder.iterdir()):
                raise _invalid('Unexpected file in snapshot; choose a clean destination')
            offsets = {}
            for name, file in files.items():
                current = _regular(folder / name)
                if (published and current != file['size']) or (current or 0) > file['size']:
                    raise Problem('integrity_error', 'Unexpected local snapshot size; choose a clean destination')
                offsets[name] = current or 0
            needed = info['size'] - sum(offsets.values())
            free = shutil.disk_usage(folder).free
            if needed > free:
                raise Problem('insufficient_disk', f'Need {needed} more bytes; only {free} bytes free')
            done = 0
            for name, file in files.items():
                progress(done + offsets[name], info['size'])
                path = folder / name
                _directory(folder)
                if (_regular(path) or 0) != offsets[name]:
                    raise Problem('integrity_error', 'Snapshot changed during download')
                _transfer(info, file, path, offsets[name], done, progress, cancel, published)
                if info['format'] == 'basalt' and not done:
                    with path.open('rb') as stream:
                        if hashlib.sha256(stream.read(HEADER_BYTES)).hexdigest() != info['header_sha256']:
                            raise Problem('integrity_error', 'Basalt header differs from pinned preview')
                done += file['size']
            _check(cancel)
            _directory(folder)
            if ({p.name for p in folder.iterdir()} != files.keys()
                    or any(_regular(folder / n) != file['size'] for n, file in files.items())):
                raise Problem('integrity_error', 'Snapshot changed during download')
            if info['format'] == 'basalt':
                try:
                    ModelFile(str(folder / artifact.rsplit('/', 1)[-1]),
                              snapshot={n: f['size'] for n, f in files.items()}, check=lambda: _check(cancel))
                except Problem:
                    raise
                except (ValueError, RecursionError):
                    raise Problem('integrity_error', 'Basalt snapshot has invalid parts or section hashes') from None
            _check(cancel)
            if not published:
                folder.rename(final)
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            raise Problem('insufficient_disk', 'Ran out of disk space; free space and resume') from None
        raise Problem('storage_error', 'Cannot access snapshot; check permissions and path length') from None
    return final if info['format'] == 'safetensors' else final / artifact.rsplit('/', 1)[-1]
