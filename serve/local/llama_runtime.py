"""Pinned llama.cpp 1.2.0 release components. Never search PATH or the model directory for tools."""
import ctypes.util
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile

from serve.local import Problem


VERSION = 'b13368'
# https://github.com/ggml-org/llama.cpp/releases/tag/b13368 (MIT)
_COMMIT = '7b923e60af99239b876f33c192b736623ab573cf'
_ASSETS = {
    ('win32', False): ('win-cpu-x64.zip', 27446602, '6ddc1b22f4d41c191097cb1474e6ccc64d76f006c2b178cb04c61e64cddc103f'),
    ('linux', False): ('ubuntu-x64.tar.gz', 24501903, '20bc773e5520fd593df1cd7f51d9845f4b7e565296fbda940db739727358ba83'),
    ('win32', True): ('win-cuda-13.5-x64.zip', 229711961, '587ec596e095bfdfa796197e47a8cd7116e580bf654d853f46fa5dd6e4efe70e'),
    ('linux', True): ('ubuntu-cuda-13.5-x64.tar.gz', 227579048, '5e02a5c20816617e12a1a80bccb28adb796effd60a277280bedece458d7f3ebd'),
}
_EXT = '.exe' if sys.platform == 'win32' else ''
# SHA-256 over the sorted (filename, SHA-256) pairs for entry points, linked
# libraries and dynamically discovered backends. A receipt alone isn't trust.
_INVENTORY = {
    ('win32', False): '09bc721b596b0dd863f4bae92e97fda0806caad785b7de67e2813f68d53af426',
    ('win32', True): '2532d29d83bb3996b9a2385765b304f5415abd19a32d2b3f0619f69800545d81',
    ('linux', False): 'fc072d616549397e0ac903a19d2dd7f2cb2e30fe8070b4aaf60bb64bdfbc6102',
    ('linux', True): '9b0cb1b8889e4f464923a80685136145b0b43f2418d54ec6b686706ee9ec8cdc',
}


def _verify(folder, cuda):
    entries = []
    for file in folder.iterdir():
        if (file.name in ('llama-server' + _EXT, 'llama-fit-params' + _EXT) or
                file.suffix.lower() == '.dll' or '.so' in file.name):
            if file.resolve().parent != folder or not file.is_file():
                raise Problem('backend_missing', 'Unexpected llama.cpp component path.')
            with file.open('rb') as stream:
                entries.append((file.name, hashlib.file_digest(stream, 'sha256').hexdigest()))
    if hashlib.sha256(str(sorted(entries)).encode()).hexdigest() != _INVENTORY[sys.platform, cuda]:
        raise Problem('backend_missing', 'llama.cpp components changed; reinstall in a clean --components directory.')


def _asset(cuda):
    if platform.machine().lower() not in ('x86_64', 'amd64') or sys.platform not in ('win32', 'linux'):
        raise Problem('not_built', 'The pinned llama.cpp runtime requires Windows x64 or Linux x64.')
    return _ASSETS[sys.platform, cuda]


def environment(devices):
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(('GGML_', 'LLAMA_', 'MTMD_', 'HF_'))}
    env['CUDA_VISIBLE_DEVICES'] = ','.join(d['uuid'] for d in devices)
    return env


def _dir(components, cuda):
    return components.resolve() / ('llama-' + VERSION + ('-cuda' if cuda else '-cpu'))


def binary(components, cuda, name):
    _, _, digest = _asset(cuda)
    try:
        folder = _dir(components, cuda)
        path = folder / (name + _EXT)
        receipt = folder / 'archive.sha256'
        if not (path.is_file() and receipt.is_file() and receipt.read_bytes() == digest.encode()):
            target = 'CUDA 13.5 (install the CUDA Toolkit or use --gpu cpu)' if cuda else 'CPU'
            raise Problem('backend_missing', f'Run --install llama for llama.cpp {VERSION} {target}.')
        _verify(folder, cuda)
        return path
    except OSError as exc:
        raise Problem('backend_missing', 'Cannot verify the llama.cpp runtime. Check read permissions or install '
                      'with --install llama in a different --components directory.') from exc


def has_cuda(components):
    return (_dir(components, True) / 'archive.sha256').is_file()


def _fetch(name, url, dest, limit, digest):
    source = os.environ.get('BASALT_LLAMA_ARCHIVES')
    stream = (Path(source) / name).open('rb') if source else urllib.request.urlopen(url, timeout=60)
    checksum = hashlib.sha256()
    with stream, dest.open('xb') as out:
        while chunk := stream.read(1 << 20):
            limit -= len(chunk)
            if limit < 0:
                raise Problem('invalid_artifact', 'Unexpected llama.cpp download size.')
            checksum.update(chunk)
            out.write(chunk)
    if checksum.hexdigest() != digest:
        raise Problem('invalid_artifact', 'llama.cpp SHA-256 mismatch; component not installed.')


def _install(components, cuda):
    suffix, size, digest = _asset(cuda)
    target = _dir(components, cuda)
    if target.exists():
        binary(components, cuda, 'llama-server')
        binary(components, cuda, 'llama-fit-params')
        return
    if shutil.disk_usage(components).free < size * 6:
        raise Problem('insufficient_disk', f'Allow {size * 6 >> 20} MiB free for the llama.cpp download and extraction.')
    name = f'llama-{VERSION}-bin-{suffix}'
    print(f'Installing {name} ({size >> 20} MiB, MIT)', file=sys.stderr, flush=True)
    with tempfile.TemporaryDirectory(dir=components) as tmp:
        archive = Path(tmp) / name
        _fetch(name, f'https://github.com/ggml-org/llama.cpp/releases/download/{VERSION}/{name}', archive, size, digest)
        # Extraction only after authenticating the exact upstream archive. Linux ships relative SONAME links.
        folder = Path(tmp) / 'runtime'
        if _EXT:
            with zipfile.ZipFile(archive) as package:
                package.extractall(folder)
            _fetch('LICENSE', f'https://raw.githubusercontent.com/ggml-org/llama.cpp/{_COMMIT}/LICENSE',
                   folder / 'LICENSE', 4096, '94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d')
        else:
            with tarfile.open(archive) as package:
                package.extractall(folder, filter='data')
            folder = folder / f'llama-{VERSION}'
        _verify(folder, cuda)
        for name in ('llama-server', 'llama-fit-params'):
            check = subprocess.run([str(folder / (name + _EXT)), '--version'], cwd=folder, env=environment([]),
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=20)
            if check.returncode or _COMMIT[:9].encode() not in check.stdout:
                raise Problem('backend_missing', 'Cannot start pinned llama.cpp. Check OS and shared library dependencies.')
        (folder / 'archive.sha256').write_bytes(digest.encode())
        folder.rename(target)


def install(components: Path):
    try:
        components = components.resolve()
        components.mkdir(parents=True, exist_ok=True)
        _install(components, False)
        if ((sys.platform == 'win32' and ctypes.util.find_library('cublas64_13')) or
                (sys.platform == 'linux' and ctypes.util.find_library('cublas') == 'libcublas.so.13')):
            _install(components, True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise Problem('backend_missing', 'Cannot install llama.cpp; check network, runtime dependencies and writable components directory.') from exc
    return dict(backend='llama', version=VERSION, cuda=has_cuda(components), license='MIT')
