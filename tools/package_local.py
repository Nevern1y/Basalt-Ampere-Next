"""Assemble an x64 Python 3.12 portable runtime from a separate CMake build. No models or state."""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve.util.paths import filesystem_path  # noqa: E402
WINDOWS = os.name == 'nt'
EXT = '.exe' if WINDOWS else ''


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def runtime_files():
    for name in ('Start-Basalt-Next.cmd', 'Start-Basalt-Next.sh', 'launch.py', 'benchmark.py',
                 'benchmarks/prompts.json', 'benchmarks/generation.csv', 'LICENSE', 'THIRD_PARTY_LICENSES',
                 'assets/ampere-next.png', 'README.md', 'docs/models/models.json',
                 'tools/model_file.py', 'tools/gguf_reader.py', 'tools/tokenizer.py', 'tools/convert/modern.py',
                 'tools/migrations/config_v1_to_v2.py', 'tools/check_local.py', 'tools/check_native.py', 'tools/paired_native.py',
                 'tools/paired_gguf.py', 'tools/field_metrics.py',
                 'tools/check_conversion.py', 'tools/gpu_identity.py', 'tools/greedy_identity.py', 'requirements-windows.txt'):
        yield ROOT / name
    for glob in ('docs/*.md', 'docs/*/*.md', 'serve/*.py', 'serve/chat_template.jinja',
                 'serve/local/transformers.lock', 'serve/web/*.html',
                 'serve/web/*.js', 'serve/web/*.css', 'serve/web/*.svg', 'serve/web/*.png', 'serve/web/fonts/*.woff2',
                 'serve/web/fonts/OFL.txt', 'data/profiles/*.prof', 'data/draft-vocab/*.txt', 'data/bench/*.ids',
                 'data/bench/*/*.ids'):
        yield from ROOT.glob(glob)
    for module in ('api', 'engine', 'local', 'models', 'util'):
        yield from (ROOT / 'serve' / module).glob('*.py')


def _check_inventory(caps, metadata):
    shapes = {shape['model']: (model, shape) for model in caps['models'] for shape in model['shapes']}
    if set(shapes) != {entry['id'] for entry in metadata} or len(metadata) != len(shapes):
        raise ValueError('Published model IDs differ from the native inventory')
    for entry in metadata:
        model, shape = shapes[entry['id']]
        if not model['registered']:
            continue
        if (entry['maxGpus'] > max(1, *model['max_cards'].values())
                or ('image' in entry['input'] and not model['vision'])
                or (entry['type'] == 'moe') != (shape['experts'] != 0)):
            raise ValueError(f"Published capabilities exceed the adapter for {entry['id']}")


def compiler(build, lang):
    versions = list(build.glob(f'CMakeFiles/*/CMake{lang}Compiler.cmake'))
    source = max(versions, key=lambda p: p.stat().st_mtime_ns).read_text(encoding='utf-8')
    def field(key):
        match = re.search(rf'set\(CMAKE_{lang}_COMPILER_{key} "([^"]+)"', source)
        if not match:
            raise ValueError(f'No {lang} compiler {key} in build metadata')
        return match[1]
    return field('ID') + ' ' + field('VERSION')


def stage(args, dest, version):
    build = args.build.resolve()
    cfg = dict(re.findall(r'^([\w_]+):\w+=(.*)$', (build / 'CMakeCache.txt').read_text(encoding='utf-8'), re.M))
    if Path(cfg['CMAKE_HOME_DIRECTORY']).resolve() != ROOT:
        raise ValueError('Use a build of this checkout')
    binaries = Path(cfg['BASALT_BIN_DIR'])
    for source in runtime_files():
        if not source.is_file() or source.resolve() != source:
            raise ValueError(f'Unexpected release input: {source.name}')
        target = dest / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    (dest / 'bin').mkdir()
    for name in ('basalt', 'basalt-vision'):
        shutil.copy2(binaries / (name + EXT), dest / 'bin' / (name + EXT))
    toolkit = Path(cfg['CMAKE_CUDA_COMPILER']).resolve().parents[1]
    if WINDOWS:
        cuda_ver = compiler(build, 'CUDA').split()[1]
        cuda_major = cuda_ver.split('.')[0]
        for lib in (f'cudart64_{cuda_major}.dll', f'cublas64_{cuda_major}.dll', f'cublasLt64_{cuda_major}.dll'):
            source = next(d / lib for d in (toolkit / 'bin/x64', toolkit / 'bin') if (d / lib).is_file())
            shutil.copyfile(source, dest / 'bin' / lib)
        shutil.copyfile(toolkit / 'EULA.txt', dest / 'CUDA-EULA.txt')
    binary = dest / 'bin' / ('basalt' + EXT)
    caps = json.loads(subprocess.check_output([binary, '--capabilities']))
    _check_inventory(caps, json.loads((dest / 'docs/models/models.json').read_text(encoding='utf-8'))['models'])
    expected = (build / 'generated/builtin_models.inc').read_text()
    ids = re.findall(r'BASALT_BUILT_MODEL\((\w+)\)', expected)
    if not ids or sorted(ids) != sorted(m['arch'] for m in caps['models'] if m['registered'] and m['compiled']):
        raise ValueError('Adapter registration does not match this build')
    if caps['version'] != version or caps['build_archs'].split(',') != list(dict.fromkeys(
            a.removesuffix('-real') for a in cfg['CMAKE_CUDA_ARCHITECTURES'].split(';'))):
        raise ValueError('Stale binary: version or CUDA targets do not match')
    (dest / 'capabilities.json').write_text(json.dumps(caps, indent=2) + '\n', encoding='utf-8')
    offline = ['--no-index', '--find-links', str(args.wheels.resolve())] if args.wheels else []
    deps = dest / 'deps'
    subprocess.run([sys.executable, '-I', '-m', 'pip', '--isolated', '--disable-pip-version-check', 'install',
                    '--no-compile', '--only-binary=:all:', '--require-hashes', '--no-deps', *offline,
                    '--target', deps, '-r', ROOT / 'requirements-windows.txt'], check=True)
    for scripts in ('bin', 'Scripts'):
        if (deps / scripts).exists():
            shutil.rmtree(deps / scripts)
    for f in deps.rglob('RECORD'):
        if f.parent.name.endswith('.dist-info'):
            # pip generates per-install script paths above the target directory. These scripts are not shipped.
            lines = f.read_text(encoding='utf-8').splitlines()
            f.write_text(''.join(row + '\n' for row in lines if not row.startswith('../')), encoding='utf-8', newline='\n')
    packages = {p.name: p.version for p in distributions(path=[str(deps)])}
    manifest = dict(version=version, platform=platform.system(), machine=platform.machine(), python=platform.python_version(),
                    cuda=compiler(build, 'CUDA'), cxx=compiler(build, 'CXX'), targets=caps['build_archs'], models=ids,
                    low_memory_build=cfg.get('BASALT_LOW_MEMORY_BUILD') == 'ON', dependencies=packages,
                    licenses=['LICENSE', 'THIRD_PARTY_LICENSES', 'serve/web/fonts/OFL.txt', 'deps/*.dist-info/licenses/'] +
                             (['CUDA-EULA.txt'] if WINDOWS else []))
    (dest / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    all_entries = sorted(dest.rglob('*'))
    if any(f.is_symlink() for f in all_entries):
        raise ValueError('Unexpected symlink in release payload')
    files = [f for f in all_entries if f.is_file()]
    if any(f.suffix.lower() in {'.basalt', '.gguf', '.safetensors', '.fitq', '.pyc', '.log', '.pem', '.key'}
           or f.name in ('direct_url.json', '.env') for f in files):
        raise ValueError('Unexpected release payload')
    (dest / 'MANIFEST.sha256').write_text(''.join(f'{sha(f)}  {f.relative_to(dest).as_posix()}\n' for f in files),
                                          encoding='utf-8', newline='\n')
    return files + [dest / 'MANIFEST.sha256']


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--build', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--wheels', type=Path, help='local directory for offline assembly')
    args = ap.parse_args()
    if sys.version_info[:2] != (3, 12) or platform.machine().lower() not in ('amd64', 'x86_64'):
        ap.error('Use CPython 3.12 x64 on the target platform')
    version = (ROOT / 'version-rtx30.txt').read_text().strip()
    label = f'{version}-{platform.system().lower()}-x64'
    out_dir = filesystem_path(args.output.resolve(), subtree=True)
    out_dir.mkdir(exist_ok=True, parents=True)
    path = out_dir / (label + '.zip')
    sha_path = path.with_suffix('.zip.sha256')
    if path.exists() or sha_path.exists():
        ap.error('Refusing to replace an existing release; choose another --output')
    token = secrets.token_hex(6)
    tmp_zip = out_dir / f'.{token}.zip.tmp'
    tmp_sha = out_dir / f'.{token}.sha256.tmp'
    try:
        # Complete cleanup of the dependency tree before exposing any release files.
        with tempfile.TemporaryDirectory(prefix='.stage-', dir=out_dir) as staging:
            dest = Path(staging) / label
            files = stage(args, dest, version)
            with zipfile.ZipFile(tmp_zip, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
                for f in files:
                    entry = zipfile.ZipInfo(f.relative_to(dest.parent).as_posix())
                    entry.create_system = 3
                    entry.external_attr = (0o100755 if f.suffix == '.sh' or f.parent == dest / 'bin' else 0o100644) << 16
                    entry.compress_type = zipfile.ZIP_DEFLATED
                    with f.open('rb') as src, z.open(entry, 'w') as out_file:
                        shutil.copyfileobj(src, out_file, length=1 << 20)
        digest = sha(tmp_zip)
        line = f'{digest}  {path.name}\n'
        tmp_sha.write_text(line, encoding='ascii', newline='\n')
        os.replace(tmp_zip, path)
        os.replace(tmp_sha, sha_path)
        print(line, end='')
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink()
        if tmp_sha.exists():
            tmp_sha.unlink()


if __name__ == '__main__':
    main()
