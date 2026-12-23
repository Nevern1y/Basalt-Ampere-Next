"""Optional, isolated Transformers CPU component. Never import its packages here."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile

from serve.local import Problem

_LOCK = Path(__file__).with_suffix('.lock')
_WORKER = Path(__file__).with_name('transformers_worker.py')
_PYTHON = 'Scripts/python.exe' if os.name == 'nt' else 'bin/python'
_INSTALL = 'Run python launch.py --install transformers with the same --components directory.'


def _runtime(components: Path) -> Path:
    version = hashlib.sha256(_LOCK.read_bytes()).hexdigest()[:16]
    return components.resolve() / f'transformers-{sys.platform}-{version}'


def _manifest(root: Path) -> dict:
    try:
        info = json.loads((root / 'runtime.json').read_bytes())
        if (root / _PYTHON).is_file() and info['models'] and info['version']:
            return info
    except (OSError, ValueError, TypeError, KeyError):
        pass
    raise Problem('backend_missing', 'The pinned Transformers CPU runtime is missing or incomplete. ' + _INSTALL)


def install(components: Path) -> dict:
    if (sys.version_info[:2] != (3, 12) or sys.platform not in ('win32', 'linux')
            or platform.machine().lower() not in ('amd64', 'x86_64') or sys.maxsize < 2**32):
        raise Problem('not_built', 'Use CPython 3.12 x64 on Windows or glibc Linux x64.')
    root = _runtime(components)
    if not root.exists():
        components.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(components).free < 2 << 30:
            raise Problem('insufficient_disk', 'Free 2 GiB for the isolated CPU component and installation staging.')
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith(('PIP_', 'PYTHON'))}
        env.update(PIP_CONFIG_FILE=os.devnull, HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
        with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
            stage = Path(tmp) / 'env'
            python = str(stage / _PYTHON)
            try:
                subprocess.run([sys.executable, '-I', '-m', 'venv', str(stage)], check=True, env=env,
                               stdout=sys.stderr)
                subprocess.run([python, '-I', '-m', 'pip', '--isolated', '--disable-pip-version-check',
                                '--no-cache-dir', 'install', '--only-binary=:all:', '--require-hashes',
                                '--index-url', 'https://pypi.org/simple/', '-r', str(_LOCK)],
                               check=True, env=env, stdout=sys.stderr)
                probe = subprocess.check_output([python, '-I', '-B', '-c',
                    'import json, torch, transformers, tokenizers, safetensors, jinja2; '
                    'from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES; '
                    'print(json.dumps(dict(version=transformers.__version__, torch=torch.__version__, '
                    'models=MODEL_FOR_CAUSAL_LM_MAPPING_NAMES)))'], env=env)
                (stage / 'runtime.json').write_bytes(probe)
                _manifest(stage)
                if not root.exists():
                    stage.rename(root)
            except (OSError, subprocess.CalledProcessError) as exc:
                raise Problem('backend_missing', 'CPU install failed. Check disk, network, Python venv and wheel support.') from exc
    return {k: v for k, v in _manifest(root).items() if k != 'models'}


_MIB = 1 << 20
_INDEX = '.safetensors.index.json'
_SHARD = re.compile(r'.+-\d{5}-of-\d{5}.*\.safetensors$')
_WIDTH = {'F32': 4, 'F16': 2, 'BF16': 2, 'BOOL': 1, 'U8': 1, 'I64': 8, 'I32': 4}


def _require(condition, message='Malformed Safetensors metadata.'):
    if not condition:
        raise Problem('invalid_artifact', message)


def _object(pairs):
    result = dict(pairs)
    _require(len(result) == len(pairs), 'Duplicate key in JSON metadata.')
    return result


def _json(raw):
    data = json.loads(raw.decode('utf-8'), object_pairs_hook=_object)
    _require(isinstance(data, dict))
    return data


def _entry(path):
    if not path.is_dir():
        return path, set()
    options = []
    with os.scandir(path) as files:
        for count, file in enumerate(files):
            _require(count < 16384, 'Too many directory entries. Select a specific file.')
            if file.name.endswith(_INDEX) or (file.name.endswith('.safetensors') and not _SHARD.fullmatch(file.name)):
                options.append(path / file.name)
    indices = [file for file in options if file.name.endswith(_INDEX)]
    if len(indices) == 1:
        return indices[0], {file.name for file in options if file != indices[0]}
    if len(options) != 1:
        raise Problem('incompatible_layout', 'Select a single Safetensors file or its .safetensors.index.json; shards need an index.')
    return options[0], set()


def _checkpoint(path):
    entry, variants = _entry(path)
    directory = entry.parent.resolve()
    identity = hashlib.sha256()

    def sibling(name):
        file = directory / name
        _require('/' not in name and '\\' not in name and ':' not in name and file.resolve().parent == directory,
                 'Weights and metadata must be regular local siblings.')
        return file

    def sidecar(name, limit=2 * _MIB, required=False):
        file = sibling(name)
        if not required and not file.exists():
            return {}
        _require(file.is_file() and file.stat().st_size <= limit, f'Missing, invalid or oversized {name}.')
        with file.open('rb') as source:
            raw = source.read(limit + 1)
        _require(len(raw) <= limit)
        identity.update(name.encode() + hashlib.sha256(raw).digest())
        if name == 'chat_template.jinja':
            return raw.decode('utf-8')
        if name == 'tokenizer.json':
            # Let the isolated tokenizer validate the full vocabulary at load, not the launcher.
            _require(raw.lstrip().startswith(b'{') and raw.rstrip().endswith(b'}') and b'"model"' in raw,
                     'Expected a complete fast tokenizer.json with an embedded model.')
            return file
        return _json(raw)

    config = sidecar('config.json', required=True)
    token = sidecar('tokenizer_config.json', 8 * _MIB)
    special = sidecar('special_tokens_map.json')
    generation = sidecar('generation_config.json')
    template = sidecar('chat_template.jinja') or token.get('chat_template')
    if isinstance(template, list):
        template = {t['name']: t['template'] for t in template}
    if isinstance(template, dict):
        template = template.get('default')
    _require(template is None or isinstance(template, str), 'Invalid chat template.')
    if any(d.get('auto_map') or d.get('custom_pipelines') for d in (config, token, generation)):
        raise Problem('unsupported_arch', 'Custom code is disabled. Choose a built-in causal LM and tokenizer.')
    if config.get('quantization_config') or config.get('compression_config'):
        raise Problem('unsupported_quant', 'Use unquantized F16, BF16 or F32 Safetensors weights.')
    tokenizer = sidecar('tokenizer.json', 64 * _MIB, required=True)
    if entry.name.endswith(_INDEX):
        index = sidecar(entry.name, 16 * _MIB, required=True)
        mapping = index.get('weight_map')
        _require(isinstance(mapping, dict) and mapping and all(isinstance(v, str) for v in mapping.values()),
                 'Invalid index weight_map.')
        files = sorted(set(mapping.values()))
        if not variants.issubset(files):
            raise Problem('ambiguous_artifact', 'Select an explicit .safetensors or .safetensors.index.json variant.')
        _require(len(files) <= 1024 and len({v.casefold() for v in files}) == len(files))
    else:
        if _SHARD.fullmatch(entry.name):
            raise Problem('missing_shard', 'Select the complete .safetensors.index.json, not a single shard.')
        mapping, files = None, [entry.name]
    tensors, dtypes = set(), set()
    components = {}
    header_budget = 32 * _MIB
    total = expanded = size = 0
    for name in files:
        _require(name.endswith('.safetensors'), 'Expected .safetensors weights only.')
        file = sibling(name)
        if not file.is_file():
            raise Problem('missing_shard', 'Missing weights. Fetch every shard of this revision.')
        stat = file.stat()
        size += stat.st_size
        with file.open('rb') as source:
            n = int.from_bytes(source.read(8), 'little')
            _require(0 < n <= min(header_budget, stat.st_size - 8), 'Invalid or oversized Safetensors header.')
            header_budget -= n
            raw = source.read(n)
            metadata = _json(raw)
        identity.update(f'{name}:{stat.st_size}:{stat.st_mtime_ns}:{stat.st_ino}:'.encode() + raw)
        attributes = metadata.pop('__metadata__', {})
        _require(isinstance(attributes, dict) and all(isinstance(v, str) for v in attributes.values()))
        _require(metadata, 'Empty shard.')
        ranges = []
        for key, row in metadata.items():
            _require(key and key not in tensors and (mapping is None or mapping.get(key) == name),
                     'Tensor is duplicated or in the wrong shard.')
            tensors.add(key)
            dtype, shape, offsets = row['dtype'], row['shape'], row['data_offsets']
            if dtype not in _WIDTH or (not dtype.startswith(('F', 'BF')) and key.endswith(('.weight', '.bias')) and dtype != 'BOOL'):
                raise Problem('unsupported_quant', 'Expected floating point model weights.')
            dtypes.add(dtype)
            group = ('experts' if '.experts.' in key else 'embedding' if 'embed' in key else
                     'output' if key.startswith('lm_head.') else 'blocks')
            counts = components.setdefault(group, {})
            counts[dtype] = counts.get(dtype, 0) + 1
            _require(isinstance(shape, list) and len(shape) <= 16 and isinstance(offsets, list) and len(offsets) == 2)
            start, end = offsets
            elements = 1
            for dim in shape:
                _require(type(dim) is int and 0 <= dim < 2**63)
                elements *= dim
                _require(elements < 2**63)
            _require(type(start) is int and type(end) is int and end - start == elements * _WIDTH[dtype],
                     'Tensor dimensions and byte range disagree.')
            ranges.append((start, end))
            expanded += elements * max(4, _WIDTH[dtype])
        offset = 0
        for start, end in sorted(ranges):
            _require(start == offset, 'Overlapping or non-contiguous tensor offsets.')
            offset = end
        _require(offset == stat.st_size - 8 - n, 'Truncated shard or trailing bytes.')
        total += offset
    if mapping is not None:
        if len(mapping) != len(tensors):
            raise Problem('missing_shard', 'Indexed tensors missing from weights.')
        _require(index.get('metadata', {}).get('total_size', total) == total, 'Indexed payload size mismatch.')
    return dict(config=config, tokenizer=tokenizer, token=token, special=special, template=template,
                generation=generation, files=[directory / f for f in files], expanded=expanded,
                facts=dict(artifact_id=identity.hexdigest(), shards=len(files), tensors=len(tensors),
                           tensor_types=components, topology='moe' if 'experts' in components else 'dense',
                           tokenizer={'format': 'tokenizer.json', 'class': token.get('tokenizer_class')},
                           dtypes=sorted(dtypes), weight_bytes=size, chat_template=bool(template)))


def _inspect(path):
    try:
        return _checkpoint(path)
    except Problem:
        raise
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError, OverflowError) as exc:
        raise Problem('invalid_artifact', 'Malformed or unreadable model metadata. Check the checkpoint revision.') from exc


def plan(path: Path, args) -> dict:
    import psutil
    data = _inspect(path)
    config, facts = data['config'], data['facts']
    runtime = _manifest(_runtime(args.components))
    arch = config.get('model_type')
    if not isinstance(arch, str) or arch not in runtime['models'] or config.get('is_encoder_decoder'):
        raise Problem('unsupported_arch', 'Not a built-in causal LM in this Transformers version. Check config.json model_type.')
    if (args.gpu not in (None, 'cpu') or args.gpu_mode or args.gpu_share or
            getattr(args, 'vram_reserve_mib', None) or getattr(args, 'min_free_vram_mib', None)):
        raise Problem('unsupported_gpu', 'This component uses PyTorch CPU only. Select --gpu cpu.')
    if args.vision == 'on' or args.spec or args.max_running not in (None, 1):
        raise Problem('unsupported_feature', 'CPU Transformers supports text, one active request and no speculative decode.')

    def dimension(*names, default=None):
        value = next((config[n] for n in names if config.get(n) is not None), default)
        _require(type(value) is int and 0 < value <= 2**31, f'Invalid or missing {names[0]} in config.json.')
        return value

    layers = dimension('num_hidden_layers', 'n_layer', 'num_layers', 'n_layers')
    width = dimension('hidden_size', 'n_embd', 'd_model')
    heads = dimension('num_attention_heads', 'n_head', 'n_heads')
    kv_heads = dimension('num_key_value_heads', 'num_kv_heads', default=heads)
    head_dim = dimension('head_dim', default=width // heads)
    vocab = dimension('vocab_size')
    max_ctx = dimension('max_position_embeddings', 'n_positions', 'max_seq_len', 'seq_length')
    _require(layers <= 4096 and heads <= 65536 and width <= 1 << 20 and vocab <= 1 << 24)
    if not 0 <= args.max_context <= max_ctx:
        raise Problem('incompatible_layout', f'Use --max-context between 1 and {max_ctx} or 0 for auto.')
    context = args.max_context or min(4096, max_ctx)
    available = psutil.virtual_memory().available >> 20
    # Include source mmap, FP32 expansion, KV, possible full logits and eager attention scratch.
    base = 1024 + ((facts['weight_bytes'] + data['expanded'] + _MIB - 1) >> 20)
    while True:
        kv = 8 * layers * kv_heads * head_dim * context
        workspace = 4 * context * (vocab + width * 16 + heads * context * 2)
        host = base + ((kv + workspace + _MIB - 1) >> 20)
        if args.max_context or context <= 128 or host <= available:
            break
        context //= 2
    required = max(host, (getattr(args, 'min_free_ram_gib', None) or 0) * 1024, getattr(args, 'min_free_ram_mib', None) or 0)
    if required > available:
        raise Problem('insufficient_ram', f'Need {required} MiB free RAM; short by {required - available} MiB. Reduce context or weights.',
                      details=dict(architecture=arch, host_mib=required, available_mib=available, context=context, estimate=True))
    warnings = ['CPU FP32 estimate only; exact checkpoint keys and tokenizer compatibility checked at load.']
    if not facts['chat_template']:
        warnings.append('No default chat template. Use /v1/completions with a raw prompt.')
    return dict(**facts, backend='transformers', format='safetensors', architecture=arch, context=context,
                max_context=max_ctx, layers=layers, hidden_size=width, attention_heads=heads, kv_heads=kv_heads,
                devices=[dict(type='cpu', name='CPU', load_mib=host)], host_mib=host, kv_mib=(kv + _MIB - 1) >> 20,
                features=['completion'] + (['chat'] if facts['chat_template'] else []), warnings=warnings,
                execution_dtype='float32', reproducible=bool(getattr(args, 'reproducible', False)),
                version=runtime['version'], torch=runtime['torch'])


def command(path: Path, args, plan: dict, port: int) -> list[str]:
    return [str(_runtime(args.components) / _PYTHON), '-I', '-B', str(_WORKER.resolve()), str(path.absolute()),
            plan['artifact_id'], str(plan['context']), args.alias, str(port), str(int(plan['reproducible']))]
