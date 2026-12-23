"""Read standalone GGUF indexes only. Basalt's embedded GGML type IDs differ."""
from collections import Counter, defaultdict
import hashlib
import math
import os
from pathlib import Path
import re
import struct

from serve.local import Problem


# llama.cpp b13368 gguf-py/gguf/constants.py: name, row block, bytes per block.
# Removed, repacked and internal dot-product-only encodings are not file types.
_TYPES = {
    0: ('F32', 1, 4), 1: ('F16', 1, 2), 2: ('Q4_0', 32, 18), 3: ('Q4_1', 32, 20),
    6: ('Q5_0', 32, 22), 7: ('Q5_1', 32, 24), 8: ('Q8_0', 32, 34),
    10: ('Q2_K', 256, 84), 11: ('Q3_K', 256, 110), 12: ('Q4_K', 256, 144),
    13: ('Q5_K', 256, 176), 14: ('Q6_K', 256, 210), 16: ('IQ2_XXS', 256, 66),
    17: ('IQ2_XS', 256, 74), 18: ('IQ3_XXS', 256, 98), 19: ('IQ1_S', 256, 50),
    20: ('IQ4_NL', 32, 18), 21: ('IQ3_S', 256, 110), 22: ('IQ2_S', 256, 82),
    23: ('IQ4_XS', 256, 136), 24: ('I8', 1, 1), 25: ('I16', 1, 2), 26: ('I32', 1, 4),
    27: ('I64', 1, 8), 28: ('F64', 1, 8), 29: ('IQ1_M', 256, 56), 30: ('BF16', 1, 2),
    34: ('TQ1_0', 256, 54), 35: ('TQ2_0', 256, 66), 39: ('MXFP4', 32, 17),
    40: ('NVFP4', 64, 36), 41: ('Q1_0', 128, 18), 42: ('Q2_0', 64, 18),
    43: ('F8_E4M3', 1, 1), 143: ('PTQ1_0', 128, 28),
}
_SCALAR = {i: struct.Struct('<' + c) for i, c in enumerate('BbHhIif?..Qqd') if c != '.'}
_SPLIT = re.compile(r'(.+)-([0-9]{5})-of-([0-9]{5})\.gguf')
_TOKENIZER = 'tokenizer.ggml.'


def _require(ok, message):
    if not ok:
        raise Problem('invalid_artifact', 'GGUF: ' + message)


class _Index:
    def __init__(self):
        self.remaining = 128 << 20  # aggregate across all shards, including vocabulary
        self.strings = 2_000_000
        self.digest = hashlib.sha256()
        self.names = set()
        self.components = defaultdict(Counter)
        self.size = 0

    def read(self, n):
        _require(n <= self.remaining, 'index exceeds 128 MiB.')
        self.remaining -= n
        data = self.file.read(n)
        _require(len(data) == n, 'truncated index.')
        self.digest.update(data)
        return data

    def scalar(self, kind):
        fmt = _SCALAR.get(kind)
        _require(fmt is not None, 'unknown metadata field type.')
        return fmt.unpack(self.read(fmt.size))[0]

    def text(self, limit):
        size = self.scalar(10)
        _require(size <= limit, 'oversized string.')
        try:
            value = self.read(size).decode('utf-8')
        except UnicodeDecodeError as exc:
            raise Problem('invalid_artifact', 'Invalid UTF-8 in GGUF index.') from exc
        _require('\0' not in value, 'embedded NUL.')
        return value

    def value(self, key, kind):
        if kind == 8:
            return self.text(1 << 20)
        if kind != 9:
            return self.scalar(kind)
        subtype = self.scalar(4)
        n = self.scalar(10)
        if key in (_TOKENIZER + 'tokens', _TOKENIZER + 'merges'):
            _require(subtype == 8, 'expected an array of tokenizer strings.')
        if subtype == 8:
            self.strings -= n
            _require(self.strings >= 0, 'too many strings.')
            for _ in range(n):
                size = self.scalar(10)
                _require(size <= 1 << 20, 'oversized array entry.')
                self.read(size)
        else:
            _require(subtype in _SCALAR, 'invalid array type.')
            size = n * _SCALAR[subtype].size
            while size:
                self.read(min(size, 65536))
                size -= min(size, 65536)
        return (n,)

    def shard(self, path, index):
        if not path.is_file():
            raise Problem('missing_shard', f'Missing GGUF part {index + 1}; download all parts from the same revision.')
        with path.open('rb') as self.file:
            stat = os.fstat(self.file.fileno())
            self.size += stat.st_size
            self.digest.update(str((stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino)).encode())
            magic, version, nt, nk = struct.unpack('<4sIQQ', self.read(24))
            if magic != b'GGUF' or version not in (2, 3):
                raise Problem('unsupported_format', 'Expected little-endian GGUF v2 or v3.')
            _require(nt + len(self.names) <= 250000 and nk <= 16384, 'excessive tensor or metadata count.')
            meta = {}
            for _ in range(nk):
                key = self.text(1024)
                _require(key and key not in meta, 'empty or duplicate metadata key.')
                kind = self.scalar(4)
                expected = {'general.alignment': 4, 'split.count': 2, 'split.no': 2, 'split.tensors.count': 5,
                            'tokenizer.chat_template': 8, _TOKENIZER + 'tokens': 9}.get(key)
                _require(expected is None or kind == expected, 'invalid type for layout or tokenizer field.')
                meta[key] = self.value(key, kind)
            alignment = meta.get('general.alignment', 32)
            _require(0 < alignment <= 1 << 20 and not alignment & (alignment - 1), 'invalid alignment.')
            end = 0
            for _ in range(nt):
                name = self.text(63)
                _require(name and name not in self.names, 'duplicate or empty tensor name.')
                self.names.add(name)
                ndim = self.scalar(4)
                _require(1 <= ndim <= 4, 'invalid tensor rank.')
                dims = struct.unpack('<' + 'Q' * ndim, self.read(8 * ndim))
                kind, offset = struct.unpack('<IQ', self.read(12))
                if kind not in _TYPES:
                    raise Problem('unsupported_quant', f'GGML type {kind} is not a supported standalone weight encoding; choose another quant.')
                quant, block, width = _TYPES[kind]
                _require(min(dims) and max(dims) < 2**31 and not dims[0] % block, f'invalid {quant} row geometry.')
                _require(offset == (end + alignment - 1) & -alignment, 'tensor offsets overlap or are not packed in index order.')
                end = offset + math.prod(dims) // block * width
                _require(end <= stat.st_size, 'tensor exceeds file bounds.')
                group = ('experts' if '_exps.' in name else 'blocks' if name.startswith('blk.') else
                         'embedding' if name.startswith('token_embd.') else 'output' if name.startswith('output') else 'other')
                self.components[group][quant] += 1
            start = (self.file.tell() + alignment - 1) & -alignment
            _require(not nt or start + end <= stat.st_size, 'truncated tensor data.')
            return version, meta


def inspect(path: Path) -> dict:
    index = _Index()
    split = _SPLIT.fullmatch(path.name)
    if split and split[2] != '00001':
        raise Problem('missing_shard', 'Select the first GGUF shard (-00001-of-...).')
    version, meta = index.shard(path, 0)
    count = meta.get('split.count', 1)
    _require(1 <= count <= 1024 and meta.get('split.no', 0) == 0, 'invalid split numbering.')
    _require(not split or int(split[3]) == count, 'filename and shard count disagree.')
    if count > 1:
        _require(split and 'split.no' in meta, 'use the original -00001-of-NNNNN.gguf filenames.')
        for i in range(1, count):
            file = path.with_name(f'{split[1]}-{i + 1:05d}-of-{count:05d}.gguf')
            _require(not file.is_symlink(), 'expected regular shard files, not symbolic links.')
            ver, part = index.shard(file, i)
            _require(ver == version and part.get('split.no') == i and part.get('split.count') == count,
                     'inconsistent shard index or version.')
            _require(all(value == meta[key] for key, value in part.items() if key in meta and key != 'split.no'),
                     'inconsistent metadata across shards.')
        _require(meta.get('split.tensors.count') == len(index.names), 'incomplete tensor set.')
    _require(index.names, 'no weights.')
    arch = meta.get('general.architecture')
    _require(isinstance(arch, str) and re.fullmatch(r'[a-zA-Z0-9_.-]{1,64}', arch), 'missing or invalid architecture.')
    if meta.get('general.type', 'model') != 'model':
        raise Problem('incompatible_layout', 'Expected a full GGUF model, not an adapter or projector.')
    tok = meta.get(_TOKENIZER + 'model')
    token_table = meta.get(_TOKENIZER + 'tokens')
    _require(isinstance(token_table, tuple) and token_table[0], 'missing tokenizer tokens.')
    tokens = token_table[0]
    _require(isinstance(tok, str) and re.fullmatch(r'[a-zA-Z0-9_.-]{1,64}', tok) and tokens, 'missing or invalid tokenizer.')
    for suffix in ('token_type', 'scores'):
        _require(meta.get(_TOKENIZER + suffix, (tokens,)) == (tokens,), 'tokenizer array length mismatch.')
    ids = {}
    for suffix in ('bos_token_id', 'eos_token_id', 'padding_token_id'):
        if _TOKENIZER + suffix in meta:
            number = meta[_TOKENIZER + suffix]
            _require(type(number) is int and 0 <= number < tokens, 'token id outside vocabulary.')
            ids[suffix] = number
    geometry = {}
    for key in ('block_count', 'context_length', 'embedding_length', 'feed_forward_length', 'attention.head_count',
                'attention.head_count_kv', 'attention.key_length', 'attention.value_length', 'expert_count', 'expert_used_count'):
        value = meta.get(arch + '.' + key)
        if isinstance(value, tuple) and key in ('attention.head_count', 'attention.head_count_kv', 'feed_forward_length'):
            geometry[key] = 'per-layer'
        elif value is not None:
            _require(type(value) is int and 0 <= value < 2**31, 'invalid model geometry.')
            geometry[key] = value
    _require(0 < geometry.get('block_count', 0) <= 4096 and geometry.get('context_length') and geometry.get('embedding_length'),
             'missing or invalid layer count, context or embedding width.')
    template = meta.get('tokenizer.chat_template', '').strip()
    features = ['completion', 'json_schema']
    if template:
        features += ['chat', 'responses']
    return dict(format='gguf', format_version=version, architecture=arch, geometry=geometry,
                topology='moe' if geometry.get('expert_count') else 'dense', tensor_types=dict(index.components),
                shards=count, size_bytes=index.size, tensors=len(index.names), tokenizer=dict(model=tok, vocab=tokens, **ids),
                chat_template=bool(template), features=features, artifact_id=index.digest.hexdigest())
