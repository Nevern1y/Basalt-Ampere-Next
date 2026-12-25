"""Ampere execution image for the v0.7.x row formats (upstream c696074a).

Never rewrite a pack. Plan from indexes, then stream a lightweight composite
Basalt v3 sidecar into a private cache: only changed dense/head/HC/draft rows
are written locally (e.g. `gguf_ampere`), while unchanged `experts`, `gguf`,
`experts.layout`, `tokenizer/*`, `vision/*`, and `mtp/experts` are referenced
zero-copy from the verified source `.basalt` header via the `parts` manifest.
The 218 block format is internal to this build; it is not a GGML type.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

from tools.model_file import (
    HEADER_BYTES, SECTION_ALIGN, V3_FLAG_PARTS_MANIFEST, VERSION_V3,
    ModelFile, ModelWriter, Stream,
)


_ROW = {'dense_i8', 'head_i8', 'hc_fp8'}
_VERSION = 'ampere-row-v2-sidecar'


def _align(x, a):
    return x + (-x % a)


def _need(ok, what):
    if not ok:
        raise ValueError(f'incompatible modern pack: {what}')


def _span(offset, size, limit, align=1):
    _need(type(offset) is int and type(size) is int and offset >= 0 and not offset % align
          and size > 0 and offset + size <= limit, 'bad tensor range or alignment')
    return offset, offset + size


def _disjoint(spans):
    end = 0
    for left, right in sorted(spans):
        _need(left >= end, 'overlapping tensor ranges')
        end = right


def _index(m, name):
    _need(0 < m.section(name)[1] <= 4 << 20, name)
    data = m.read(name)
    _need(hashlib.sha256(data).digest() == m.sections[name][2], name + ' checksum')
    return [line.split() for line in data.decode('ascii').splitlines() if line and not line.startswith('#')]


def _read(f, at, n):
    f.seek(at)
    data = f.read(n)
    _need(len(data) == n, 'short tensor read')
    return data


def _bf16(x):
    import numpy as np
    _need(np.isfinite(x).all(), 'non-finite BF16 weight')
    # Round the FP32 product to BF16, ties to even (including signed zero).
    u = x.view('<u4')
    words = ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype('<u2')
    _need(not np.any((words & 0x7f80) == 0x7f80), 'non-finite BF16 weight')
    return words


def _fp8(codes, scales):
    import numpy as np
    # E4M3FN: exponent 15 is finite except mantissa 7; subnormal step 2^-9.
    q = np.arange(256, dtype=np.int32)
    exp = (q >> 3) & 15
    lut = np.ldexp(((q & 7) + 8 * (exp != 0)).astype(np.float32), np.maximum(1, exp) - 10)
    lut[128:] *= -1
    lut[[127, 255]] = np.nan
    scale = (scales.astype('<u4') << 16).view('<f4')
    _need(np.all(scale >= 0), 'negative HC scale')
    return _bf16(lut[codes] * scale[:, None])


def _i8(codes, scales):
    import numpy as np
    _need(np.isfinite(scales).all() and np.all(scales >= 0), 'invalid INT8 scale')
    # One row's original FP32 bits repeated in each 32-wide block. No
    # quantization, clipping or narrowing, even for FP16-subnormal scales.
    out = np.empty((len(scales), codes.shape[1] // 32), dtype=[('scale', '<f4'), ('q', 'i1', 32)])
    out['scale'] = scales[:, None]
    out['q'] = codes.reshape(*out.shape, 32)
    return out


def _rows(path, start, scales, rows, cols, hc):
    import numpy as np
    step = max(1, (2 << 20) // cols)
    with open(path, 'rb') as f:
        for i in range(0, rows, step):
            n = min(step, rows - i)
            q = np.frombuffer(_read(f, start + i * cols, n * cols), 'u1' if hc else 'i1').reshape(n, cols)
            width = 2 if hc else 4
            s = np.frombuffer(_read(f, scales + i * width, n * width), '<u2' if hc else '<f4')
            yield memoryview(_fp8(q, s) if hc else _i8(q, s)).cast('B')


def _draft(path, offset, size):
    import numpy as np
    with open(path, 'rb') as f:
        while size:
            n = min(size, 34 * 65536)
            b = np.frombuffer(_read(f, offset, n), dtype=[('d', '<f2'), ('q', 'i1', 32)])
            yield memoryview(_bf16(b['d'].astype('<f4')[:, None] * b['q'])).cast('B')
            offset += n
            size -= n


def _key(m):
    st = os.stat(m.path)
    h = hashlib.sha256(_VERSION.encode())
    h.update(str((st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)).encode())
    with open(m.path, 'rb') as f:
        h.update(_read(f, 0, HEADER_BYTES))
    return h.hexdigest()


def _header_sha256(path: str) -> tuple[int, str]:
    st = os.stat(path)
    with open(path, 'rb') as f:
        head = _read(f, 0, HEADER_BYTES)
    return st.st_size, hashlib.sha256(head).hexdigest()


class _Image:
    def __init__(self, m, meta):
        _need(not getattr(m, 'is_manifest', False) and len(getattr(m, 'part_paths', (m.path,))) == 1,
              'single-file source pack required for Ampere execution image')
        self.m = m
        self.meta = dict(meta)
        self.key = _key(m)
        self.src_path = os.path.realpath(m.path)
        self.src_file_bytes, self.src_header_sha = _header_sha256(self.src_path)
        self.parts = {}
        self.sizes = {k: n for k, (_, n, _) in m.sections.items() if k not in _ROW and k != 'parts'}
        self.indexes = {}
        self.tensors = dict(meta['tensors'])
        self.meta['tensors'] = self.tensors
        self.warnings = ['One-time local v3 sidecar: INT8 codes and FP32 scales preserved; experts/gguf/vision referenced zero-copy.']
        kv = meta['gguf_kv']
        _need(kv['general.architecture'] == 'qwen4exp', 'architecture')
        self.layers, self.hidden, self.experts, self.ff = (kv['qwen4exp.' + k] for k in
            ('block_count', 'embedding_length', 'expert_count', 'expert_feed_forward_length'))
        _need(all(type(x) is int and 0 < x <= 65536 for x in (self.layers, self.hidden, self.experts, self.ff))
              and self.layers <= 512 and not self.ff % 128 and not self.hidden % 128, 'geometry')
        self._experts()
        self._dense()
        for name in _ROW:
            _need((name in m.sections) == (name in meta), name + ' section/metadata mismatch')
        self._projections()
        if 'hc_fp8' in meta:
            self._hyper()
        else:
            _need(self.sizes.get('hc8'), 'missing HC weights')
        if 'dflash2' in meta or 'dflash2' in m.sections:
            self._draft()
        self.meta['ampere_source'] = self.key
        self.indexes['meta'] = json.dumps(self.meta, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
        _need(len(self.indexes['meta']) <= 64 << 20, 'expanded metadata too large')
        self.sizes.update((name, len(data)) for name, data in self.indexes.items())
        # External sections remain in part 2 (source pack) with zero copy.
        self.external_names = [name for name in self.sizes if name not in self.parts and name not in self.indexes]
        self.parts_manifest = [{
            'part': 2,
            'path': self.src_path,
            'file_bytes': self.src_file_bytes,
            'header_sha256': self.src_header_sha,
        }]
        self.manifest_bytes = json.dumps({'version': 1, 'parts': self.parts_manifest},
                                         separators=(',', ':'), ensure_ascii=False).encode('utf-8')
        # Local file size = header + parts manifest + only rewritten/new sections.
        self.local_sizes = {'parts': len(self.manifest_bytes)}
        for name in self.sizes:
            if name in self.parts or name in self.indexes:
                self.local_sizes[name] = self.sizes[name]
        self.all_sizes = {**self.sizes, 'parts': len(self.manifest_bytes)}
        end = HEADER_BYTES
        for n in self.local_sizes.values():
            end = _align(end, SECTION_ALIGN) + n
        self.total = end

    def _experts(self):
        rows = [r for r in _index(self.m, 'experts.layout') if r[0] != 'e']
        _need(len(rows) == self.layers, 'expert layer count')
        at, types = 0, set()
        for layer, record in enumerate(rows):
            l, gu, down, off, blob = map(int, record)
            _need(l == layer and gu == down and gu in (40, 46) and off == at, 'expert layout')
            count = 3 * self.hidden * self.ff
            # NVFP4: 4 UE4M3 + 32 packed E2M1, plus four FP32 words per expert.
            # MXFP8: 4 UE8M0 + 128 E4M3, no trailing scales.
            _need(blob == (count // 64 * 36 + 16 if gu == 40 else count // 128 * 132), 'expert blob size')
            at += blob * self.experts
            types.add(gu)
        _need(at == self.sizes['experts'], 'experts section size')
        self.quant = 'MXFP8' if 46 in types else 'NVFP4'
        if len(types) > 1:
            self.warnings.append('Mixed NVFP4/MXFP8 experts; single GPU only.')

    def _dense(self):
        self.dense = {}
        spans = []
        for row in _index(self.m, 'dense.index'):
            name = row[0]
            _need(len(row) == 19 and name not in self.dense, 'dense index record')
            file, kind, src, size, dst, used, cols, rows, *_ = map(int, row[1:])
            _need(not file and kind in (0, 2, 4, 5) and cols > 0 and rows >= 0 and used == size, name)
            if kind:
                _need(src == dst and size == cols * max(rows, 1) * (4 if kind == 2 else 2), name)
                spans.append(_span(src, size, self.sizes['dense'], 64))
            else:
                _need(not size, name)
            self.dense[name] = row
        _disjoint(spans)
        self.skipped = sum(int(v[6]) for k, v in self.dense.items()
                           if k.endswith(('_down.weight', '_up.weight')) and 'hc_' in k)

    def _add(self, name, part, size, align):
        if name not in self.parts:
            self.parts[name] = (align, [])
            self.sizes[name] = 0
        start = _align(self.sizes[name], align)
        self.parts[name][1].append(part)
        self.sizes[name] = start + size
        return start

    def _keep(self, name, align):
        base, size = self.m.section(name)
        self._add(name, (self.m.path, base, size), size, align)

    def _matrix(self, name, t, hc=False):
        base, limit = self.m.section(name)
        r, c, q, s = ((t['rows'], t['cols'], t['codes'], t['scales']) if hc else
                      (t['out'], t['in'], t.get('offset', 0), t['scales_offset']))
        _need(type(r) is int and type(c) is int and 0 < r <= 1 << 22 and 0 < c <= 65536 and not c % 32, name)
        self.spans.append(_span(q, r * c, limit, 256))
        self.spans.append(_span(s, (2 if hc else 4) * r, limit, 256))
        n = r * c * 2 if hc else r * c // 32 * 36
        return r, c, Stream(n, _rows(self.m.path, base + q, base + s, r, c, hc))

    def _section(self, name, scale):
        rec = self.meta.pop(name)
        _need(rec['scale'] == scale and rec['align'] == 256 and rec['section'] == name and
              rec['bytes'] == self.m.section(name)[1], name + ' encoding')
        self.spans = []
        return rec

    def _projections(self):
        # Keep the source pack's `gguf` section uncopied; write only expanded I8_F32 tensors into local `gguf_ampere`.
        for section in ('dense_i8', 'head_i8'):
            if section not in self.meta:
                continue
            rec = self._section(section, 'fp32')
            if section == 'dense_i8':
                _need(rec['block'] == 'row', 'dense scale granularity')
                matrices = rec['tensors']
            else:
                matrices = {'output.weight': rec}
            for name, t in matrices.items():
                r, c, part = self._matrix(section, t)
                row = self.dense[name]
                _need([c, r] == list(map(int, row[7:9])), name + ' dimensions')
                if '.indexer.' in name:
                    # The legacy indexer explicitly consumes the pack's original BF16 copy.
                    _need(row[2] == '4', 'missing BF16 indexer')
                    continue
                _need(row[2] == '0', name + ' is not a native matrix')
                off = self._add('gguf_ampere', part, part.size, 4096)
                self.tensors[name] = dict(type='I8_F32', type_id=218, bytes=part.size, shape=[c, r],
                                          offset=off, section='gguf_ampere')
            _disjoint(self.spans)
        self.dense_bytes = 0
        for name, row in self.dense.items():
            if row[2] != '0':
                continue
            t = self.tensors[name]
            _need(t['shape'] == list(map(int, row[7:9])), name + ' shape')
            if name not in ('output.weight', 'token_embd.weight'):
                self.dense_bytes += t['bytes']
        self.head = self.tensors['output.weight']['bytes']

    def _hyper(self):
        matrices = self._section('hc_fp8', 'bf16')['tensors']
        expected = {f'blk.{l}.hc_{p}_{d}.weight' for l in range(self.layers) for p in ('attn', 'ffn') for d in ('up', 'down')}
        expected.update(('output_hc_up.weight', 'output_hc_down.weight'))
        mtp = 'mtp/dense' in self.sizes
        if mtp:
            expected.update(f'mtp.{p}.input_mix_weight_{d}.weight' for p in
                            ('attn_hyper_connection', 'mlp_hyper_connection', 'hyper_connection_mixer') for d in ('up', 'down'))
        _need(set(matrices) == expected and 'hc8' not in self.sizes, 'expected one-copy HC and MTP matrices')
        self._keep('dense', 64)
        if mtp:
            self._keep('mtp/dense', 64)
            draft = _index(self.m, 'mtp/dense.index')
            _need(not any('input_mix_weight_' in row[0] for row in draft), 'duplicate MTP HC')
        for name, t in matrices.items():
            r, c, part = self._matrix('hc_fp8', t, True)
            dims = (self.hidden // 8, self.hidden * 4)
            _need((r, c) == (dims if name.endswith('_down.weight') else dims[::-1]), name + ' shape')
            if name.startswith('mtp.'):
                at = self._add('mtp/dense', part, part.size, 64)
                draft.append([name[4:], 'bf16', r, c, at, part.size])
            else:
                _need(name not in self.dense, 'duplicate HC')
                at = self._add('dense', part, part.size, 64)
                self.dense[name] = [name, 0, 4, at, part.size, at, part.size, c, r, 0, 0, 1] + [0] * 7
        _disjoint(self.spans)
        def lines(rows):
            return ''.join(' '.join(map(str, row)) + '\n' for row in rows).encode('ascii')
        self.indexes['dense.index'] = (f"# dense index v3\n# align 64 pool {self.sizes['dense']} tensors {len(self.dense)}\n".encode()
                                        + lines(self.dense.values()))
        if mtp:
            self.indexes['mtp/dense.index'] = lines(draft)
        self.meta['ampere_hc'] = 'bf16'
        self.warnings.append('HC and MTP: E4M3FN × BF16 row scale rounded once to BF16; BF16 indexer retained.')

    def _draft(self):
        base, size = self.m.section('dflash2')
        d = dict(self.meta['dflash2'])
        tensors = {}
        spans = []
        for name, t in d['tensors'].items():
            shape = t['shape']
            _need(0 < len(shape) <= 4 and all(type(x) is int and x > 0 for x in shape), 'draft shape')
            n = math.prod(shape)
            offset, length = t['offset'], t['bytes']
            spans.append(_span(offset, length, size, 2))
            if t.get('type', 'BF16') == 'BF16':
                _need(length == n * 2, name + ' BF16 size')
                part = (self.m.path, base + offset, length)
            else:
                _need(t['type'] == 'Q8_0' and not shape[-1] % 32 and length == n // 32 * 34, name + ' draft encoding')
                part = Stream(n * 2, _draft(self.m.path, base + offset, length))
            start = self._add('dflash2', part, n * 2, 256)
            tensors[name] = dict(t, offset=start, bytes=n * 2, type='BF16')
        _need(tensors, 'empty draft')
        _disjoint(spans)
        self.meta['dflash2'] = dict(d, tensors=tensors, bytes=self.sizes['dflash2'])
        self.warnings.append('DFlash2 Q8_0 blocks expanded to BF16 with nearest-even rounding.')

    def cached(self, cache):
        path = cache / (self.key + '.basalt')
        if not path.exists():
            return None
        hit = ModelFile(str(path))
        _need(hit.version == VERSION_V3 and path.stat().st_size == self.total
              and {k: s for k, (_, s, _) in hit.sections.items()} == self.all_sizes
              and hit.read('meta') == self.indexes['meta']
              and os.path.realpath(hit.section_location('experts')[0]) == self.src_path,
              'corrupt execution image; remove it before retrying')
        return path

    def write(self, path):
        w = ModelWriter(str(path), exclusive=True, version=VERSION_V3, part_index=1, part_count=2,
                        flags=V3_FLAG_PARTS_MANIFEST)
        try:
            w.set_parts_manifest(self.parts_manifest)
            for name in self.sizes:
                if name in self.indexes:
                    w.add_bytes(name, self.indexes[name])
                    _need(w.entries[-1][2] == self.sizes[name], name + ' output size')
                elif name in self.parts:
                    align, parts = self.parts[name]
                    w.add_parts(name, parts, align)
                    _need(w.entries[-1][2] == self.sizes[name], name + ' output size')
                else:
                    off, size, digest = self.m.sections[name]
                    w.add_external_section(name, 2, off, size, digest)
            w.close()
        finally:
            w.f.close()


def _image(m, meta):
    if not (_ROW.intersection(m.sections) or _ROW.intersection(meta)):
        return None
    try:
        return _Image(m, meta)
    except (KeyError, IndexError, AttributeError, TypeError, OverflowError) as e:
        raise ValueError(f'malformed modern pack metadata: {e}') from e


def inspect_pack(m: ModelFile, meta: dict, cache: Path | None = None) -> dict | None:
    image = _image(m, meta)
    if image is None:
        return None
    hc = image.sizes.get('hc8', 0)
    return dict(section_bytes=image.sizes, cache_bytes=0 if cache and image.cached(cache) else image.total,
                expert_quant=image.quant, warnings=image.warnings, dense_bytes=image.dense_bytes,
                head_bytes=image.head, hc_bytes=hc,
                static_bytes=image.sizes['dense'] - image.skipped + image.dense_bytes + image.head + hc)


def prepare(path: Path, cache: Path) -> Path:
    m = ModelFile(str(path))
    image = _image(m, json.loads(m.read('meta')))
    if image is None:
        return path
    cache.mkdir(parents=True, exist_ok=True)
    hit = image.cached(cache)
    if hit:
        return hit
    if shutil.disk_usage(cache).free < image.total:
        raise ValueError(f'Ampere execution image requires {image.total} free bytes on the cache volume')
    target = cache / (image.key + '.basalt')
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        stage = Path(tmp) / 'image'
        for name in _ROW.union(image.parts, image.indexes).intersection(m.sections):
            _need(m.verify(name), name + ' checksum')
        image.write(stage)
        _need(_key(m) == image.key, 'source changed during conversion')
        # Atomic create without replacing another launcher's image or the source.
        try:
            os.link(stage, target)
        except FileExistsError:
            if not image.cached(cache):
                raise
        except OSError:
            if target.exists():
                if not image.cached(cache):
                    raise
            else:
                os.replace(stage, target)
    return target
