"""Compare sampled execution-image rows to the original pack without using converter code or NumPy."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

from model_file import HEADER_BYTES, ModelFile


def read_at(pack, section, offset, size):
    fpath, base, limit = pack.section_location(section)
    if offset < 0 or size < 0 or offset + size > limit:
        raise ValueError(f'{section}: out of bounds')
    with open(fpath, 'rb') as stream:
        stream.seek(base + offset)
        result = stream.read(size)
    if len(result) != size:
        raise ValueError(f'{section}: truncated')
    return result


def rounded(value):
    if not math.isfinite(value):
        raise ValueError('non-finite BF16 weight')
    bits, = struct.unpack('<I', struct.pack('<f', value))
    hi, lo = divmod(bits, 65536)
    return struct.pack('<H', hi + (lo > 32768 or lo == 32768 and hi % 2))


def e4m3(code):
    exponent, fraction = divmod(code & 127, 8)
    if exponent == 15 and fraction == 7:
        raise ValueError('non-finite HC code')
    magnitude = (1 + fraction / 8) * 2 ** (exponent - 7) if exponent else fraction / 512
    return -magnitude if code & 128 else magnitude


def sample(count):
    if count <= 0:
        raise ValueError('empty matrix')
    return sorted({0, count // 2, count - 1})


def verify(source, image, full):
    original, runtime = ModelFile(str(source)), ModelFile(str(image))
    a, b = (json.loads(pack.read('meta')) for pack in (original, runtime))
    counts = {}
    if original.sections['experts'][1:] != runtime.sections['experts'][1:]:
        raise ValueError('expert section digest or size changed')
    if runtime.version == 3:
        exp_path = Path(runtime.section_location('experts')[0]).resolve()
        orig_exp_path = Path(original.section_location('experts')[0]).resolve()
        if exp_path != orig_exp_path:
            raise ValueError(f'expected zero-copy experts reference to {orig_exp_path}, got {exp_path}')
    if full:
        for pack in (original, runtime):
            for name in pack.sections:
                if not pack.verify(name):
                    raise ValueError(f'failed section SHA-256: {name}')
    with source.open('rb') as f:
        identity = hashlib.sha256(f.read(HEADER_BYTES)).hexdigest()
        for section in ('dense_i8', 'head_i8'):
            if section not in a or section not in original.sections:
                continue
            matrices = a[section]['tensors'] if section == 'dense_i8' else {'output.weight': a[section]}
            for key, rec in matrices.items():
                if '.indexer.' in key:  # Uses the existing BF16 copy, not the INT8 variant.
                    continue
                cols = rec['in']
                dst = b['tensors'][key]
                dst_sec = dst.get('section', 'gguf')
                if dst['type_id'] != 218 or cols % 32:
                    raise ValueError(f'{key}: unexpected row encoding')
                for row in sample(rec['out']):
                    scale = read_at(original, section, rec['scales_offset'] + 4 * row, 4)
                    codes = read_at(original, section, rec.get('offset', 0) + row * cols, cols)
                    length = cols // 32 * 36
                    actual = read_at(runtime, dst_sec, dst['offset'] + row * length, length)
                    if actual != b''.join(scale + codes[i:i + 32] for i in range(0, cols, 32)):
                        raise ValueError(f'{key}: scale or code mismatch at row {row}')
                    counts[section] = counts.get(section, 0) + cols
        for section in ('dense', 'mtp/dense'):
            if 'hc_fp8' not in a or section not in runtime.sections:
                continue
            rows = runtime.read(section + '.index').decode('ascii').splitlines()
            offsets = {parts[0]: int(parts[3 if section == 'dense' else 4]) for line in rows
                       if line and not line.startswith('#') for parts in [line.split()]}
            for key, rec in a['hc_fp8']['tensors'].items():
                if key.startswith('mtp.') != (section == 'mtp/dense'):
                    continue
                cols = rec['cols']
                start = offsets[key.removeprefix('mtp.')]
                for row in sample(rec['rows']):
                    raw = read_at(original, 'hc_fp8', rec['scales'] + 2 * row, 2)
                    scale, = struct.unpack('<f', b'\0\0' + raw)
                    codes = read_at(original, 'hc_fp8', rec['codes'] + row * cols, cols)
                    actual = read_at(runtime, section, start + row * cols * 2, cols * 2)
                    if actual != b''.join(rounded(e4m3(code) * scale) for code in codes):
                        raise ValueError(f'{key}: HC mismatch at row {row}')
                    counts[section] = counts.get(section, 0) + cols
        for key, rec in a.get('dflash2', {}).get('tensors', {}).items():
            if rec.get('type') != 'Q8_0':
                continue
            for i in sample(rec['bytes'] // 34):
                raw = read_at(original, 'dflash2', rec['offset'] + 34 * i, 34)
                scale, *codes = struct.unpack('<e32b', raw)
                offset = b['dflash2']['tensors'][key]['offset'] + i * 64
                if read_at(runtime, 'dflash2', offset, 64) != b''.join(rounded(x * scale) for x in codes):
                    raise ValueError(f'{key}: draft mismatch at block {i}')
                counts['draft'] = counts.get('draft', 0) + 32
    if not counts:
        raise ValueError('No converted tensors to compare')
    return dict(source_header_sha256=identity, exact_sample_counts=counts, verified_all_section_digests=full,
                runtime_version=runtime.version)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('image', type=Path)
    parser.add_argument('--full', action='store_true', help='also recompute every section SHA-256 in both packs')
    args = parser.parse_args()
    print(json.dumps(verify(args.source, args.image, args.full), indent=2))
