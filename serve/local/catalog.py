"""Resolve an explicit artifact before importing a runner. Never try another loader on failure."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from dataclasses import dataclass
from importlib import import_module

from serve.local import Problem

RUNNERS = {'basalt': 'basalt', 'gguf': 'llama', 'safetensors': 'transformers'}
SPLIT = re.compile(r'-(\d{5})-of-\d{5}\.gguf$', re.I)
BASALT_PART = re.compile(r'^(.*-)(\d{2,5})(\.basalt)$', re.I)


def runner(name):
    if name not in RUNNERS.values():
        raise Problem('backend_missing', 'Unknown backend')
    return import_module('serve.local.' + name)


def variants(folder: Path) -> list[Path]:
    """One entry per logical variant; shard zero/one represents its entire group."""
    out = []
    safe = []
    indexes = []
    files = {p.name.lower() for p in folder.iterdir()
             if not p.is_symlink() and not p.is_junction() and p.is_file()}
    for path in folder.iterdir():
        if path.is_symlink() or path.is_junction() or not path.is_file():
            continue
        suffix = path.suffix.lower()
        if path.name.endswith('.safetensors.index.json'):
            indexes.append(path)
        elif suffix == '.safetensors' and not re.search(r'-\d{5}-of-\d{5}', path.name):
            safe.append(path)
        elif suffix == '.gguf':
            match = SPLIT.search(path.name)
            if not match or int(match[1]) == 1:
                out.append(path)
        elif suffix == '.basalt':
            pm = BASALT_PART.match(path.name)
            if pm and int(pm.group(2)) > 1:
                p1 = f"{pm.group(1)}{'1'.zfill(len(pm.group(2)))}{pm.group(3)}".lower()
                if p1 in files:
                    continue
            out.append(path)
    if len(safe) + len(indexes) == 1:
        out.append(folder)
    else:
        out.extend(indexes)
        out.extend(safe)
    return sorted(out)


def select(path: Path, artifact: str | None = None) -> Path:
    path = path.expanduser().resolve()
    if artifact is not None:
        if not path.is_dir() or not artifact or (artifact != '.' and Path(artifact).name != artifact) or artifact == '..':
            raise Problem('invalid_artifact', '--artifact must name one item in the model directory')
        selected = (path / artifact).resolve()
        if not selected.is_relative_to(path):
            raise Problem('invalid_artifact', 'Artifact is outside the selected directory')
        path = selected
    if path.is_dir() and artifact != '.':
        candidates = variants(path)
        if len(candidates) > 1:
            names = ', '.join(str(p.relative_to(path)) for p in candidates[:32])
            raise Problem('ambiguous_artifact', f'Choose --artifact ({names}); . means the Safetensors directory')
        if candidates:
            return candidates[0]
        if not (path / 'config.json').is_file():
            raise Problem('unsupported_format', 'No model files found in the directory')
    if not (path.is_dir() or path.is_file()):
        raise Problem('invalid_artifact', 'Model not found; check --model or --artifact')
    return path


def identify(path: Path) -> str:
    if path.is_dir() or path.name.endswith('.safetensors.index.json'):
        return 'safetensors'
    with path.open('rb') as stream:
        header = stream.read(9)
    if header.startswith(b'BASALTMF'):
        return 'basalt'
    if header.startswith(b'GGUF'):
        return 'gguf'
    if path.suffix.lower() == '.safetensors' or (header[8:] == b'{' and 0 < int.from_bytes(header[:8], 'little') <= 100_000_000):
        return 'safetensors'
    if path.suffix.lower() in ('.basalt', '.gguf'):
        raise Problem('invalid_artifact', 'Invalid or truncated container header')
    raise Problem('unsupported_format', 'Expected BASALTMF, standalone GGUF or a Safetensors model directory')


def _features(args, backend):
    if backend == 'basalt':
        return
    native = ('expert_profile', 'kv', 'atx_activations', 'kv_resident', 'pool_workers', 'adapt_swaps', 'queue_cost', 'short_read',
              'resident_budget_gib', 'ram_reserve_mib')
    flags = [name for name in native if getattr(args, name) not in (None, '')]
    flags += [name for name in ('dense_prefill', 'dense_draft') if getattr(args, name, None)]
    flags += [name for name in ('dm_a3b', 'vram_value', 'q8_index', 'ampere_top8', 'no_branch_cache') if getattr(args, name)]
    if args.spec not in (None, 0):
        flags.append('spec')
    if args.vram_tier != 'auto':
        flags.append('vram_tier')
    if flags:
        raise Problem('unsupported_feature', f'{backend} does not implement ' + ', '.join('--' + f.replace('_', '-') for f in flags))


@dataclass(frozen=True)
class Selection:
    path: Path
    args: argparse.Namespace
    facts: dict

    @property
    def backend(self):
        return self.facts['backend']

    @property
    def state_key(self):
        # No alias in this key: changing an alias must never redirect a cache to different weights.
        facts = self.facts
        key = [facts[k] for k in ('backend', 'version', 'artifact_id', 'architecture', 'context')]
        key.extend([facts.get('kv'), facts.get('drafter'), facts.get('spec'), facts.get('profile_digest'),
                    facts.get('gpu_layers'), facts.get('flags'), self.args.max_running,
                    self.args.gpu, self.args.gpu_mode, self.args.gpu_share, self.args.scenario,
                    self.args.spec, self.args.kv_resident, self.args.vision, self.args.reproducible,
                    [d.get('uuid', d.get('name')) for d in facts['devices']]])
        return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:32]

    def refresh(self):
        # A changed free-memory reading may make a plan impossible, not silently reduce a promised limit.
        args = argparse.Namespace(**vars(self.args))
        args.max_context = self.facts['context']
        other = plan(self.path, args)
        if other.facts['artifact_id'] != self.facts['artifact_id'] or other.backend != self.backend:
            raise Problem('invalid_artifact', 'Artifact changed since registration; check and select it again')
        if [d.get('uuid') for d in self.facts['devices']] != [d.get('uuid') for d in other.facts['devices']]:
            raise Problem('unsupported_gpu', 'Available devices changed since registration; check and select the model again')
        other.facts['requested'] = self.facts['requested']
        return Selection(self.path, self.args, other.facts)


def plan(path: Path, options) -> Selection:
    args = argparse.Namespace(**vars(options))
    fmt = identify(path)
    backend = RUNNERS[fmt]
    if args.backend not in ('auto', backend):
        raise Problem('unsupported_format', f'{args.backend} cannot load {fmt}; select {backend}')
    _features(args, backend)
    args.model = str(path)
    args.alias = options.alias or (path.name if path.is_dir() else path.stem)
    try:
        facts = runner(backend).plan(path, args)
    except Problem as exc:
        exc.details = {'schema': 1, 'format': fmt, 'backend': backend, 'admitted': False, **(exc.details or {})}
        raise
    args.alias = options.alias or facts.get('name') or args.alias
    if not isinstance(args.alias, str) or not args.alias.strip() or not args.alias.isprintable() or args.alias.startswith('-'):
        raise Problem('invalid_artifact', 'Set an explicit printable --alias')
    if args.vision == 'on' and 'vision' not in facts['features']:
        raise Problem('unsupported_feature', 'Vision requires a supported processor/projector and backend')
    if fmt == 'basalt':
        facts.update(topology='moe' if facts['experts'] else 'dense')
    elif fmt == 'safetensors':
        facts.update(size_bytes=facts['weight_bytes'])
    facts.setdefault('slots', args.max_running or 1)
    facts.update(schema=1, estimate=True, requested=dict(context=args.max_context or None, slots=args.max_running,
                 spec=args.spec, kv_resident=args.kv_resident, vision=args.vision, gpu=args.gpu,
                 gpu_mode=args.gpu_mode, gpu_share=args.gpu_share))
    if facts['architecture'] == 'museglimmer' or args.kv is not None:
        facts['requested']['kv'] = args.kv
        if getattr(args, 'dense_prefill', None) is not None:
            facts['requested']['dense_prefill'] = args.dense_prefill
        if getattr(args, 'dense_draft', None):
            facts['requested']['dense_draft'] = args.dense_draft
        if 'atx_activations' in facts:
            facts['requested']['atx_activations'] = args.atx_activations
    facts.update(alias=args.alias, scenario=args.scenario, selection='explicit' if args.backend != 'auto' else 'auto',
                 reason=f'{fmt} container; {backend} implements its local execution path', alternatives=[])
    return Selection(path, args, facts)
