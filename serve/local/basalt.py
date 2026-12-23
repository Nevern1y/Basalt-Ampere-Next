"""Native registration without allocating weights. The adapter checks its own flags twice:
here for the public plan, and in the server with a fresh view of the selected hardware."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

import psutil

from serve import ROOT
from serve.config import scenario_flags, checked_sampling
from serve.engine import modelfile
from serve.engine.vision import check_gpu
from serve.local import Problem, devices
from serve.models import admission


def _path(args):
    return os.pathsep.join((str(ROOT / 'deps/nvidia/cuda_runtime/bin/x64'), str(args.engine_bin.parent),
                            str(ROOT / 'bin'), os.environ['PATH']))


def _probe(path, args, extra, env):
    try:
        run = subprocess.run([str(args.engine_bin), *extra, '--model', str(path)], env=env, capture_output=True,
                             encoding='utf-8', errors='replace', timeout=45)
    except (OSError, subprocess.SubprocessError) as exc:
        raise Problem('backend_missing', 'Cannot run the native Basalt binary; check the installation and CUDA runtime') from exc
    try:
        result = json.loads(run.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        error = next((s.partition('error: ')[2] for s in run.stderr.splitlines() if 'error: ' in s), '')
        if '--gpu-plan' in extra and error:
            raise Problem('unsupported_feature', error.replace(str(path), 'pack')) from None
        raise Problem('backend_missing', 'Install a matching native engine with --capabilities and --gpu-plan support') from None
    if run.returncode or not result.get('ok', True) or result.get('error'):
        reason = result.get('error') or 'Native probe refused this combination'
        raise Problem(result.get('code') or ('unsupported_gpu' if '--gpu-plan' in extra else 'incompatible_layout'),
                      reason.replace(str(path), 'pack'))
    return result


def _gpu_args(args, cards):
    # UUID mask is already in requested physical order. These are indices *inside* it.
    words = ['--gpu', ','.join(str(i) for i in range(len(cards)))]
    if args.gpu_mode:
        words.extend(('--gpu-mode', args.gpu_mode))
    if args.gpu_share:
        words.extend(('--gpu-share', args.gpu_share))
    return words


def _map_cards(cards, response, args):
    chosen = response['cards']
    if len(chosen) != len(cards) or (response['mode'] or None) != (args.gpu_mode or None):
        raise Problem('unsupported_gpu', 'The native GPU plan disagrees with the requested cards or mode')
    targets = set(re.findall(r'\d+', response['build_archs']))
    shares = response['shares']
    if not shares:
        shares = [max(1, c['free_mib']) for c in cards]
    if len(shares) != len(cards) or not all(math.isfinite(s) and s > 0 for s in shares):
        raise Problem('unsupported_gpu', 'Expected one positive GPU share per selected device')
    total = sum(shares)
    if not math.isfinite(total) or min(shares) / total < sys.float_info.min:
        raise Problem('unsupported_gpu', 'GPU shares cannot be represented by the engine')
    for i, (card, actual, weight) in enumerate(zip(cards, chosen, shares)):
        if actual['token'] != card['uuid'] or actual['smi'] != card['index'] or actual['visible'] != i:
            raise Problem('unsupported_gpu', 'Native GPU order differs from nvidia-smi; check CUDA_VISIBLE_DEVICES and NVML')
        cc = card['compute_cap'].replace('.', '')
        if cc not in targets:
            raise Problem('unsupported_gpu', f"GPU {card['index']} is sm_{cc}; installed targets: {response['build_archs']}")
        cap = card['total_mib']
        if args.vram_tier != 'auto':
            cap = min(cap, int(args.vram_tier) * 1024)
        card.update(cuda=i, share=weight / total, capacity_mib=cap,
                    role='stage' if args.gpu_mode == 'split' else 'peer' if i else 'main')


def _layout(mf, meta, pack, sizes):
    tensors = meta.get('tensors')
    if not isinstance(tensors, dict) or not tensors:
        raise ValueError('missing native tensor index')
    kinds = set()
    ranges = []
    for t in tensors.values():
        section = t.get('section', 'gguf')
        start, size = t['offset'], t['bytes']
        if (type(start) is not int or type(size) is not int or start < 0 or size <= 0 or start + size > sizes.get(section, 0)
                or not isinstance(t['shape'], list) or not 1 <= len(t['shape']) <= 4
                or any(type(d) is not int or not 0 < d < 2**63 for d in t['shape'])
                or math.prod(t['shape']) >= 2**63 or not isinstance(t['type'], str)):
            raise ValueError('invalid native tensor geometry or extent')
        kinds.add(t['type'])
        ranges.append((section, start, start + size))
    ranges.sort()
    prev, end = None, 0
    for section, start, stop in ranges:
        if section == prev and start < end:
            raise ValueError('overlapping native tensor ranges')
        prev, end = section, stop
    for name in ('dense.index', 'mtp/dense.index', 'mtp/experts.layout'):
        if name in sizes:
            modelfile.checked_section(mf, name, 8 << 20)
    quants = set()
    largest_layer = 0
    if pack['experts']:
        layout = modelfile.checked_section(mf, 'experts.layout', 1 << 20)
        seen = set()
        for line in layout.decode().splitlines():
            if not line.strip() or line.startswith('#'):
                continue
            layer, gate, down, offset, blob, *extra = map(int, line.split())
            if (layer in seen or not 0 <= layer < pack['layers'] or blob <= 0 or offset < 0
                    or offset + pack['experts'] * blob > sizes.get('experts', 0)):
                raise ValueError('invalid experts.layout layer or extent')
            seen.add(layer)
            largest_layer = max(largest_layer, pack['experts'] * blob)
            quants.update((gate, down, *extra))
        if not seen:
            raise ValueError('empty expert layout')
    return sorted(kinds), sorted(quants), largest_layer


def _profile(args, facts):
    key = facts['profile']
    if not key:
        return None, None
    if args.expert_profile:
        path = Path(args.expert_profile).expanduser().resolve()
    else:
        candidates = (root / (key + '.prof') for root in (ROOT / 'configs', ROOT / 'data/profiles'))
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            return None, None
    if not path.is_file() or not 20 < path.stat().st_size <= 8 << 20:
        raise Problem('incompatible_layout', 'Missing or invalid expert ranking; use a profile exported for this model')
    data = path.read_bytes()
    version, layers, experts, slots, count = struct.unpack_from('<5I', data)
    if (version != 1 or (layers, experts) != (facts['profile_layers'], facts['experts'])
            or not 0 < count <= min(slots, layers * experts) or len(data) < 20 + count * 4):
        raise Problem('incompatible_layout', 'Expert ranking does not match this pack; remove --expert-profile')
    seen = bytearray(layers * experts)
    for l, e in struct.iter_unpack('<HH', memoryview(data)[20:20 + count * 4]):
        if l >= layers or e >= experts or seen[l * experts + e]:
            raise Problem('incompatible_layout', 'Expert ranking has duplicate or out-of-range pairs')
        seen[l * experts + e] = 1
    return path, hashlib.sha256(data).hexdigest()


def _cold_profile(state, facts):
    """The segmented cache requires a complete order. Start evenly across layers
    when no frequency ranking was shipped, without claiming a measured prior."""
    layers, experts = facts['profile_layers'], facts['experts']
    count = layers * experts
    raw = bytearray(20 + 8 * count)
    struct.pack_into('<5I', raw, 0, 1, layers, experts, count, count)
    for rank in range(count):
        e, layer = divmod(rank, layers)
        struct.pack_into('<HH', raw, 20 + rank * 4, layer, e)
        struct.pack_into('<I', raw, 20 + (count + layer * experts + e) * 4, rank)
    directory = state / 'profiles'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (hashlib.sha256(raw).hexdigest() + '.prof')
    if not path.is_file() or path.read_bytes() != raw:
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            stage = Path(tmp) / 'cold'
            stage.write_bytes(raw)
            stage.replace(path)
    return path

def _plan(path, args):
    mf = modelfile.ModelFile(str(path))
    meta = modelfile.metadata(mf)
    env = dict(os.environ, PATH=_path(args))
    cap = _probe(path, args, ['--capabilities'], env)
    if cap.get('schema') != 1:
        raise Problem('backend_missing', 'Unsupported native capability schema; install a matching Basalt engine')
    pack = cap['pack']
    adapter = next((m for m in cap['models'] if m['arch'] == pack['arch'] and m['registered']), None)
    if not adapter:
        raise Problem('not_built', 'Install a Basalt build with this adapter registered')
    sizes = {k: v[1] for k, v in mf.sections.items()}
    kinds, quants, largest_layer = _layout(mf, meta, pack, sizes)
    dialect, tokenizer, features = admission.protocol(meta, modelfile.tokenizer_files(mf))
    checked_sampling(modelfile.sampling_defaults(meta))
    modern = None
    if any(k in sizes for k in ('dense_i8', 'head_i8', 'hc_fp8')):
        from tools.convert.modern import inspect_pack
        modern = inspect_pack(mf, meta, args.state / 'converted')
        if not modern:
            raise Problem('incompatible_layout', 'Unknown compressed pack layout')
        sizes = modern['section_bytes']
        root = next(p for p in (args.state, *args.state.parents) if p.exists())
        if modern['cache_bytes'] > shutil.disk_usage(root).free:
            raise Problem('insufficient_disk', f"Need {modern['cache_bytes']} additional bytes for converted weights under --state")
    try:
        check_gpu(args.gpu, args.gpu_mode, args.gpu_share)
    except ValueError as exc:
        raise Problem('unsupported_gpu', str(exc)) from exc
    cards = devices.select(args.gpu)
    if not cards:
        raise Problem('unsupported_gpu', 'Native Basalt needs a visible CUDA GPU')
    env['CUDA_VISIBLE_DEVICES'] = ','.join(c['uuid'] for c in cards)
    gpu = ['--gpu-plan', *_gpu_args(args, cards)]
    first = _probe(path, args, gpu, env)
    _map_cards(cards, first, args)
    ram = psutil.virtual_memory()
    available = ram.available >> 20
    resources = {**sizes, 'experts.max_layer_bytes': largest_layer}
    result = admission.budget(args, pack, meta, resources, cards, available, modern, adapter)
    result.update(experts=pack['experts'])
    profile, digest = _profile(args, result)
    cold = not profile and '--resident-experts' in result['flags']
    if cold and (max(result['profile_layers'], pack['experts']) > 65535 or result['profile_layers'] * pack['experts'] > 1_000_000):
        raise Problem('incompatible_layout', 'Too many expert pairs for a native routing order')
    extra = ['--expert-profile', str(profile)] if profile else []
    if result['vision']:
        features.append('vision')
        extra.append('--vision')
    scenario = scenario_flags(args.scenario, ram.total >> 20, available)
    for key, value in scenario.items():
        extra.extend(('--' + key, str(value)))
    extra.extend(('--grammar', 'on'))
    answer = _probe(path, args, [*gpu, *result['flags'], *extra], env)
    if answer['cards'] != first['cards'] or answer['max_context'] != result['context']:
        raise Problem('unsupported_feature', 'Native adapter did not preserve the requested devices or context')
    if answer['spec'] != (result['spec'] if result['spec'] >= 2 else 0):
        raise Problem('unsupported_feature', 'Speculation not supported for this pack or window; use --spec 0')
    features.append('json_schema')
    requirements = dict(architecture=pack['arch'], quant=pack['quant'], context=result['context'], devices=cards,
                        host_mib=result['host_mib'], available_mib=available, estimate=True)
    for card in cards:
        room = min(card['free_mib'], card['capacity_mib'])
        if card['load_mib'] > room:
            raise Problem('insufficient_vram', f"GPU {card['index']}: {card['load_mib']} MiB required, {room} available "
                          f"({card['load_mib'] - room} MiB short); reduce --max-context or --max-running, or use a smaller variant",
                          details=requirements)
    if result['host_mib'] > available:
        raise Problem('insufficient_ram', f"Need {result['host_mib']} MiB RAM; {available} available. Try --scenario low-ram or a shorter context",
                      details=requirements)
    warnings = list(answer.get('notes') or [])
    if answer.get('warning'):
        warnings.append(answer['warning'])
    if modern:
        warnings.extend(modern['warnings'])
    if pack['experts'] and len(quants) > 1:
        warnings.append('Mixed expert formats: the quant label denotes the predominant gate type, not every layer.')
    if cold:
        warnings.append('No matching profile; using a cold round-robin order across expert layers.')
    if 'chat' not in features:
        warnings.append('No chat template; use /v1/completions')
    warnings.append('Admission estimate only: CUDA workspace, graph capture and tier placement are finalized at load.')
    return dict(backend='basalt', format='basalt', architecture=pack['arch'], version=cap['version'],
                build_archs=cap['build_archs'], format_version=mf.version, name=meta.get('name') or pack['model'],
                adapter=adapter, mtp=pack['mtp'], dflash2=pack['dflash2'],
                artifact_id=modelfile.artifact_id(mf), layers=pack['layers'], width=pack['width'],
                quant=pack['quant'], tensor_types=kinds, expert_type_ids=quants, profile_digest=digest,
                ranking='cold' if cold else 'profile' if profile else 'file' if pack['experts'] else 'none',
                tokenizer=tokenizer, dialect=dialect, features=features, devices=cards, gpu_mode=args.gpu_mode or 'single',
                available_mib=available, warnings=warnings, conversion=bool(modern),
                cache_bytes=modern['cache_bytes'] if modern else 0, sections={k: v[1] for k, v in mf.sections.items()},
                runtime_sections=sizes if modern else None, max_expert_layer_bytes=largest_layer, **result)


def plan(path: Path, args: argparse.Namespace) -> dict:
    try:
        return _plan(path, args)
    except Problem:
        raise
    except ValueError as exc:
        reason = str(exc).replace(str(path), 'pack')
        if 'free VRAM' in reason:
            code = 'insufficient_vram'
        elif 'free RAM' in reason:
            code = 'insufficient_ram'
        elif reason.startswith('--'):
            code = 'unsupported_feature'
        else:
            code = 'incompatible_layout'
        raise Problem(code, reason) from exc
    except (OSError, AttributeError, KeyError, TypeError, ArithmeticError, struct.error, RecursionError) as exc:
        raise Problem('invalid_artifact', f'Invalid or incomplete native pack metadata ({type(exc).__name__})') from exc


def environment(path, args, plan) -> dict[str, str]:
    stamp = args.engine_bin.stat()
    cards = plan['devices']
    facts = ['basalt-v2', plan['artifact_id'], plan['version'], plan['architecture'], plan['dialect'],
             plan['gpu_mode'], args.gpu_share, plan['flags'], plan['vision'], plan['profile_digest'],
             args.scenario, args.vram_tier, args.min_free_ram_gib, args.min_free_vram_mib,
             [(d['uuid'], d['pci'], d['compute_cap'], d['total_mib']) for d in cards],
             stamp.st_size, stamp.st_mtime_ns, psutil.virtual_memory().total,
             psutil.cpu_count(False), psutil.cpu_count(), os.environ.get('PROCESSOR_IDENTIFIER')]
    key = hashlib.sha256(json.dumps(facts).encode()).hexdigest()
    env = {'PATH': _path(args), 'BASALT_RUNTIME_KEY': key, 'CUDA_VISIBLE_DEVICES': ','.join(c['uuid'] for c in cards)}
    if '--exp' in plan['flags'] and 'pool_auto=1' in plan['flags'][plan['flags'].index('--exp') + 1]:
        env['BASALT_POOL_KEY'] = key
    return env


def command(path: Path, args, plan: dict, port: int) -> list[str]:
    profile, digest = _profile(args, plan)
    if digest != plan['profile_digest']:
        raise Problem('invalid_artifact', 'Expert profile changed after preflight')
    if plan['ranking'] == 'cold':
        profile = _cold_profile(args.state, plan)
    if plan['conversion'] and not args.inspect:
        from tools.convert.modern import prepare
        try:
            path = prepare(path, args.state / 'converted')
        except (OSError, ValueError) as exc:
            raise Problem('incompatible_layout', f'Cannot prepare native runtime weights: {exc}') from exc
    cards = plan['devices']
    words = [sys.executable, '-B', str(ROOT / 'serve/server.py'), '--model', str(path), '--alias', args.alias,
             '--engine-bin', str(args.engine_bin), '--host', '127.0.0.1', '--port', str(port), '--lazy',
             '--scenario', args.scenario, *_gpu_args(args, cards), '--fit-max-tokens',
             '--min-free-vram-mib', str(cards[0]['load_mib']), '--min-free-ram-mib', str(plan['host_mib'])]
    if profile:
        words += ['--expert-profile', str(profile)]
    if plan['vision']:
        words += ['--vision', 'dynamic']
    return words + plan['flags']
