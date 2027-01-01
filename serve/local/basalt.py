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
                            str(ROOT / 'bin'), os.environ.get('PATH', '')))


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
        layout = modelfile.checked_section(mf, 'experts.layout', 4 << 20)
        version = 0
        layers_seen: dict[int, dict] = {}
        e_lines: list[tuple[int, int, int, int, int, int]] = []
        for raw in layout.decode().splitlines():
            line = raw.strip()
            if not line:
                continue
            if line.startswith('#'):
                if line.startswith('# experts v'):
                    ver_tok = line[len('# experts v'):].split(':', 1)[0].split()[0]
                    if not ver_tok.isdigit():
                        raise ValueError('invalid experts.layout version header')
                    version = int(ver_tok)
                    if not 1 <= version <= 8 or layers_seen:
                        raise ValueError(f'unsupported experts.layout version v{version}')
                continue
            parts = line.split()
            if parts[0] == 'e':
                if version < 8 or len(parts) != 7:
                    raise ValueError('invalid experts.layout per-expert line')
                el, ex, gt, dt, ut, blob = map(int, parts[1:])
                if (not 0 <= el < pack['layers'] or not 0 <= ex < pack['experts'] or blob <= 0
                        or min(gt, dt, ut) < 0 or max(gt, dt, ut) > 255):
                    raise ValueError('invalid experts.layout per-expert entry')
                e_lines.append((el, ex, gt, dt, ut, blob))
                continue
            if version >= 7:
                if len(parts) < 6:
                    raise ValueError('experts.layout v7+ line missing up_type')
                layer, gate, down, offset, blob, up = map(int, parts[:6])
            else:
                if len(parts) < 5:
                    raise ValueError('invalid experts.layout layer line')
                layer, gate, down, offset, blob = map(int, parts[:5])
                up = gate
            if (layer in layers_seen or not 0 <= layer < pack['layers'] or blob <= 0 or offset < 0
                    or min(gate, up, down) < 0 or max(gate, up, down) > 255):
                raise ValueError('invalid experts.layout layer or extent')
            layers_seen[layer] = dict(gate=gate, up=up, down=down, offset=offset, max_blob=blob, e={})
            quants.update((gate, up, down))
        if not layers_seen:
            raise ValueError('empty expert layout')
        for el, ex, gt, dt, ut, blob in e_lines:
            rec = layers_seen.get(el)
            if rec is None:
                raise ValueError('experts.layout per-expert line before its layer line')
            if ex in rec['e'] or blob > rec['max_blob']:
                raise ValueError('duplicate or oversized per-expert entry in experts.layout')
            rec['e'][ex] = (gt, dt, ut, blob)
            quants.update((gt, ut, dt))
        sec_size = sizes.get('experts', 0)
        at = 0
        for layer in range(pack['layers']):
            rec = layers_seen.get(layer)
            if rec is None or rec['offset'] != at:
                raise ValueError('experts.layout layers missing or not contiguous')
            if rec['e']:
                if len(rec['e']) != pack['experts']:
                    raise ValueError('experts.layout missing per-expert entry')
                if max(b for _, _, _, b in rec['e'].values()) != rec['max_blob']:
                    raise ValueError('experts.layout layer max_blob mismatch')
                layer_bytes = sum(b for _, _, _, b in rec['e'].values())
            else:
                layer_bytes = pack['experts'] * rec['max_blob']
            if at + layer_bytes > sec_size:
                raise ValueError('experts.layout extends past experts section')
            largest_layer = max(largest_layer, layer_bytes)
            at += layer_bytes
        if at != sec_size:
            raise ValueError('experts.layout does not cover experts section')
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


def _check_precision(args, pack, adapter):
    # Reject options the selected backend cannot implement before probing any hardware.
    muse = pack['arch'] == 'museglimmer'
    qwen = (pack['arch'] == 'qwen35' and not pack.get('experts') and
            args.kv in ('fp16', 'rotated', 'rotated-lsa', 'hybrid-kvarn4', 'hybrid-kvarn7v6'))
    if args.kv is not None and (not (muse or qwen) or args.kv not in adapter['kv']):
        raise Problem('unsupported_feature', '--kv requires a native Muse Glimmer or dense Qwen adapter supporting this profile')
    prefill = getattr(args, 'dense_prefill', None)
    if prefill and (not muse or prefill not in pack.get('dense_prefill', ()) or args.atx_activations == 'int8'):
        raise Problem('unsupported_feature', '--dense-prefill requires an all-ATX target with A16 decoding')
    if args.atx_activations is not None and (not muse or args.atx_activations not in pack.get('atx_activations', ())):
        raise Problem('unsupported_feature', '--atx-activations requires a Muse Glimmer ATX pack and a compatible engine')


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
    _check_precision(args, pack, adapter)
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
    gpu = ['--gpu-plan', '--serve', *_gpu_args(args, cards)]
    first = _probe(path, args, gpu, env)
    _map_cards(cards, first, args)
    ram = psutil.virtual_memory()
    available = ram.available >> 20
    resources = {**sizes, 'experts.max_layer_bytes': largest_layer}
    result = admission.budget(args, pack, meta, resources, cards, available, modern, adapter, first)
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
    # Keep the solo path when the adapter already runs one session. An elastic pool may
    # otherwise open additional sessions not priced by this launcher's one-slot budget.
    if args.max_running is None and answer.get('slots', 1) > 1:
        result['flags'] += ['--max-running', '1']
        answer = _probe(path, args, [*gpu, *result['flags'], *extra], env)
    if answer['cards'] != first['cards'] or answer['max_context'] != result['context']:
        raise Problem('unsupported_feature', 'Native adapter did not preserve the requested devices or context')
    result['slots'] = answer.get('slots', args.max_running or 1)
    if (result['slots'] != (args.max_running or 1) or answer.get('vision', result['vision']) != result['vision']
            or (answer.get('kv') or 'adapter') != result['kv']):
        raise Problem('unsupported_feature', 'Native adapter changed the slot, vision or KV settings')
    if 'min_vram_reserve_mib' in first and answer.get('vram_reserve_mib') != cards[0]['reserve_mib']:
        raise Problem('unsupported_feature', 'Native adapter did not preserve the planned VRAM reserve')
    if answer.get('dense_prefill') != result.get('dense_prefill'):
        raise Problem('unsupported_feature', 'Native adapter did not confirm the planned --dense-prefill mode')
    if answer.get('atx_activations') != result.get('atx_activations'):
        raise Problem('unsupported_feature', 'Native adapter did not confirm the planned --atx-activations mode')
    if 'atx_activations' in result and (answer.get('drafter') or '') != result['drafter']:
        raise Problem('unsupported_feature', 'Native adapter did not confirm the planned DFlash 2 setting')
    if answer['spec'] != result['spec']:
        raise Problem('unsupported_feature', 'Speculation not supported for this pack or window; use --spec 0')
    if 'drafter' in answer:
        reported_drafter = answer['drafter'] or ''
        if result['spec'] >= 2:
            if reported_drafter and result['drafter'] not in ('', 'adapter') and reported_drafter != result['drafter']:
                raise Problem('unsupported_feature', 'Native adapter changed the drafter setting')
            result['drafter'] = reported_drafter or result['drafter']
        else:
            result['drafter'] = ''
    features.append('json_schema')
    requirements = dict(architecture=pack['arch'], quant=pack['quant'], context=result['context'], devices=cards,
                        host_mib=result['host_mib'], available_mib=available, estimate=True)
    if pack['arch'] == 'museglimmer':
        requirements.update((k, result[k]) for k in ('kv', 'atx_activations', 'spec', 'drafter') if k in result)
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
    if result['kv'] in ('rotated', 'rotated-lsa', 'fp16-lsa') or result['kv'].startswith('hybrid-kvarn'):
        warnings.append(f"Experimental {result['kv']} may change logits and tokens. Use fp16 for the original KV arithmetic.")
    if getattr(args, 'dense_draft', None) == 'auto' and result.get('drafter') == 'lookup':
        warnings.append('History only: loading DFlash 2 would reduce context or increase memory pressure.' if pack['dflash2']
                        else 'History only: this pack contains no DFlash 2 drafter.')
    if result.get('dense_prefill') == 'int8':
        warnings.append('INT8 gate/up on prompt tiles may change replies. Decode stays A16.')
    if result.get('atx_activations') == 'int8':
        warnings.append('ATX INT8 activations may produce different tokens from FP16.')
    if answer.get('lossy'):
        result['lossy'] = answer['lossy']
    if mf.is_manifest:
        result['external_section_bytes'] = sum(size for name, (_, size, _) in mf.sections.items() if mf.section_parts[name] > 1)
    if pack['arch'] == 'museglimmer' and modelfile.stq_prompt_q8(mf.sections):
        warnings.append('Experimental STQ INT8 prefill: extra VRAM per card, and tokens may differ from FP16.')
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
                size_bytes=mf.total_bytes, shards=1 if mf.is_manifest else mf.part_count,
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
             getattr(args, 'resident_budget_gib', None), getattr(args, 'ram_reserve_mib', None),
             [(d['uuid'], d['pci'], d['compute_cap'], d['total_mib']) for d in cards],
             stamp.st_size, stamp.st_mtime_ns, psutil.virtual_memory().total,
             psutil.cpu_count(False), psutil.cpu_count(), os.environ.get('PROCESSOR_IDENTIFIER')]
    key = hashlib.sha256(json.dumps(facts).encode()).hexdigest()
    env = {'PATH': _path(args), 'BASALT_RUNTIME_KEY': key, 'CUDA_VISIBLE_DEVICES': ','.join(c['uuid'] for c in cards)}
    if plan['architecture'] == 'museglimmer' and modelfile.stq_prompt_q8(plan['sections']):
        env['BASALT_STQ_PROMPT_Q8'] = '1'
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
