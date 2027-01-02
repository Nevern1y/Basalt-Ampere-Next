"""Local pack catalog. Only Basalt's v0.12 model adapters price weights, KV and split cards."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

from serve import ROOT
from serve.engine.modelfile import ModelFile
from serve.engine.vision import model_plan
from serve.local import Problem
from serve.models import chat_protocol, dialect_for

MIB = 1 << 20
CONTEXT = {'agent': 8192, 'interactive': 4096, 'benchmark': 4096, 'low-ram': 2048}
VERSION = (ROOT / 'version-rtx30.txt').read_text(encoding='ascii').strip()


def variant(arch, meta, sections):
    kv = meta.get('gguf_kv') or {}
    if arch == 'museglimmer':
        if kv.get('museglimmer.native_exl3'):
            return 'EXL3'
        tensors = meta.get('tensors') or {}
        if tensors.get('output.weight', {}).get('type_id') in (128, 129, 130, 131, 155, 157):
            return 'ATX Compact'
        if 'stq' in sections:
            return 'STQ_PAIR1'
        if kv.get('museglimmer.native_gguf'):
            return 'native GGUF'
        return 'MXFP8' if tensors.get('token_embd.weight', {}).get('type_id') == 46 else 'NVFP4'
    if arch in ('hy4flash', 'hy_v4_flash'):
        if (meta.get('hf_config') or {}).get('dfly_logit_correction_rank') == 128:
            return 'hy41flash + dfly21' if meta.get('dfly2') else 'hy41flash'
        return 'hy4flash + dfly2' if meta.get('dfly2') else 'hy4flash'
    return arch


def describe(path: Path) -> dict:
    mf = ModelFile(str(path))
    if 'meta' not in mf.sections or mf.section('meta')[1] > 256 * MIB or not mf.verify('meta'):
        raise Problem('invalid_artifact', 'Missing, oversized or corrupt Basalt metadata')
    meta = json.loads(mf.read('meta'))
    kv = meta.get('gguf_kv') or {}
    arch = kv.get('general.architecture') or meta.get('arch')
    if not arch:
        raise Problem('invalid_artifact', 'Missing Basalt architecture')
    if 'tokenizer/chat_template.jinja' in mf.sections and mf.section('tokenizer/chat_template.jinja')[1] > 8 * MIB:
        raise Problem('invalid_artifact', 'Oversized chat template')
    template = mf.read('tokenizer/chat_template.jinja').decode() if 'tokenizer/chat_template.jinja' in mf.sections else None
    dialect = dialect_for(arch, template, chat_protocol(kv))
    features = ['completion']
    if template or not dialect.uses_template_source:
        features.extend(['chat', 'responses', 'json_schema'])
        if dialect.caps.get('supports_tool_calls'):
            features.append('tools')
        if dialect.caps.get('supports_reasoning_effort') or dialect.reasoning_close:
            features.append('reasoning')
    if 'vision/mmproj' in mf.sections or (dialect.vision_layers_key and kv.get(dialect.vision_layers_key)):
        features.append('vision')
    identity = hashlib.sha256()
    for section, (_, size, checksum) in sorted(mf.sections.items()):
        identity.update(section.encode() + b'\0' + size.to_bytes(8, 'little') + checksum)
    return dict(backend='basalt', version=VERSION, architecture=arch, format=variant(arch, meta, mf.sections),
                name=meta.get('name') or kv.get('general.name') or path.stem, artifact_id=identity.hexdigest(),
                shards=len(mf.parts), size_bytes=mf.total_bytes, features=features, sections=mf.names(),
                context_limit=kv.get(f'{arch}.context_length'),
                draft_bytes=sum(t['bytes'] for name, t in (meta.get('tensors') or {}).items() if name.startswith('dflash.')))


def flags(args, context):
    words = ['--max-context', str(context)]
    for key in ('kv', 'kv_resident', 'spec', 'max_running', 'vram_reserve_mib', 'ram_reserve_mib',
                'resident_budget_gib', 'pool_workers', 'adapt_swaps', 'short_read'):
        value = getattr(args, key)
        if value is not None and not (key == 'short_read' and value == 'auto'):
            words.extend(['--' + key.replace('_', '-'), str(value)])
    for adapter in args.adapter:
        path, sep, suffix = adapter.partition(',')
        words.extend(['--adapter', str(Path(path).expanduser().resolve()) + sep + suffix])
    if args.expert_profile:
        words.extend(['--expert-profile', str(Path(args.expert_profile).expanduser().resolve())])
    if args.reproducible:
        words.append('--reproducible')
    return words


def placement(answer, args):
    memory = answer.get('memory')
    if not memory:
        raise Problem('unsupported_feature', answer.get('memory_reason') or 'Native --gpu-plan did not price this model')
    if memory['verdict'] == 'no':
        raise Problem(memory.get('refusal_code') or 'admission_refused', memory.get('why') or 'The requested settings do not fit', details={'memory': memory})
    if memory['verdict'] not in ('fits', 'ram'):
        raise Problem('invalid_artifact', 'Unknown memory verdict from --gpu-plan')
    cards = []
    if not answer['cards'] or len(answer['cards']) != len(memory['cards']):
        raise Problem('unsupported_gpu', 'Native GPU selection and memory plan disagree')
    for gpu, cost in zip(answer['cards'], memory['cards']):
        if gpu['visible'] != cost['visible']:
            raise Problem('unsupported_gpu', 'Memory plan does not follow the selected GPU order')
        if cost['free'] < (args.min_free_vram_mib or 0) * MIB:
            raise Problem('insufficient_vram', f"{gpu['name']}: less than the requested minimum free VRAM")
        cards.append(dict(name=gpu['name'], uuid=gpu['token'], free_mib=cost['free'] // MIB,
                          load_mib=(cost['used'] + MIB - 1) // MIB, reserve_mib=cost['reserve'] // MIB))
    host = memory['host']
    if host['available'] < max(host['total'], (args.min_free_ram_gib or 0) << 30):
        raise Problem('insufficient_ram', 'The requested settings exceed available host RAM')
    warnings = list(answer.get('notes', []))
    if answer.get('warning'):
        warnings.append(answer['warning'])
    if memory['verdict'] == 'ram':
        warnings.append('Selected expert or KV placement uses host memory.')
    return dict(devices=cards, gpu_mode=answer['mode'], spec=answer['spec'], context=memory['context'],
                kv=memory['kv'], host_mib=(host['total'] + MIB - 1) // MIB, experts=memory['experts']['total'],
                warnings=warnings, memory=memory)


def plan(path: Path, args) -> dict:
    if not args.engine_bin.is_file():
        raise Problem('backend_missing', f'Build or install Basalt first: {args.engine_bin}')
    try:
        info = describe(path)
        vision = args.vision != 'off' and 'vision' in info['features']
        if not vision and 'vision' in info['features']:
            info['features'].remove('vision')
        context = args.max_context or min(CONTEXT[args.scenario], info['context_limit'] or CONTEXT[args.scenario])

        def ask(size):
            words = flags(args, size)
            probe = ['--serve', *words, '--grammar', 'on']
            if vision:
                probe.append('--vision')
            try:
                return words, model_plan(str(args.engine_bin), str(path), args.gpu, probe, args.gpu_mode, args.gpu_share)
            except ValueError as exc:
                raise Problem('plan_failed', str(exc)) from exc

        words, answer = ask(context)
        memory = answer.get('memory') or {}
        if not args.max_context and memory.get('verdict') == 'no':
            fit = memory.get('largest_context', {}).get(memory['kv'], {}).get('starts', 0)
            if 0 < fit < context:
                words, answer = ask(fit)
        info.update(placement(answer, args), flags=words, vision=vision, admitted=True)
        if info['architecture'] == 'museglimmer' and info['draft_bytes'] and info['spec'] > 1:
            info['drafter'] = 'DFlash 2'
        return info
    except Problem:
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise Problem('invalid_artifact', str(exc)) from exc


def environment(path, args, plan):
    if plan['architecture'] == 'museglimmer' and 'stq' in plan['sections'] and os.getenv('BASALT_STQ_PROMPT_Q8') == '1':
        return {'BASALT_STQ_PROMPT_Q8': '1'}
    return {}


def command(path: Path, args, plan: dict, port: int) -> list[str]:
    words = [sys.executable, '-B', str(ROOT / 'serve/server.py'), '--model', str(path), '--alias', args.alias,
             '--engine-bin', str(args.engine_bin), '--host', '127.0.0.1', '--port', str(port), '--lazy', '--fit-max-tokens']
    for key in ('gpu', 'gpu_mode', 'gpu_share', 'min_free_vram_mib'):
        value = getattr(args, key)
        if value is not None:
            words.extend(['--' + key.replace('_', '-'), str(value)])
    if args.no_ui:
        words.append('--no-ui')
    if plan['vision']:
        words += ['--vision', 'dynamic']
    return words + plan['flags']
