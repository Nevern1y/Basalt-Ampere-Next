"""Local standalone GGUF: pinned llama.cpp graph planning and an isolated text API."""
import argparse
from pathlib import Path
import re
import subprocess

import psutil

from serve.local import Problem, devices, gguf
from serve.local.llama_runtime import VERSION, binary, environment, has_cuda, install


def _flags(path, facts):
    names = ','.join(f'CUDA{i}' for i in range(len(facts["devices"])))
    flags = ['--model', str(path.absolute()), '--offline', '--device', names or 'none',
             '--gpu-layers', str(facts['gpu_layers']), '--fit', 'off', '--load-mode', 'mmap', '--no-repack',
             '--ctx-size', str(facts['context'] * facts['slots']), '--parallel', str(facts['slots']),
             '--batch-size', '512', '--ubatch-size', '256', '--log-colors', 'off']
    if facts['shares']:
        flags.extend(['--split-mode', 'layer', '--tensor-split', ','.join(map(str, facts['shares']))])
    return flags


def _estimate(exe, path, facts):
    # This tool uses llama_model_params.no_alloc: run the installed loader's actual
    # tokenizer, tensor compatibility and compute graph checks, without reading weights.
    cards = facts['devices']
    try:
        result = subprocess.run([str(exe), *_flags(path, facts), '--fit-print', 'on', '-lv', '1'],
                                env=environment(cards), cwd=exe.parent, capture_output=True, timeout=45)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise Problem('backend_missing', 'Cannot run the pinned llama.cpp estimator. Check runtime libraries.') from exc
    if result.returncode:
        err = result.stderr.lower()
        if b'unknown model architecture' in err:
            raise Problem('unsupported_arch', f'llama.cpp {VERSION} does not implement {facts["architecture"]}. Choose a compatible GGUF.')
        if b'tokenizer' in err or b'vocab' in err:
            raise Problem('incompatible_layout', 'llama.cpp rejected the embedded tokenizer. Check the GGUF conversion.')
        if cards and (b'device' in err or b'cuda' in err):
            raise Problem('unsupported_gpu', 'Cannot plan on the selected CUDA devices; check driver and CUDA 13.5 libraries or select --gpu cpu.')
        raise Problem('incompatible_layout', f'llama.cpp {VERSION} rejected this GGUF layout or graph. Check architecture, shapes, tokenizer and quant.')
    rows = {}
    for line in result.stdout.splitlines():
        match = re.fullmatch(rb'(Host|CUDA[0-9]+) (\d+) (\d+) (\d+) *', line)
        if match:
            rows[match[1].decode()] = dict(zip(('weights_mib', 'kv_mib', 'compute_mib'), map(int, match.groups()[1:])))
    if set(rows) != {'Host', *(f'CUDA{i}' for i in range(len(cards)))}:
        raise Problem('unsupported_gpu' if cards else 'backend_missing', 'llama.cpp could not estimate the selected devices. Check installation and CUDA visibility.')
    host = rows['Host']
    # Allow for vocab/index, HTTP, staging, allocator rounding and OS headroom.
    facts.update(host=host, host_mib=sum(host.values()) + 768 + facts['tokenizer']['vocab'] // 512)
    for i, card in enumerate(cards):
        values = rows[f'CUDA{i}']
        card.update(values, load_mib=sum(values.values()) + 512 + card['reserve_mib'])


def _placement(path, args, facts):
    cards = facts['devices']
    exe = binary(args.components, bool(cards), 'llama-fit-params')
    low, high = 0, facts['geometry']['block_count'] + 1 if cards else 0
    best = None
    while True:
        # Prefer full GPU. If it won't fit, binary-search exact layer counts;
        # never let server auto-fitting change the plan on startup.
        n = high if low == 0 and best is None else (low + high) // 2
        facts['gpu_layers'] = n
        _estimate(exe, path, facts)
        short = [c for c in cards if c['load_mib'] > c['free_mib']]
        if not short:
            if n == high:
                return True
            best = (n, facts['host'], facts['host_mib'], [c.copy() for c in cards])
            low = n + 1
        else:
            high = n - 1
            low = max(low, 1)
        if high < low:
            if best:
                facts['gpu_layers'], facts['host'], facts['host_mib'], facts['devices'] = best
                return True
            return False


def plan(path: Path, args: argparse.Namespace) -> dict:
    facts = gguf.inspect(path)
    if args.gpu_mode:
        raise Problem('unsupported_feature', 'Basalt peer/split modes do not apply to llama.cpp. Use --gpu and optional --gpu-share for layer placement.')
    if ',' in args.alias:
        raise Problem('invalid_artifact', 'Use a single --alias without commas.')
    if args.gpu is None and not has_cuda(args.components):
        cards = []
    else:
        cards = devices.select(args.gpu)
    if args.vram_reserve_mib is not None and args.vram_reserve_mib < 0:
        raise Problem('unsupported_feature', 'Set a nonnegative --vram-reserve-mib.')
    shares = [max(1, d['free_mib']) for d in cards] if len(cards) > 1 else []
    if args.gpu_share is not None:
        parts = args.gpu_share.split(',')
        if len(cards) < 2 or len(parts) != len(cards) or any(not re.fullmatch('[1-9][0-9]{0,5}', s) for s in parts):
            raise Problem('unsupported_gpu', 'Use one positive integer share per selected GPU, e.g. --gpu 1,0 --gpu-share 3,1.')
        shares = list(map(int, parts))
    for card in cards:
        card['reserve_mib'] = args.vram_reserve_mib if args.vram_reserve_mib is not None else 768
        if not 0 <= card['reserve_mib'] < card['total_mib']:
            raise Problem('insufficient_vram', f"GPU {card['index']} reserve must be below {card['total_mib']} MiB.")
        if card['free_mib'] < (args.min_free_vram_mib or 0):
            raise Problem('insufficient_vram', f'GPU {card["index"]} has only {card["free_mib"]} MiB free; below requested minimum.')
    if not cards and (args.min_free_vram_mib or args.vram_reserve_mib):
        raise Problem('unsupported_gpu', 'VRAM settings require a CUDA device.')
    limit = facts['geometry']['context_length']
    slots = args.max_running or 1
    cap = {'agent': 8192, 'interactive': 4096, 'benchmark': 4096, 'low-ram': 2048}[args.scenario]
    context = args.max_context or min(limit, cap)
    if not 0 < context <= limit or context * slots >= 2**31:
        raise Problem('unsupported_feature', f'Set --max-context between 1 and the model limit ({limit}) and reduce slots if necessary.')
    warnings = ['Graph estimate plus headroom; final allocation and generation are not yet verified.']
    if not facts['chat_template']:
        warnings.append('No embedded chat template: use /v1/completions with a text prompt.')
    facts.update(backend='llama', version=VERSION, context=context, devices=cards, shares=shares,
                 slots=slots, warnings=warnings, spec=0)
    available = psutil.virtual_memory().available >> 20
    minimum = (args.min_free_ram_gib or 0) * 1024
    while True:
        if not _placement(path, args, facts):
            if args.gpu is not None or args.vram_reserve_mib or args.min_free_vram_mib:
                card = max(facts['devices'], key=lambda c: c['load_mib'] - c['free_mib'])
                raise Problem('insufficient_vram', f'GPU {card["index"]} short by {card["load_mib"] - card["free_mib"]} MiB even with partial offload. Reduce context or use --gpu cpu.')
            warnings.append('Insufficient VRAM for one layer; planning CPU execution.')
            facts.update(devices=[], shares=[])
            continue
        needed = max(minimum, facts['host_mib'])
        if needed <= available:
            break
        if args.max_context or facts['context'] <= 512 or minimum > available:
            raise Problem('insufficient_ram', f'Need {needed} MiB free RAM; available {available} MiB. Free memory or reduce context, slots or model size.',
                          details=dict(architecture=facts['architecture'], host_mib=needed, available_mib=available,
                                       devices=facts['devices'], context=facts['context'], estimate=True))
        facts['context'] //= 2
    if facts['devices'] and facts['gpu_layers'] <= facts['geometry']['block_count']:
        warnings.append('Partial offload: some model weights remain on the CPU.')
    facts['placement'] = 'cuda-layer' if facts['devices'] else 'cpu'
    return facts


def command(path: Path, args: argparse.Namespace, plan: dict, port: int) -> list[str]:
    exe = binary(args.components, bool(plan['devices']), 'llama-server')
    flags = [str(exe), *_flags(path, plan), '--host', '127.0.0.1', '--port', str(port), '--alias', args.alias,
             '--no-ui', '--no-ui-mcp-proxy', '--no-agent', '--no-slots', '--cors-origins', 'localhost',
             '--no-mmproj', '--jinja' if plan['chat_template'] else '--no-jinja', '--no-context-shift',
             '--cache-ram', '0', '--ctx-checkpoints', '0',
             '--spec-type', 'none', '--no-kv-unified', '--log-verbosity', '1']
    if args.reproducible or args.scenario == 'benchmark':
        flags += ['--no-cache-prompt', '--seed', '0']
    return flags


def _text_messages(messages):
    if not isinstance(messages, list) or not messages:
        return False
    for msg in messages:
        if not isinstance(msg, dict) or set(msg) - {'role', 'content', 'name', 'type'}:
            return False
        if msg.get('role') not in ('user', 'system', 'assistant', 'developer') or msg.get('type', 'message') != 'message':
            return False
        content = msg.get('content')
        if isinstance(content, str):
            continue
        if not isinstance(content, list) or not all(isinstance(part, dict) and set(part) == {'type', 'text'} and
                part['type'] in ('text', 'input_text', 'output_text') and isinstance(part['text'], str) for part in content):
            return False
    return True


def _schema(value, depth=0):
    if depth > 32:
        raise Problem('invalid_request', 'Schema nesting exceeds 32 levels.')
    if isinstance(value, dict):
        for key, child in value.items():
            if key in ('$ref', '$dynamicRef', '$recursiveRef') and not (isinstance(child, str) and child.startswith('#/')):
                raise Problem('unsupported_feature', 'Only local JSON Schema references are supported.')
            _schema(child, depth + 1)
    elif isinstance(value, list):
        for child in value:
            _schema(child, depth + 1)


def validate_request(path: str, body: dict, facts: dict) -> None:
    allowed = {'model', 'stream', 'stream_options', 'temperature', 'top_p', 'top_k', 'min_p', 'seed', 'stop',
               'presence_penalty', 'frequency_penalty', 'repeat_penalty', 'logprobs', 'top_logprobs', 'user', 'n'}
    if path == '/v1/responses':
        allowed.update(('input', 'instructions', 'max_output_tokens', 'text', 'store'))
        valid = (isinstance(body.get('input'), str) or _text_messages(body.get('input'))) and not body.get('store')
        valid = valid and isinstance(body.get('instructions', ''), str)
        _schema(body.get('text'))
    elif path == '/v1/chat/completions':
        allowed.update(('messages', 'max_tokens', 'max_completion_tokens', 'response_format'))
        valid = _text_messages(body.get('messages'))
        _schema(body.get('response_format'))
    else:
        allowed.update(('prompt', 'max_tokens'))
        valid = path == '/v1/completions' and isinstance(body.get('prompt'), str)
    for key in ('max_tokens', 'max_completion_tokens', 'max_output_tokens'):
        if key in body and (type(body[key]) is not int or not 0 < body[key] <= facts['context']):
            raise Problem('invalid_request', f'{key} must be a positive integer within the model context.')
    if 'stream' in body and not isinstance(body['stream'], bool):
        raise Problem('invalid_request', 'stream must be boolean.')
    if not valid or body.get('n', 1) != 1:
        raise Problem('unsupported_feature', 'llama.cpp accepts a single text request without media, tools or stored state.')
    if set(body) - allowed:
        raise Problem('unsupported_feature', 'Unsupported llama.cpp request fields. Use standard text completion options.')
