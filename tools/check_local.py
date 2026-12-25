"""Exercise a running loopback server. No model files, generated text, aliases or paths in the report."""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import time


def request(port, path, body=None, *, headers=None):
    client = http.client.HTTPConnection('127.0.0.1', port, timeout=1800)
    try:
        client.request('GET' if body is None else 'POST', path, json.dumps(body).encode() if body is not None else None,
                       headers or {'Content-Type': 'application/json'})
        return client.getresponse()
    finally:
        client.close()


def call(port, path, body=None):
    with request(port, path, body) as response:
        raw = response.read()
        try:
            result = json.loads(raw)
        except ValueError:
            raise RuntimeError(f'{path}: HTTP {response.status}: non-JSON response') from None
        if response.status != 200:
            raise RuntimeError(f"{path}: HTTP {response.status}: {result.get('error', {}).get('code', 'server error')}")
        return result


def completion(port, alias, chat, tokens, *, headers=None, prompt=None):
    if prompt is None:
        prompt = 'Which ocean borders the western coast of Peru? Respond in one sentence.' if chat else 'The Pacific Ocean is'
    body: dict = dict(model=alias, temperature=0, max_tokens=tokens, seed=42, stream=True, stream_options={'include_usage': True})
    if chat:
        body['messages'] = [{'role': 'user', 'content': prompt}]
    else:
        body['prompt'] = prompt
    path = '/v1/chat/completions' if chat else '/v1/completions'
    started = time.perf_counter()
    first = usage = reason = None
    digest = hashlib.sha256()
    timings = {}
    last = None
    gaps = []
    with request(port, path, body, headers=headers) as response:
        if response.status != 200:
            raise RuntimeError(f'Generation refused: HTTP {response.status}')
        for line in response:
            if not line.startswith(b'data:'):
                continue
            raw = line[5:].strip()
            if raw == b'[DONE]':
                break
            event = json.loads(raw)
            if event.get('error') or event.get('model', alias) != alias:
                raise RuntimeError('SSE error or wrong model')
            usage = event.get('usage') or usage
            timings = event.get('timings') or timings
            for choice in event.get('choices', []):
                delta = choice.get('delta') or {}
                parts = [choice.get('text'), delta.get('reasoning_content'), delta.get('content')]
                text = ''.join(p for p in parts if p)
                reason = choice.get('finish_reason') or reason
                if text:
                    now = time.perf_counter()
                    if last is None:
                        first = now
                    else:
                        gaps.append(1000 * (now - last))
                    last = now
                    digest.update(text.encode())
        else:
            raise RuntimeError('SSE connection ended without [DONE]')
    if not first or not usage or not reason or not 0 < usage['completion_tokens'] <= tokens:
        raise RuntimeError('Missing output, finish reason or usage, or token limit exceeded')
    elapsed = time.perf_counter() - started
    gaps.sort()
    return dict(ttft_ms=round(1000 * (first - started), 2), total_ms=round(1000 * elapsed, 2),
                sse_gaps=len(gaps), gap_p95_ms=round(gaps[(95 * len(gaps) - 1) // 100], 3) if gaps else None,
                gap_max_ms=round(gaps[-1], 3) if gaps else None,
                accepted=usage['completion_tokens'], prompt=usage['prompt_tokens'], finish=reason, output_sha256=digest.hexdigest(),
                timings={k: timings[k] for k in ('prompt_ms', 'prompt_n', 'cache_n', 'predicted_ms', 'predicted_n') if k in timings})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=19940)
    parser.add_argument('--tokens', type=int, default=64)
    parser.add_argument('--unload', action='store_true')
    args = parser.parse_args()
    health = call(args.port, '/health')
    alias = health['model']
    if not alias or alias not in [m['id'] for m in call(args.port, '/v1/models')['data']]:
        raise RuntimeError('No registered model')
    plan = call(args.port, '/v1/status')['local']['plan']
    report = {k: plan[k] for k in ('backend', 'version', 'format', 'architecture', 'context', 'features', 'shards')}
    report['devices'] = [{k: d[k] for k in ('name', 'compute_cap', 'load_mib', 'reserve_mib', 'share') if k in d}
                         for d in plan['devices']]
    report['initially_loaded'] = health['loaded']
    start = time.perf_counter()
    if not call(args.port, '/v1/load', {'model': alias})['loaded']:
        raise RuntimeError('Load did not complete')
    report['load_ms'] = round(1000 * (time.perf_counter() - start), 2)
    report['requests'] = [completion(args.port, alias, 'chat' in plan['features'], args.tokens) for _ in range(2)]
    if args.unload:
        if call(args.port, '/v1/unload', {'model': alias})['loaded'] or call(args.port, '/health')['loaded']:
            raise RuntimeError('Unload did not complete')
        report['unloaded'] = True
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
