"""Measure one local client. No telemetry, prompt logging or tool execution."""
import argparse
from collections import Counter
import http.client
import json
from pathlib import Path
from statistics import median
import time

PROMPTS = json.loads((Path(__file__).parent / 'benchmarks/prompts.json').read_text(encoding='utf-8'))
SUITES = {
    'core': ('python cpp typescript ru reasoning json tool sample copy python', (128,)),
    'code': ('python cpp typescript javascript rust csharp sql powershell bash html debug copy', (160,)),
    'long': ('long', (16, 32, 64, 128, 256, 512, 1024, 2048)),
}


def request_body(name, model, limit):
    messages = [{'role': 'user', 'content': PROMPTS[name]}]
    data: dict[str, object] = dict(model=model, messages=messages, temperature=0, seed=42,
                                   enable_thinking=name == 'reasoning', max_tokens=limit)
    if name == 'sample':
        data.update(temperature=.6, top_k=20, top_p=.9, min_p=.05,
                    frequency_penalty=.2, presence_penalty=.1)
    if name == 'tool':
        params = {'type': 'object', 'properties': {'n': {'type': 'integer'}},
                  'required': ['n'], 'additionalProperties': False}
        tool = {'type': 'function', 'function': {'name': 'inspect_job', 'description': 'Read a job number',
                                                 'parameters': params}}
        data.update(tools=[tool], tool_choice='required', parallel_tool_calls=True)
    return json.dumps(dict(data, stream=True), ensure_ascii=False).encode()


def measure(port, body):
    client = http.client.HTTPConnection('127.0.0.1', port, timeout=600)
    started = time.perf_counter()
    first = None
    result = None
    try:
        client.request('POST', '/v1/chat/completions', body, {'Content-Type': 'application/json'})
        response = client.getresponse()
        if response.status != 200:
            raise RuntimeError(f'HTTP {response.status}: check the server log and model alias')
        for line in response:
            if not line.startswith(b'data:'):
                continue
            if line[5:].strip() == b'[DONE]':
                break
            event = json.loads(line[5:])
            if 'error' in event:
                raise RuntimeError('Inference failed. Check the server log.')
            if not event.get('choices'):
                continue
            choice = event['choices'][0]
            delta = choice.get('delta', {})
            if first is None and any(delta.get(k) for k in ('content', 'reasoning_content', 'tool_calls')):
                first = 1000 * (time.perf_counter() - started)
            if choice.get('finish_reason'):
                t = event['timings']
                result = event['usage']['completion_tokens'], t['predicted_ms'], t['prompt_n'], t['cache_n']
        else:
            raise RuntimeError('Incomplete SSE stream: missing [DONE]')
        if first is None or result is None or result[0] < 1 or result[1] <= 0:
            raise RuntimeError('No usable completion or Basalt timings')
        return (*result, first)
    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='local', help='API alias, not a file path')
    parser.add_argument('--port', type=int, default=19940)
    parser.add_argument('--suite', choices=SUITES, default='core')
    args = parser.parse_args()
    tasks, limits = SUITES[args.suite]
    print(f'{args.suite} | one client | seed 42 | server-side decode, excludes prefill')
    print('task                tokens    tok/s   TTFT ms    fresh   reused')
    tokens, elapsed = 0, 0.0
    ttfts = []
    for limit in limits:
        seen = Counter()
        for name in tasks.split():
            seen[name] += 1
            label = f'{name}-{limit}' + (f'#{seen[name]}' if seen[name] > 1 else '')
            n, ms, fresh, reused, first = measure(args.port, request_body(name, args.model, limit))
            print(f'{label:19} {n:6} {1000*n/ms:8.2f} {first:9.1f} {fresh:8} {reused:8}', flush=True)
            tokens += n
            elapsed += ms
            ttfts.append(first)
    print(f'{tokens} completion tokens / {elapsed/1000:.4f} s = {1000*tokens/elapsed:.2f} tok/s'
          f' | median TTFT {median(ttfts):.1f} ms')


if __name__ == '__main__':
    try:
        main()
    except ConnectionRefusedError:
        raise SystemExit('Start Basalt Ampere Next with --alias local first, or check --port.')
