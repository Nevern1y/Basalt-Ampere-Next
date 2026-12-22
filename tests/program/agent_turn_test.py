"""Measure first non-empty SSE delta and exact reuse after interleaved tool results.

Run on a private, idle, single-slot test server. No agent, command or generated code
is executed. The fixture uses synthetic OpenAI tool history; only metrics and hashes
are printed. Compare identical invocations on separate fresh server processes.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import time
from typing import Any


def stream(port, model, messages):
    body = json.dumps(dict(model=model, stream=True, messages=messages, temperature=0,
                           enable_thinking=False, seed=42, max_tokens=32), ensure_ascii=False).encode()
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=240)
    result: dict[str, Any] = {'request': hashlib.sha256(body).hexdigest()}
    answer = []
    start = time.perf_counter()
    try:
        conn.request('POST', '/v1/chat/completions', body, {'Content-Type': 'application/json'})
        res = conn.getresponse()
        if res.status != 200:
            raise RuntimeError(f'HTTP {res.status}: {res.read(512)!r}')
        for line in res:
            if not line.startswith(b'data:'):
                continue
            if line[5:].strip() == b'[DONE]':
                break
            event = json.loads(line[5:])
            if 'error' in event:
                raise RuntimeError(event['error'])
            if not event.get('choices'):
                continue
            choice = event['choices'][0]
            delta = choice['delta']
            if 'ttft_ms' not in result and any(delta.get(k) for k in ('content', 'tool_calls', 'reasoning_content')):
                result['ttft_ms'] = round(1000 * (time.perf_counter() - start), 2)
            if delta.get('content'):
                if 'visible_ms' not in result:
                    result['visible_ms'] = round(1000 * (time.perf_counter() - start), 2)
                answer.append(delta['content'])
            if choice.get('finish_reason'):
                usage, tm = event['usage'], event['timings']
                result.update(finish=choice['finish_reason'], prompt=usage['prompt_tokens'],
                              reused=usage['prompt_tokens_details']['cached_tokens'], fresh=tm['prompt_n'],
                              prompt_ms=tm['prompt_ms'], generated=usage['completion_tokens'],
                              decode_ms=tm['predicted_ms'], decode_tps=tm['predicted_per_second'],
                              prefill_tps=tm['prompt_per_second'])
        else:
            raise RuntimeError('incomplete SSE response: missing [DONE]')
    finally:
        conn.close()
    text = ''.join(answer)
    result.update(answer=hashlib.sha256(text.encode()).hexdigest(), wall_ms=round(1000 * (time.perf_counter() - start), 2))
    return text, result


def tool_result(name, output):
    call = {'id': name, 'type': 'function', 'function': {'name': 'read_log', 'arguments': json.dumps({'job': name})}}
    return [{'role': 'assistant', 'content': None, 'tool_calls': [call]},
            {'role': 'tool', 'tool_call_id': name, 'content': output}]


def measure(port, model, lines, expect):
    def ask(label, msgs, code, minimum=0):
        text, row = stream(port, model, msgs)
        row['case'] = label
        row['ok'] = (text.strip() == code and row.get('finish') == 'stop'
                     and row['reused'] + row['fresh'] == row['prompt'] and row['reused'] >= minimum)
        print(json.dumps(row), flush=True)
        if not row['ok']:
            raise AssertionError(f'{label}: incorrect answer, counts or prefix')
        return row

    def user(s):
        return {'role': 'user', 'content': s}

    def branch(name, size, code):
        log = ''.join(f'build {i}: compiled module_{i % 29}.cpp, status=ok\n' for i in range(size))
        return [user(f'Job {name}. Return ONLY the digits of the latest RESULT from the tool. No other text.'),
                *tool_result(name, log + f'RESULT={code}')]

    ask('ordinary', [user('Compute 17+25. Reply only with the number.')], '42')
    main = branch('main', lines, '3729')
    cold = ask('log', main, '3729')
    prior = max(1, cold['prompt'] - 12) if expect else 0
    ask('repeat', main, '3729', prior)
    # Overlap clients, not GPU sessions. The single-slot scheduler chooses their order.
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(ask, name, branch(name, size, code), code)
                for name, size, code in [('test', lines // 2, '8164'), ('lint', 6, '5951')]]
        for job in jobs:
            job.result()
    # Replay the completed turn, rather than replacing its answer with a second
    # read_log call. The next tool result belongs to a new user request.
    next_turn = main + [{'role': 'assistant', 'content': '3729'},
                        user('Read the follow-up result. Return only the latest RESULT digits; no more tool calls.'),
                        *tool_result('follow', 'received test and lint output\nRESULT=6402')]
    turn = ask('after-tools', next_turn, '6402', prior)
    changed = next_turn[:-1] + [dict(next_turn[-1], content='changed command output\nRESULT=9013')]
    edit = ask('changed-result', changed, '9013', prior)
    if edit['reused'] >= min(turn['prompt'], edit['prompt']) - 6:
        raise AssertionError('reused a changed result')
    return cold, turn, edit


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=19940)
    parser.add_argument('--model', required=True, help='API model alias')
    parser.add_argument('--lines', type=int, default=640)
    parser.add_argument('--expect-reuse', action='store_true', help='require a full earlier turn after two intervening requests')
    args = parser.parse_args()
    if args.lines < 1:
        parser.error('--lines must be positive')
    measure(args.port, args.model, args.lines, args.expect_reuse)
