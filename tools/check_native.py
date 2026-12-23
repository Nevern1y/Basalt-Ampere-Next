"""Run local, synthetic native regression cases. Never execute a model-suggested tool or print model text."""
import argparse
import base64
import hashlib
import io
import json
import re
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'deps'), str(ROOT)]
from PIL import Image
from tools.check_local import call, request


def check(ok, what):
    if not ok:
        raise RuntimeError(what)


def image(color):
    buf = io.BytesIO()
    Image.new('RGB', (224, 224), color).save(buf, 'PNG')
    return {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=19940)
    parser.add_argument('--repeat', type=int, default=1024, help='number of filler lines in the retrieval case')
    args = parser.parse_args()
    port = args.port
    health = call(port, '/health')
    alias = health['model']
    features = call(port, '/v1/status')['local']['plan']['features']
    check(health['backend'] == 'basalt' and 'chat' in features, 'Select a native chat model')
    path = '/v1/chat/completions'
    result = {}

    def body(text, **kw):
        return dict(model=alias, messages=[dict(role='user', content=text)], temperature=0, seed=42,
                    enable_thinking=False, **kw)

    def chat(text, **kw):
        return call(port, path, body(text, max_tokens=80, **kw))

    def content(response):
        return response['choices'][0]['message']['content'].strip()

    question = 'A rectangle measures 6 by 13. Return only its area as digits.'
    plain = chat(question, logprobs=True, top_logprobs=5)
    result['digits_only'] = content(plain) == '78'
    def correct(text, expected):
        return re.findall(r'\d+', text) == [expected]
    check(correct(content(plain), '78'), 'Incorrect greedy arithmetic')
    probs = plain['choices'][0]['logprobs']['content'][0]['top_logprobs']
    check(len(probs) == 5, 'Expected five log-probabilities')
    result['top5'] = [{'token_digest': hashlib.sha256(p['token'].encode()).hexdigest()[:16], 'logprob': p['logprob']} for p in probs]
    if 'tools' in features:
        params = dict(type='object', properties={'ticket': {'type': 'integer'}}, required=['ticket'], additionalProperties=False)
        tools = [dict(type='function', function=dict(name='inspect_ticket', description='Inspect a ticket', parameters=params))]
        answer = chat('Inspect ticket 624 using the available function.', tools=tools, tool_choice='required')
        choice = answer['choices'][0]
        function = choice['message']['tool_calls'][0]['function']
        check(choice['finish_reason'] == 'tool_calls' and function['name'] == 'inspect_ticket' and
              json.loads(function['arguments']) == {'ticket': 624}, 'Invalid tool call')
        result['tool_call'] = True
    if 'responses' in features:
        answer = call(port, '/v1/responses', dict(model=alias, input=question, max_output_tokens=80,
                                                   temperature=0, reasoning={'effort': 'none'}))
        check(any(correct(c.get('text', ''), '78') for m in answer['output'] for c in m.get('content', [])), 'Responses mismatch')
        result['responses'] = True
    if 'vision' in features:
        schema = dict(type='object', properties={'color': {'type': 'string', 'enum': ['red', 'green', 'blue']}},
                      required=['color'], additionalProperties=False)
        fmt = dict(type='json_schema', json_schema=dict(name='color', strict=True, schema=schema))
        inputs = [image('green'), image('red'), image('blue'), dict(type='text', text='What is the color of the FIRST image? Return JSON with key color.')]
        check(json.loads(content(chat(inputs, response_format=fmt))) == {'color': 'green'}, 'Vision/schema mismatch')
        result['multi_image_schema'] = True
    long = 'The vault code is 47291.\n' + 'This is a neutral filler line.\n' * args.repeat + 'Return only the vault code as digits.'
    history = [chat(text) for text in (long, 'Say hello in one word.', long)]
    result['retrieval_digits_only'] = all(content(x) == '47291' for x in history[::2])
    check(all(correct(content(x), '47291') for x in history[::2]), 'Long-context retrieval mismatch')
    result['retrieval'] = [h['usage'] for h in history[::2]]
    with request(port, path, body('Write a very long guide to database query planning.', stream=True, max_tokens=2048)) as stream:
        check(stream.status == 200, 'Could not start stream')
        check(any(b'"content"' in line for line in stream if line.startswith(b'data:')), 'No SSE content')
        with request(port, '/v1/unload', {}) as busy:
            check(busy.status == 409, 'Unload was not blocked by generation')
    deadline = time.monotonic() + 30
    while True:
        status = call(port, '/v1/status')
        if not status['local']['active'] and not status['concurrency']['running'] and not status['concurrency']['queued']:
            break
        check(time.monotonic() < deadline, 'Cancellation timeout')
        time.sleep(.1)
    check(correct(content(chat(question)), '78'), 'Recovery after cancellation failed')
    result['cancel_recovery'] = True
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
