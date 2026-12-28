#!/usr/bin/env python3
"""Keep two Qwen4exp conversations reusable when the RAM cache fits only one parked branch.

    conversation_exchange_test.py ENGINE MODEL.basalt [-- ENGINE ARGS...]

Use the Swift INT8 layout, one GPU and no disk cache. Even with just one checkpoint each,
the 6147- and 4103-token snapshots fit separately but not together in 300 MiB. Neither branch
shares a root. A normal save-then-restore loses the shorter one on every switch.
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from batch_stop_test import Engine, ROOT


def branch(name: str, prefix: int, length: int) -> list[int]:
    line = (ROOT / 'data' / 'bench' / f'{name}.ids').read_text().splitlines()[0]
    turn = [int(token) for token in line.split(',') if token.strip()]
    return [prefix] + (turn * (1 + length // len(turn)))[:length - 1]


def generate(engine: Engine, ids: list[int], expected: int) -> list[int]:
    engine.send(f"GEN 6 temperature=0 seed=42 {','.join(map(str, ids))}")
    answer = []
    reused = -1
    while True:
        fields = engine.read().split()
        if fields[0] == 'T':
            answer.append(int(fields[1]))
        elif fields[0] == 'REUSED':
            reused = int(fields[1])
        elif fields[0] == 'DONE':
            if not answer or fields[5] not in ('stop', 'length') or int(fields[1]) != len(answer):
                raise RuntimeError(f'incomplete generation: {fields}')
            if reused != expected or int(fields[8]) != reused or int(fields[14]) != len(ids) - expected:
                raise RuntimeError(f'{len(ids)} tokens: expected {expected} reused, got REUSED {reused}, {fields}')
            return answer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('engine')
    parser.add_argument('model')
    args, extra = parser.parse_known_args()
    if extra[:1] == ['--']:
        extra = extra[1:]
    prompts = [branch('conv', 23, 6147), branch('prose', 32, 4103)]
    marker = prompts[0][1]  # <|im_start|> in the token fixtures
    cmd = [args.engine, '--serve', '--model', args.model, '--max-running', '1', '--kv', 'int8',
           '--conversation-cache-mib', '300', '--conversation-cache-min-tokens', '4096',
           '--conversation-cache-slots', '3', '--prompt-cache', '2', '--prompt-cache-every', '0',
           '--checkpoint-pool-mib', '512', '--turn-token', str(marker), '--reproducible', '--diag-tier-frozen', *extra]
    with tempfile.TemporaryDirectory(prefix='basalt_exchange_') as tmp:
        engine = Engine(cmd, Path(tmp) / 'engine.log')
        try:
            # A client is allowed to sample before STATS or the first token.
            card = engine.info['cards'].split(';')[0].split('/')
            if int(card[4]) <= 0 or int(engine.info['ram_kv_mib']) < 0:
                raise RuntimeError('missing device state or host KV at READY')
            # Returning the discarded live state is essential: 216 MiB held plus two
            # 73 MiB states would not fit. After replay the new boundary must survive
            # even if there is no room to keep both turn checkpoints.
            cold = [generate(engine, ids, 0) for ids in prompts]
            # First restore mounts the last turn, then the next checkpoint is just before the final token.
            for replay in range(2):
                for ids, expected in zip(prompts, cold):
                    boundary = len(ids) - 1 if replay else max(i for i, token in enumerate(ids) if token == marker)
                    actual = generate(engine, ids, boundary)
                    if actual != expected:
                        raise RuntimeError(f'{len(ids)} tokens after switch: {actual} vs cold {expected}')
        finally:
            engine.stop()
    print('conversation_exchange_test: PASS')


if __name__ == '__main__':
    main()
