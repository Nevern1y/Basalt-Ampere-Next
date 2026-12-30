"""A streamed DFlash slot checks proposals immediately after admission, also after a short rewind."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from batch_stop_test import Engine


def _read_reply(eng, limit, *, cancel=False):
    # BDONE counts the admission's T and every BT, but its windows exclude DONE's.
    tokens, reused, offered, windows = [], None, 0, 0
    stopped = False
    phase = 'DONE'
    while True:
        fields = eng.read(phase).split()
        kind = fields[0]
        if kind == 'REUSED':
            reused = int(fields[1])
        elif kind == 'T':
            if phase != 'DONE' or len(fields) != 2:
                raise AssertionError(f'max_new={limit}: unexpected T while waiting for {phase}')
            tokens.append(int(fields[1]))
        elif kind == 'DONE':
            if (phase != 'DONE' or len(fields) < 17 or fields[5] != 'length'
                    or int(fields[1]) != len(tokens) or len(tokens) > 1):
                raise AssertionError(f'max_new={limit}: {len(tokens)} admission picks, unexpected DONE: {fields[1:6]}')
            windows = int(fields[16])
            if limit < 3 and int(fields[7]):
                raise AssertionError('no useful draft fits during admission')
            phase = 'BADM'
        elif kind == 'BADM':
            # A folded prefill can defer the first pick to the batch (BADM 0 2).
            state = '2' if not tokens else '0' if limit == 1 else '1'
            if phase != 'BADM' or fields[1:] != ['0', state]:
                raise AssertionError(f'max_new={limit}: unexpected BADM: {fields[1:]}')
            if state == '0':
                break  # Completed at admission: there is no BDONE.
            phase = 'BDONE'
        elif kind == 'BT':
            if phase != 'BDONE' or len(fields) < 3 or fields[1] != '0':
                raise AssertionError(f'max_new={limit}: unexpected BT while waiting for {phase}')
            tokens.extend(map(int, fields[2:]))
            if cancel and not stopped:
                eng.send('BSTOP 0')
                stopped = True
        elif kind == 'BDONE':
            reason = 'cancel' if cancel else 'length'
            if (phase != 'BDONE' or len(fields) < 8 or fields[1] != '0' or fields[3] != reason
                    or int(fields[2]) != len(tokens)):
                raise AssertionError(f'max_new={limit}: {len(tokens)} picks, unexpected BDONE: {fields[1:4]}')
            offered = int(fields[6])
            windows += int(fields[7])
            break
    if cancel:
        if not stopped or len(tokens) >= limit:
            raise AssertionError(f'BSTOP did not interrupt the slot: {len(tokens)} of {limit} picks')
    elif len(tokens) != limit:
        raise AssertionError(f'max_new={limit}: emitted {len(tokens)} picks')
    return tokens, offered, reused, windows


def _check_cancel(eng, trace, prompt):
    start = trace.stat().st_size
    eng.send(f'BGEN 0 80 {prompt}')
    tokens, _, _, windows = _read_reply(eng, 80, cancel=True)
    # Inspect the fresh R now, before another command or QUIT could flush stale windows.
    with trace.open('rb') as log:
        log.seek(start)
        records = log.read().splitlines()
    if not records or not records[0].startswith(b'R ') or sum(r.startswith(b'R ') for r in records) != 1:
        raise AssertionError('expected one fresh draft request after BSTOP')
    logged = sum(r.startswith(b'W ') for r in records)
    if logged != windows:
        raise AssertionError(f'BSTOP: last request logged {logged} windows, DONE + BDONE reported {windows}')
    # The transport may have already delivered a multi-ID window. Keep one ID and
    # replace the rest; an ATX ring still backs that exact prefix, including the anchor.
    if 'atx_activations' in eng.info:
        kept = prompt + ',' + str(tokens[0])
        eng.send(f'BGEN 0 3 {kept},954')
        _, _, reused, _ = _read_reply(eng, 3)
        if reused is None or reused < len(kept.split(',')) - 1:
            raise AssertionError(f'cancelled BT discarded the client prefix: reused={reused}')


def main(engine):
    pack = os.environ.get('BASALT_MUSEGLIMMER_PACK')
    if not pack:
        print('skip: no Muse Glimmer pack')
        return 77
    base = [engine, '--model', pack]
    cap = json.loads(subprocess.check_output([engine, '--capabilities', '--model', pack]))
    if not cap['pack']['dflash2']:
        print('skip: pack has no DFlash 2')
        return 77
    check = subprocess.run([*base, '--gpu-plan'], stdout=subprocess.PIPE)
    if not json.loads(check.stdout)['visible_count']:
        print('skip: no CUDA device')
        return 77
    check.check_returncode()
    with tempfile.TemporaryDirectory() as folder:
        log = Path(folder) / 'engine.log'
        trace = Path(folder) / 'draft.log'
        eng = Engine([*base, '--serve', '--max-running', '1', '--max-context', '4096', '--spec', '16',
                      '--vram-reserve-mib', '1152', '--ram-reserve-mib', '4096', '--reproducible',
                      '--kv', 'int8', '--prompt-cache', '2', '--draft-log', str(trace)], log)
        try:
            if 'dense streamer:' not in log.read_text(encoding='utf-8'):
                print('skip: all projections resident')
                return 77
            # The capital of France is ... Three picks leave exactly one useful draft after admission.
            prompt = '954,7963,323,11698,373'
            previous = None
            for limit in (3, 3, 2, 1, 15, 16, 17, 31, 32, 33):
                eng.send(f'BGEN 0 {limit} {prompt}')
                tokens, offered, reused, _ = _read_reply(eng, limit)
                if previous is not None and (reused != 4 or tokens[:len(previous)] != previous[:limit]):
                    raise AssertionError(f'max_new={limit}: reused={reused}, reply prefix mismatch or wrong reuse')
                if tokens[0] != 13796:
                    raise AssertionError(f'max_new={limit}: wrong first pick')
                if limit == 3:
                    request = trace.read_text().rsplit('R ', 1)[-1]
                    widths = [int(w.split()[1]) for w in request.splitlines() if w.startswith('W ')]
                    if not offered or len(widths) < 2 or widths[1] <= 1:
                        raise AssertionError(f'first slot window did not check drafts: {widths}')
                elif limit < 3 and offered:
                    raise AssertionError('no useful draft fits after the first pick')
                if previous is None or len(previous) < len(tokens):
                    previous = tokens
            _check_cancel(eng, trace, prompt)
        finally:
            eng.stop()
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
