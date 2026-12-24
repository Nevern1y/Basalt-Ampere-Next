"""Local GGUF crossover. JSONL on stdout; no raw logs, model names, paths, keys, hardware IDs or text."""
from __future__ import annotations

import argparse
import http.client
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'deps')]
import psutil
from launch import arguments
from serve.local import Problem, catalog
from serve.local.gateway import Server
from serve.local.library import Library
from serve.local.manager import Manager, Worker
from tools.check_local import completion
from tools.field_metrics import FieldMetrics


class MeasurementError(RuntimeError):
    pass


def _command(cmd, profile, options):
    # Keep the launcher's isolation, device mask, context, parallelism and API identical.
    # Only the performance switches below may be changed. Never accept arbitrary argv.
    # b13368 filters loader INFO at server verbosity 3. Level 4 exposes actual buffer placement.
    cmd[cmd.index('--log-verbosity') + 1] = '4'
    if profile == 'basalt':
        return cmd
    for key in ('--gpu-layers', '--fit', '--batch-size', '--ubatch-size', '--cache-ram', '--ctx-checkpoints'):
        i = cmd.index(key)
        del cmd[i:i + 2]
    cmd.remove('--no-repack')
    if profile == 'manual':
        for key in ('gpu_layers', 'fit', 'batch_size', 'ubatch_size', 'n_cpu_moe', 'cache_ram'):
            value = getattr(options, key)
            if value is not None:
                cmd.extend(['--' + key.replace('_', '-'), str(value)])
        if options.no_repack:
            cmd.append('--no-repack')
        if options.no_cache_prompt:
            cmd.append('--no-cache-prompt')
    return cmd


def _settings(cmd):
    return {key: cmd[cmd.index(key) + 1] if key in cmd else 'default' for key in (
        '--gpu-layers', '--fit', '--batch-size', '--ubatch-size', '--n-cpu-moe', '--cache-ram',
        '--ctx-checkpoints', '--ctx-size', '--parallel', '--tensor-split')} | {
        'repack': '--no-repack' not in cmd, 'cache_prompt': '--no-cache-prompt' not in cmd}


def _observed(log):
    observed = {}
    for line in log:
        layers = re.search(r'load_tensors: offloaded (\d+)/(\d+) layers to GPU', line)
        if layers:
            observed.update(gpu_layers=int(layers[1]), total_layers=int(layers[2]))
        field = re.search(r'llama_context:\s+(n_ctx_seq|n_batch|n_ubatch|n_seq_max)\s*=\s*(\d+)', line)
        if field:
            observed[field[1]] = int(field[2])
        buf = re.search(r'load_tensors:\s+(CUDA\d+|CPU\w*) model buffer size\s*=\s*([0-9.]+) MiB', line)
        if buf:
            observed.setdefault('weights_mib', {})[buf[1]] = float(buf[2])
    return observed


def _measure(manager, port, route, opts, prompt):
    worker = manager.worker
    if not worker or not worker.alive():
        raise MeasurementError('worker_exited')
    direct = route == 'direct'
    row = completion(worker.port if direct else port, 'local', False, opts.tokens,
                     headers=worker.headers if direct else None, prompt=prompt)
    timing = row.pop('timings')
    if (row['finish'] not in ('length', 'stop') or row['accepted'] != timing.get('predicted_n')
            or timing.get('cache_n', -1) < 0 or timing.get('prompt_n', -1) < 0
            or timing['prompt_n'] + timing['cache_n'] != row['prompt']
            or not all(math.isfinite(timing.get(k, -1)) and timing.get(k, -1) >= 0 for k in ('prompt_ms', 'predicted_ms'))):
        raise MeasurementError('inconsistent_token_accounting')
    if not direct:
        # The client may see [DONE] just before the gateway releases its request lease.
        deadline = time.perf_counter() + 5
        while manager.status()['active'] and time.perf_counter() < deadline:
            time.sleep(.001)
        if not manager.generated or manager.worker is not worker:
            raise MeasurementError('relay_not_confirmed')
    ms = timing['predicted_ms']
    return dict(row, route=route, fresh=timing['prompt_n'], reused=timing['cache_n'],
                prefill_ms=timing['prompt_ms'], decode_ms=ms,
                accepted_s=round(row['accepted'] * 1000 / ms, 3) if ms else None)


def _leg(selection, profile, first, opts, prompt):
    class ProbeWorker(Worker):
        def _command(self):
            cmd = _command(super()._command(), profile, opts)
            self.settings = _settings(cmd)
            self.launch = time.perf_counter()
            return cmd

    manager = Manager()
    manager.worker_type = ProbeWorker
    library = Library(selection.args, manager)
    indices = [card['index'] for card in selection.facts['devices']]
    with Server(0, library) as server, FieldMetrics(indices) as meter:
        thread = threading.Thread(target=server.serve_forever, args=(.02,), daemon=True)
        thread.start()
        try:
            start = time.perf_counter()
            manager.register(selection, load=True)
            ready = time.perf_counter()
            worker = manager.worker
            assert isinstance(worker, ProbeWorker)
            item = worker.selection
            facts = item.facts
            log = item.args.state / 'sessions' / item.state_key / 'worker.log'
            with log.open(encoding='utf-8', errors='replace') as f:
                actual = _observed(f)
            if actual.get('n_ctx_seq') != facts['context'] or actual.get('n_seq_max') != 1:
                raise MeasurementError('context_or_slot_mismatch')
            if indices and ('gpu_layers' not in actual or (profile == 'basalt' and actual['gpu_layers'] != facts['gpu_layers'])):
                raise MeasurementError('offload_not_confirmed')
            if actual.get('gpu_layers') and not any(k.startswith('CUDA') and v > 0 for k, v in actual.get('weights_mib', {}).items()):
                raise MeasurementError('cuda_buffers_not_confirmed')
            second = 'gateway' if first == 'direct' else 'direct'
            rows = [_measure(manager, server.server_port, route, opts, prompt) for route in (first, first, second, second)]
            soak = None
            if opts.soak_seconds:
                began = time.perf_counter()
                n = 0
                first_rate = last_rate = None
                while time.perf_counter() - began < opts.soak_seconds:
                    sample = _measure(manager, server.server_port, 'gateway', opts, prompt)
                    if sample['output_sha256'] != rows[-1]['output_sha256']:
                        raise MeasurementError('soak_output_changed')
                    n += 1
                    last_rate = sample['accepted_s']
                    if n == 1:
                        first_rate = last_rate
                soak = dict(seconds=round(time.perf_counter() - began, 2), requests=n,
                            first_accepted_s=first_rate, last_accepted_s=last_rate)
            if manager.worker is not worker or not worker.alive():
                raise MeasurementError('worker_changed')
            manager.unload()
            if worker.alive() or manager.worker or manager.generated:
                raise MeasurementError('unload_failed')
        finally:
            manager.close()
            server.shutdown()
            thread.join()
    return dict(profile=profile, first=first, prepare_ms=round(1000 * (worker.launch - start), 2),
                startup_ms=round(1000 * (ready - worker.launch), 2), requested=worker.settings, observed=actual,
                soak=soak, basalt_plan=[{k: d[k] for k in ('free_mib', 'weights_mib', 'kv_mib', 'compute_mib', 'reserve_mib', 'load_mib')}
                             for d in facts['devices']], telemetry=meter.result, rows=rows, unloaded=True)


def _stats(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return dict(n=len(values), median=round(statistics.median(values), 3), min=min(values), max=max(values))


def _summary(legs):
    summary = {}
    for profile in sorted({leg['profile'] for leg in legs}):
        group = [leg for leg in legs if leg['profile'] == profile]
        stats = {}
        for i, phase in enumerate(('first', 'repeat', 'crossover', 'repeat_other')):
            rows = [leg['rows'][i] for leg in group]
            stats[phase] = {route: {k: _stats(r[k] for r in rows if r['route'] == route)
                                    for k in ('ttft_ms', 'prefill_ms', 'accepted_s', 'gap_p95_ms', 'total_ms')}
                            for route in ('direct', 'gateway')}
        summary[profile] = dict(metrics=stats, startup_ms=_stats(l['startup_ms'] for l in group),
                                same_placement=all(l['observed'] == group[0]['observed'] for l in group),
                                same_cache=all(len({(l['rows'][i]['fresh'], l['rows'][i]['reused']) for l in group}) == 1
                                               for i in range(4)),
                                same_output=len({(r['output_sha256'], r['accepted'], r['finish']) for l in group for r in l['rows']}) == 1)
    return summary


def _print(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--components', type=Path, default=ROOT / 'components')
    p.add_argument('--gpu', default='0', help='Physical GPU indices or cpu')
    p.add_argument('--gpu-share')
    p.add_argument('--context', type=int, default=4096)
    p.add_argument('--tokens', type=int, default=128)
    p.add_argument('--reserve', type=int)
    p.add_argument('--task', choices=('python', 'copy', 'ru'), default='python')
    p.add_argument('--quick', action='store_true', help='Two worker starts per profile, not a performance gate')
    p.add_argument('--soak-seconds', type=int, default=0, help='Additional continuous gateway load per worker (900 for 15 min)')
    p.add_argument('--compare', choices=('stock', 'manual'), help='Also run b13368 default tuning or explicit overrides')
    p.add_argument('--gpu-layers', type=int)
    p.add_argument('--fit', choices=('on', 'off'))
    p.add_argument('--batch-size', type=int)
    p.add_argument('--ubatch-size', type=int)
    p.add_argument('--n-cpu-moe', type=int)
    p.add_argument('--cache-ram', type=int)
    p.add_argument('--no-repack', action='store_true')
    p.add_argument('--no-cache-prompt', action='store_true')
    opts = p.parse_args()
    manual = (opts.gpu_layers, opts.n_cpu_moe, opts.cache_ram, opts.batch_size, opts.ubatch_size)
    if bool(opts.fit or opts.no_repack or opts.no_cache_prompt or any(x is not None for x in manual)) != (opts.compare == 'manual'):
        p.error('Manual switches require --compare manual and vice versa')
    if (opts.soak_seconds < 0 or not 1 <= opts.tokens < opts.context or any(x is not None and not 0 <= x < 2**31 for x in manual)
            or opts.batch_size == 0 or opts.ubatch_size == 0):
        p.error('Invalid token, layer or batch limits')
    with tempfile.TemporaryDirectory() as tmp:
        argv = ['--alias', 'local', '--backend', 'llama', '--gpu', opts.gpu, '--max-context', str(opts.context),
                '--components', str(opts.components), '--state', tmp, '--scenario', 'interactive', '--vision', 'off']
        if opts.reserve is not None:
            argv += ['--vram-reserve-mib', str(opts.reserve)]
        if opts.gpu_share:
            argv += ['--gpu-share', opts.gpu_share]
        args = arguments(argv)
        start = time.perf_counter()
        item = catalog.plan(catalog.select(opts.model), args)
        facts = item.facts
        if opts.n_cpu_moe and facts['topology'] != 'moe':
            p.error('CPU-MoE requires MoE weights')
        prompt = json.loads((ROOT / 'benchmarks/prompts.json').read_text(encoding='utf-8'))[opts.task]
        battery = psutil.sensors_battery() if hasattr(psutil, 'sensors_battery') else None
        order = 'AB' if opts.quick else 'ABBABAAB'
        _print(schema=1, runtime=facts['version'], system=sys.platform, cpu_threads=psutil.cpu_count(),
               ram_mib=psutil.virtual_memory().total >> 20, plugged=battery.power_plugged if battery else None,
               devices=[{k: d[k] for k in ('name', 'total_mib', 'compute_cap')} for d in facts['devices']],
               model_bytes=facts['size_bytes'], shards=facts['shards'], tensor_types=facts['tensor_types'],
               registration_ms=round((time.perf_counter() - start) * 1000, 2), task=opts.task, tokens=opts.tokens,
               order=order, A='direct', B='gateway', compare=opts.compare)
        legs = []
        for i, arm in enumerate(order):
            profiles = ['basalt', opts.compare] if opts.compare else ['basalt']
            if i % 2:
                profiles.reverse()
            for profile in profiles:
                leg = _leg(item, profile, 'direct' if arm == 'A' else 'gateway', opts, prompt)
                legs.append(leg)
                _print(run=len(legs), **leg)
        summary = _summary(legs)
        comparable = all(s['same_placement'] and s['same_cache'] and s['same_output'] for s in summary.values())
        _print(summary=summary, within_profile_comparable=comparable, quick=opts.quick,
               same_output_across_profiles=len({r['output_sha256'] for l in legs for r in l['rows']}) == 1)
        return 0 if comparable else 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, OSError, http.client.HTTPException, subprocess.SubprocessError) as exc:
        code = exc.code if isinstance(exc, Problem) else str(exc) if isinstance(exc, MeasurementError) else type(exc).__name__
        _print(error=code)
        sys.exit(2)
