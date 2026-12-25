"""Compare two clean local distributions in ABBA order; never publish prompts, answers, user paths or identifiers."""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'deps')]
import psutil
from benchmark import request_body
from tools.check_local import call
from tools.model_file import ModelFile

EFFECTIVE = ('context', 'kv_resident', 'drafter', 'spec', 'reserve_mib', 'load_mib', 'host_mib',
             'profile_key', 'kv', 'vision')


def collect_logs(root, cwd, started, include_root_state):
    """The current leg's server and engine logs, not logs left by an earlier run."""
    paths = []
    for base in (cwd, root / 'state' if include_root_state else None):
        if base is None or not base.is_dir():
            continue
        for path in sorted(base.rglob('*.log')):
            if 'plan-state' in path.parts:
                continue
            try:
                if path.stat().st_mtime >= started - 2:
                    paths.append(path)
            except OSError:
                pass
    out = cwd / 'launcher.out'
    if out.is_file():
        paths.append(out)
    return paths


def parse_placement(text):
    """The placement the engine actually chose, not only the CLI request."""
    found = {}

    def put(name, value):
        found[name] = round(value, 3) if isinstance(value, float) else value

    for line in text.splitlines():
        m = re.search(r'\[server\] placed\s+ram\s+([0-9.]+)GiB', line)
        if m:
            put('ram_placed_gib', float(m.group(1)))
        m = re.search(r'\[server\] placed\s+cuda0\s+([0-9.]+)GiB', line)
        if m:
            put('cuda0_placed_gib', float(m.group(1)))
        m = re.search(r'\[server\] loaded\s+([0-9.]+)GiB.*cuda0=([0-9.]+)GiB\s+ram=([0-9.]+)GiB', line)
        if m:
            put('loaded_gib', float(m.group(1)))
            put('cuda0_loaded_gib', float(m.group(2)))
            put('ram_loaded_gib', float(m.group(3)))
        m = re.search(r'expert cache (\d+) slots, ([0-9.]+) GiB', line)
        if m:
            put('gpu_cache_slots', int(m.group(1)))
            put('gpu_cache_gib', float(m.group(2)))
        # The desktop reserve can evict slots *after* loading the initial profile, even with swaps off.
        m = re.search(r'\bexpert cache (\d+) -> (\d+)(?: of \d+)? slots', line)
        if m and m[1] != m[2]:
            found.setdefault('cache_resizes', []).append([int(m[1]), int(m[2])])
        m = re.search(r'(\d+) experts on SSD \(([0-9.]+) GiB\)', line)
        if m:
            put('ssd_experts', int(m.group(1)))
            put('ssd_gib', float(m.group(2)))
        m = re.search(r'resident RAM mode: ([0-9.]+) GiB of experts in RAM \(page-locked\), (\d+) in the GPU cache', line)
        if m:
            put('ram_resident_gib', float(m.group(1)))
            put('resident_gpu_slots', int(m.group(2)))
        m = re.search(r'experts live in VRAM ([0-9.]+) GiB.*RAM ([0-9.]+) GiB.*file \(SSD\) ([0-9.]+) GiB', line)
        if m:
            put('vram_live_gib', float(m.group(1)))
            put('ram_live_gib', float(m.group(2)))
            put('ssd_live_gib', float(m.group(3)))
        m = re.search(r'basalt load: weights \d+ (\d+)', line)
        if m:
            put('weights_bytes', int(m.group(1)))
    return found


def parse_server_settings(text):
    """The server's own effective-settings line, with the baseline/candidate profile path normalized."""
    for line in text.splitlines():
        if not line.startswith('[server] local '):
            continue
        settings = {}
        # The server writes unquoted profile paths, which can contain spaces.
        line = re.sub(r'expert-profile=(.*?\.prof)(?= |$)', lambda m: 'expert-profile=' + Path(m[1]).name, line)
        for token in line.split()[2:]:
            key, sep, value = token.partition('=')
            settings[key] = value if sep else '1'
        if 'spec' in settings or 'kv' in settings:
            return settings
    return {}


def gpu_used(gpu):
    try:
        text = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.used',
                                        '--format=csv,noheader,nounits'], timeout=5, text=True).strip()
        return int(text)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def sample(p, stop, results, gpu):
    owner = psutil.Process(p.pid)
    while not stop.is_set():
        try:
            children = owner.children(recursive=True)
            rss = sum(child.memory_info().rss for child in [owner, *children] if child.is_running())
            used = gpu_used(gpu)
            if used is not None:
                results.append((rss >> 20, used))
        except psutil.NoSuchProcess:
            if p.poll() is not None:
                return
        stop.wait(.25)


def prompt(port, task, limit):
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=600)
    body = request_body(task, 'local', limit)
    start = time.perf_counter()
    first = timings = finish = None
    accepted = 0
    h = hashlib.sha256()
    try:
        c.request('POST', '/v1/chat/completions', body, {'Content-Type': 'application/json'})
        with c.getresponse() as r:
            if r.status != 200:
                raise RuntimeError(f'{task}: HTTP {r.status}')
            for line in r:
                if not line.startswith(b'data:'):
                    continue
                data = line[5:].strip()
                if data == b'[DONE]':
                    break
                event = json.loads(data)
                if 'error' in event:
                    raise RuntimeError(f'Inference failed: {task}')
                if not event.get('choices'):
                    continue
                choice = event['choices'][0]
                delta = choice['delta']
                for key in ('content', 'reasoning_content'):
                    if delta.get(key):
                        first = first or time.perf_counter()
                        h.update(delta[key].encode())
                if choice['finish_reason']:
                    finish, timings = choice['finish_reason'], event['timings']
                    accepted = event['usage']['completion_tokens']
            else:
                raise RuntimeError('SSE ended before [DONE]')
        if not first or not timings or not finish or not accepted or accepted != timings['predicted_n']:
            raise RuntimeError('Missing answer or inconsistent accepted-token accounting')
        return dict(task=task, finish=finish, ttft_ms=round(1000 * (first - start), 2), accepted=accepted,
                    decode_ms=timings['predicted_ms'], prefill_ms=timings['prompt_ms'], fresh=timings['prompt_n'],
                    reused=timings['cache_n'], sha256=h.hexdigest())
    finally:
        c.close()


def parse_next(text):
    """The old v0.1.0 launcher prints one effective-plan line before it starts the server."""
    for line in text.splitlines():
        m = re.search(r'^next\s+(\S+)\s+gpu=(\S+)\s+free=(\d+)/(\d+)MiB\s+budget=(\d+)MiB\s+ram=(\d+)/(\d+)MiB\s+'
                      r'ctx=(\d+)\s+kv=(\d+)\s+drafter=(\S+)\s+spec=(\d+)\s+reserve=(\d+)MiB\s+admission=(\d+)MiB\b', line)
        if m:
            return dict(scenario=m.group(1), gpu=m.group(2), free_mib=int(m.group(3)), total_mib=int(m.group(4)),
                        budget_mib=int(m.group(5)), ram_available_mib=int(m.group(6)), ram_total_mib=int(m.group(7)),
                        context=int(m.group(8)), kv_resident=int(m.group(9)), drafter=m.group(10), spec=int(m.group(11)),
                        reserve_mib=int(m.group(12)), admission_mib=int(m.group(13)))
    return None


def clean_env(root, home, tmp):
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(('BASALT_', 'PYTHON'))}
    env.update(PYTHONUTF8='1', PYTHONNOUSERSITE='1', HF_HUB_OFFLINE='1',
               PATH=str(root / 'bin') + os.pathsep + env.get('PATH', ''))
    for key in ('HOME', 'USERPROFILE'):
        env[key] = str(home)
    env.update(APPDATA=str(home / 'AppData/Roaming'), LOCALAPPDATA=str(home / 'AppData/Local'),
               TEMP=str(tmp), TMP=str(tmp))
    return env


def old_plan(root, model, next_facts, opts):
    """Run the old release's own planner so the comparison is against what it actually planned."""
    code = (
        'import json, sys\n'
        'from pathlib import Path\n'
        'root = Path(sys.argv[1]); model = Path(sys.argv[2])\n'
        'sys.path[:0] = [str(root), str(root / "deps")]\n'
        'from serve.engine.modelfile import ModelFile\n'
        'from serve.ampere import plan\n'
        'mf = ModelFile(str(model)); meta = json.loads(mf.read("meta"))\n'
        'p = plan(meta, {k: s[1] for k, s in mf.sections.items()}, int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]),\n'
        '         scenario=sys.argv[6], context=int(sys.argv[7]), kv_resident=None, spec=int(sys.argv[8]),\n'
        '         reserve_mib=int(sys.argv[9]), vision="off", q8_index=False, slots=1)\n'
        'print(json.dumps(p.__dict__))\n'
    )
    argv = [sys.executable, '-B', '-c', code, str(root), str(model.resolve()), str(next_facts['total_mib']),
            str(next_facts['free_mib']), str(next_facts['ram_available_mib']), opts.scenario, str(opts.context),
            str(opts.spec), str(opts.reserve)]
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(('BASALT_', 'PYTHON'))}
    env.update(PYTHONUTF8='1', PYTHONNOUSERSITE='1')
    run = subprocess.run(argv, capture_output=True, text=True, encoding='utf-8', errors='replace', env=env, timeout=60)
    if run.returncode:
        raise RuntimeError(f'Old planner failed: {run.stderr.strip()[:300]}')
    return json.loads(run.stdout)


def new_plan(root, opts, state, engine_bin=None):
    argv = [sys.executable, '-B', str(root / 'launch.py'), '--plan', '--json', '--model', str(opts.model.resolve()),
            '--gpu', str(opts.gpu), '--max-context', str(opts.context), '--spec', str(opts.spec),
            '--pool-workers', str(opts.workers), '--adapt-swaps', '0', '--reproducible',
            '--vram-reserve-mib', str(opts.reserve), '--vision', 'off', '--scenario', opts.scenario, '--state', str(state)]
    if engine_bin:
        argv.extend(['--engine-bin', str(engine_bin)])
    home, tmp = state.parent / 'home', state.parent / 'tmp'
    for folder in (home / 'AppData/Local', home / 'AppData/Roaming', tmp):
        folder.mkdir(parents=True, exist_ok=True)
    env = clean_env(root, home, tmp)
    run = subprocess.run(argv, capture_output=True, text=True, encoding='utf-8', errors='replace', env=env,
                         cwd=state.parent, timeout=120)
    if run.returncode:
        raise RuntimeError(f'New planner failed: {run.stdout.strip()[:300]} {run.stderr.strip()[:300]}')
    return json.loads(run.stdout)


def effective_new(p):
    flags = list(p.get('flags') or [])

    def after(name, default=None):
        if name in flags:
            i = flags.index(name)
            return flags[i + 1] if i + 1 < len(flags) else default
        return default

    load = sum(int(d.get('load_mib', 0)) for d in p.get('devices') or [])
    return dict(context=p.get('context'), kv_resident=int(after('--kv-resident', 0)),
                drafter=p.get('drafter') or 'off', spec=p.get('spec'),
                reserve_mib=int(after('--vram-reserve-mib', 0)), load_mib=load,
                host_mib=p.get('host_mib'), profile_key=p.get('profile'), kv=p.get('kv'),
                vision=bool(p.get('vision')), gpu_mode=p.get('gpu_mode'))


def effective_old(next_facts, planned):
    return dict(context=int(planned['context']), kv_resident=int(planned['kv_resident']),
                drafter=planned['drafter'] or 'off', spec=int(planned['spec']),
                reserve_mib=int(planned['reserve_mib']), load_mib=int(planned['load_mib']),
                host_mib=int(planned['host_mib']), profile_key=planned['profile_key'], kv='int8',
                vision=bool(planned['vision']), gpu_mode='single')


def health(port):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=3)
    try:
        conn.request('GET', '/health')
        response = conn.getresponse()
        body = response.read()
        if response.status != 200:
            return None
        return json.loads(body)
    except (OSError, http.client.HTTPException, ValueError):
        return None
    finally:
        conn.close()


def tail(path, limit=600):
    try:
        return path.read_text(encoding='utf-8', errors='replace')[-limit:]
    except OSError:
        return ''


def _fixed_server(root, arm, opts, port, env):
    # The legacy launcher cannot pin the two tiers. Invoke the same native server interface on both sides.
    plan = opts.fixed_plan
    card, = plan['devices']
    env['CUDA_VISIBLE_DEVICES'] = card['uuid']
    env['PYTHONPATH'] = os.pathsep.join(str(d) for d in (root, root / 'deps', root / 'tools'))
    binary = opts.engine_bin if arm == 'B' and opts.engine_bin else root / 'bin' / ('basalt.exe' if os.name == 'nt' else 'basalt')
    argv = [sys.executable, '-B', str(root / 'serve/server.py'), '--model', str(opts.model.resolve()),
            '--alias', 'local', '--engine-bin', str(binary), '--host', '127.0.0.1', '--port', str(port), '--lazy',
            '--scenario', opts.scenario, '--gpu', '0', '--fit-max-tokens', '--image-remote-only',
            '--min-free-vram-mib', str(card['load_mib']), '--min-free-ram-mib', str(plan['host_mib']),
            '--expert-cache', str(opts.expert_cache), '--resident-budget-gib', str(opts.resident_budget_gib)]
    if plan['profile']:
        name = plan['profile'] + '.prof'
        profile = next((d / name for d in (root / 'configs', root / 'data/profiles') if (d / name).is_file()), None)
        if not profile or hashlib.sha256(profile.read_bytes()).hexdigest() != plan['profile_digest']:
            raise RuntimeError('Both distributions must contain the same ranking profile')
        argv += ['--expert-profile', str(profile)]
    if os.name == 'nt':
        # Both direct entry points lack the launcher’s CTRL_BREAK handler. Route it through the server's normal QUIT path.
        argv[2:2] = ['-c', 'import runpy,signal,sys; signal.signal(signal.SIGBREAK,signal.default_int_handler); '
                           'sys.argv.pop(0); runpy.run_path(sys.argv[0],run_name="__main__")']
    return argv + plan['flags']


def leg(root, arm, opts, run_index, work_root):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    argv = [sys.executable, '-B', str(root / 'launch.py'), '--model', str(opts.model.resolve()), '--alias', 'local',
            '--port', str(port), '--scenario', opts.scenario, '--gpu', str(opts.gpu), '--max-context', str(opts.context),
            '--spec', str(opts.spec), '--pool-workers', str(opts.workers), '--adapt-swaps', '0', '--reproducible',
            '--vram-reserve-mib', str(opts.reserve), '--vision', 'off']
    if arm == 'B' and opts.engine_bin:
        argv.extend(['--engine-bin', str(opts.engine_bin)])
    legacy = arm == 'A' and opts.legacy and not opts.fixed_plan
    if legacy and (root / 'state').exists():
        raise RuntimeError('The baseline already has state; use a fresh disposable extraction')
    cwd = Path(work_root) / f'leg-{run_index}-{arm}' if work_root else Path(tempfile.mkdtemp(prefix=f'paired-{arm}-'))
    if work_root:
        cwd.mkdir(parents=True, exist_ok=False)
    home, tmp = cwd / 'home', cwd / 'tmp'
    for folder in (home / 'AppData/Local', home / 'AppData/Roaming', tmp):
        folder.mkdir(parents=True, exist_ok=True)
    env = clean_env(root, home, tmp)
    if not legacy:
        argv.extend(['--state', str(cwd / 'state')])
    if opts.fixed_plan:
        argv = _fixed_server(root, arm, opts, port, env)
        planned = effective_new(opts.fixed_plan)
    else:
        planned = None if legacy else effective_new(new_plan(root, opts, cwd / 'plan-state',
                                                            opts.engine_bin if arm == 'B' else None))
    vram_before = gpu_used(opts.gpu)
    flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == 'nt' else 0
    out_path, err_path = cwd / 'launcher.out', cwd / 'launcher.err'
    start = time.perf_counter()
    started = time.time()
    samples = []
    stop = threading.Event()
    with out_path.open('wb') as out, err_path.open('wb') as err:
        p = subprocess.Popen(argv, cwd=cwd, env=env, creationflags=flags, stdout=out, stderr=err)
        monitor = threading.Thread(target=sample, args=(p, stop, samples, opts.gpu))
        monitor.start()
        child_pids = []
        try:
            while time.perf_counter() - start < 90 and p.poll() is None:
                info = health(port)
                if info and info.get('model') == 'local' and info.get('status') == 'ok':
                    break
                time.sleep(.1)
            else:
                raise RuntimeError(f'Failed to register: {tail(out_path)} {tail(err_path)}')
            registration = time.perf_counter()
            status = call(port, '/v1/load', {})
            ready = time.perf_counter()
            if not status['loaded'] or status['context']['native'] != opts.context:
                raise RuntimeError('Wrong load state or context')
            rows = [prompt(port, task, opts.tokens) for task in ('python', 'cpp', 'json', 'ru', 'python')]
            cache_probe = prompt(port, 'python', opts.tokens)
            unload = call(port, '/v1/unload', {})
            if unload['loaded']:
                raise RuntimeError('Unload failed')
        finally:
            stop.set()
            monitor.join()
            if p.poll() is None:
                try:
                    child_pids = [c.pid for c in psutil.Process(p.pid).children(recursive=True)]
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    child_pids = []
                if os.name == 'nt':
                    p.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    p.terminate()
            try:
                exit_code = p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                p.kill()
                exit_code = p.wait(timeout=20)
        leftover = []
        for pid in child_pids:
            try:
                proc = psutil.Process(pid)
                if proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE:
                    leftover.append(pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        if leftover:
            procs = []
            for pid in leftover:
                try:
                    procs.append(psutil.Process(pid))
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            _, alive = psutil.wait_procs(procs, timeout=10)
            for proc in alive:
                try:
                    proc.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        vram_after = gpu_used(opts.gpu)
        for _ in range(10):
            if vram_before is None or vram_after is None or vram_after <= vram_before + 256:
                break
            time.sleep(.5)
            vram_after = gpu_used(opts.gpu)
        log_text = '\n'.join(path.read_text(encoding='utf-8', errors='replace')
                             for path in collect_logs(root, cwd, started, legacy))
        placement = parse_placement(log_text)
        server_settings = parse_server_settings(log_text)
        if legacy:
            text = out_path.read_text(encoding='utf-8', errors='replace')
            next_facts = parse_next(text)
            if not next_facts:
                raise RuntimeError(f'Old launcher printed no effective plan: {text[-400:]}')
            planned = effective_old(next_facts, old_plan(root, opts.model, next_facts, opts))
            archive = root / f'state-A{run_index}'
            if (root / 'state').exists():
                if archive.exists():
                    raise RuntimeError(f'Baseline state archive already exists: {archive.name}')
                (root / 'state').rename(archive)
    binary = opts.engine_bin if arm == 'B' and opts.engine_bin else root / 'bin' / ('basalt.exe' if os.name == 'nt' else 'basalt')
    with binary.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    return dict(arm=arm, run=run_index, engine=digest, effective=planned,
                placement=placement, server_settings=server_settings, cache_probe=cache_probe,
                registration_s=round(registration - start, 3), startup_s=round(ready - start, 3),
                load_s=round(ready - registration, 3), vram_before_mib=vram_before,
                vram_start_mib=samples[0][1] if samples else None,
                vram_peak_mib=max(s[1] for s in samples) if samples else None, vram_after_mib=vram_after,
                tree_peak_rss_mib=max(s[0] for s in samples) if samples else None,
                ttft_median_ms=statistics.median(r['ttft_ms'] for r in rows),
                prefill_ms=sum(r['prefill_ms'] for r in rows), decode_ms=sum(r['decode_ms'] for r in rows),
                accepted=sum(r['accepted'] for r in rows), fresh=sum(r['fresh'] for r in rows),
                reused=sum(r['reused'] for r in rows),
                tok_s=(1000 * sum(r['accepted'] for r in rows) / sum(r['decode_ms'] for r in rows)
                       if sum(r['decode_ms'] for r in rows) > 0 else 0.0),
                unloaded=not unload['loaded'], exit_code=exit_code, leftover_pids=leftover, rows=rows)


def stats(values):
    values = [v for v in values if isinstance(v, (int, float))]
    if not values:
        return None
    return dict(n=len(values), min=min(values), max=max(values), mean=round(statistics.mean(values), 3),
                stdev=round(statistics.stdev(values), 3) if len(values) > 1 else 0.0)


def summarize(legs, opts):
    arms = {arm: [x for x in legs if x['arm'] == arm] for arm in 'AB'}
    diffs = []
    for a, b in zip(arms['A'], arms['B']):
        diff = {k: [a['effective'].get(k), b['effective'].get(k)] for k in EFFECTIVE
                if a['effective'].get(k) != b['effective'].get(k)}
        for k in sorted(set(a['server_settings']) | set(b['server_settings'])):
            if a['server_settings'].get(k) != b['server_settings'].get(k):
                diff['server.' + k] = [a['server_settings'].get(k), b['server_settings'].get(k)]
        for k in sorted(set(a['placement']) | set(b['placement'])):
            if a['placement'].get(k) != b['placement'].get(k):
                diff['placement.' + k] = [a['placement'].get(k), b['placement'].get(k)]
        if diff:
            diffs.append(dict(run=a['run'], diff=diff))
    vectors = {arm: [tuple(r['sha256'] for r in x['rows']) for x in rows] for arm, rows in arms.items()}
    quality = (bool(vectors['A']) and len(vectors['A']) == len(vectors['B'])
               and all(a == b for a, b in zip(vectors['A'], vectors['B'])))
    stable = all(len(set(rows)) == 1 for rows in vectors.values() if rows)
    repeat = all(v[0] == v[-1] for v in (*vectors['A'], *vectors['B']) if len(v) > 1)
    probes = [x['cache_probe'] for x in legs]
    cache_reuse = all(p['reused'] > 0 and p['sha256'] == x['rows'][-1]['sha256']
                      for p, x in zip(probes, legs))
    cache_match = all(a['cache_probe']['fresh'] == b['cache_probe']['fresh']
                      and a['cache_probe']['reused'] == b['cache_probe']['reused']
                      for a, b in zip(arms['A'], arms['B']))
    metrics = ('registration_s', 'load_s', 'startup_s', 'ttft_median_ms', 'prefill_ms', 'decode_ms', 'tok_s', 'vram_before_mib',
               'accepted', 'fresh', 'reused', 'vram_peak_mib', 'tree_peak_rss_mib', 'vram_after_mib')
    summary = {m: {arm: stats([x[m] for x in rows]) for arm, rows in arms.items()} for m in metrics}
    ratios = {}
    for m in metrics:
        a, b = summary[m]['A'], summary[m]['B']
        if a and b and a['mean']:
            ratios[m] = round(b['mean'] / a['mean'], 4)
    clean = all(x['exit_code'] == 0 and not x['leftover_pids'] and x['unloaded'] for x in legs)
    return dict(order=opts.order, artifact_id=None, context=opts.context, spec=opts.spec, workers=opts.workers,
                reserve=opts.reserve, limit=opts.tokens, gpu=opts.gpu, effective_match=not diffs, differences=diffs,
                quality_match=quality, quality_stable=stable, repeat_match=repeat,
                cache_reuse_match=cache_reuse and cache_match, process_clean=clean,
                engines={arm: sorted({x['engine'] for x in rows}) for arm, rows in arms.items()}, metrics=summary,
                ratio_new_over_old=ratios,
                ok=not diffs and quality and stable and repeat and cache_reuse and cache_match and clean)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True, help='fresh, disposable extraction of the old release')
    parser.add_argument('--candidate', type=Path, default=ROOT)
    parser.add_argument('--order', choices=('ABBA', 'BAAB', 'ABBABAAB'), default='ABBA',
                        help='Use ABBABAAB for four independent launches per distribution')
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--tokens', type=int, default=128)
    parser.add_argument('--context', type=int, default=16384)
    parser.add_argument('--spec', type=int, default=7)
    parser.add_argument('--workers', type=int, default=7)
    parser.add_argument('--reserve', type=int, default=1024)
    parser.add_argument('--scenario', default='agent')
    parser.add_argument('--expert-cache', type=int, help='fixed native-server comparison: request this many expert slots')
    parser.add_argument('--resident-budget-gib', type=float, help='fixed native-server comparison: expert RAM budget')
    parser.add_argument('--work-root', type=Path, help='keep disposable per-leg work dirs under this directory')
    parser.add_argument('--engine-bin', type=Path, help='candidate engine override when testing a source checkout before packaging')
    opts = parser.parse_args()
    old, new = opts.baseline.resolve(), opts.candidate.resolve()
    if opts.engine_bin:
        opts.engine_bin = opts.engine_bin.resolve()
    opts.legacy = not (old / 'serve/local/manager.py').is_file()
    if (opts.legacy and (old / 'state').exists()) or old == new:
        parser.error('Supply a fresh baseline in a separate directory; the old launcher writes state beside itself')
    if (opts.expert_cache is None) != (opts.resident_budget_gib is None):
        parser.error('Both tier limits are required for a fixed comparison')
    if opts.engine_bin:
        opts.engine_bin = opts.engine_bin.resolve()
    opts.fixed_plan = None
    if opts.expert_cache is not None:
        if opts.expert_cache < 1 or not 0 < opts.resident_budget_gib < float('inf'):
            parser.error('Both tier limits must be positive and finite')
        with tempfile.TemporaryDirectory() as folder:
            opts.fixed_plan = new_plan(new, opts, Path(folder) / 'plan', opts.engine_bin)
        if opts.fixed_plan['backend'] != 'basalt' or opts.fixed_plan['conversion'] or len(opts.fixed_plan['devices']) != 1:
            parser.error('The fixed comparison requires one GPU and a directly loadable native model')
    m = ModelFile(str(opts.model))
    from serve.engine.modelfile import artifact_id
    print(json.dumps(dict(artifact_id=artifact_id(m), context=opts.context, spec=opts.spec, workers=opts.workers,
                          reserve=opts.reserve, limit=opts.tokens, gpu=opts.gpu, order=opts.order,
                          scope='native-server' if opts.fixed_plan else 'launcher', expert_cache=opts.expert_cache,
                          resident_budget_gib=opts.resident_budget_gib)), flush=True)
    run_root = None
    if opts.work_root:
        base = opts.work_root.resolve()
        base.mkdir(parents=True, exist_ok=True)
        run_root = base / f'abba-{time.strftime("%Y%m%d-%H%M%S")}-{os.getpid()}'
        run_root.mkdir()
    legs = []
    for index, arm in enumerate(opts.order, 1):
        result = leg(old if arm == 'A' else new, arm, opts, index, run_root)
        legs.append(result)
        print(json.dumps(result), flush=True)
    summary = summarize(legs, opts)
    summary['artifact_id'] = artifact_id(m)
    if opts.fixed_plan:
        warnings = []
        if any('gpu_cache_slots' not in leg['placement'] or 'spec' not in leg['server_settings'] for leg in legs):
            raise RuntimeError('Missing server settings or placement; cannot compare fixed runs')
        if any(leg['placement'].get('cache_resizes') for leg in legs):
            summary['ok'] = False
            warnings.append('Expert cache resized after placement; request fewer slots to keep the desktop reserve.')
        baseline = [leg['vram_before_mib'] for leg in legs]
        if None in baseline or max(baseline) - min(baseline) > 256:
            summary['ok'] = False
            warnings.append('Background GPU usage unavailable or varied by more than 256 MiB; repeat on an idle device.')
        if warnings:
            summary['warning'] = ' '.join(warnings)
    print(json.dumps(summary), flush=True)
    if not summary['ok']:
        sys.exit(1)


if __name__ == '__main__':
    main()
