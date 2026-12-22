import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent


def gpu_memory(gpu: int) -> tuple[int, int]:
    try:
        line = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.total,memory.free',
                                        '--format=csv,noheader,nounits'], text=True, timeout=10)
        total, free = map(int, line.split(','))
        return total, free
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise SystemExit(f'Cannot read GPU {gpu} memory: {exc}') from exc


def main():
    sys.path[:0] = [str(ROOT), str(ROOT / 'deps'), str(ROOT / 'tools')]
    import psutil
    import struct
    from tools.model_file import ModelFile
    from serve.ampere import plan
    from serve.config import SCENARIOS

    parser = argparse.ArgumentParser(description='Basalt Ampere Next | Windows x64 · NVIDIA RTX 30 · qwen4exp')
    parser.add_argument('--inspect', action='store_true', help='registration only, no model requests')
    parser.add_argument('--reproducible', action='store_true',
                        help='Use fixed costs instead of live timings. Match resources across runs.')
    parser.add_argument('--model', default=os.environ.get('BASALT_MODEL'), help='path to a compatible .basalt pack')
    parser.add_argument('--alias', default=os.environ.get('BASALT_ALIAS'), help='API model alias; default: pack metadata name')
    parser.add_argument('--expert-profile', default=os.environ.get('BASALT_EXPERT_PROFILE', ''), help='optional profile; default: matching shipped profile')
    parser.add_argument('--gpu', type=int, default=os.environ.get('BASALT_GPU', '0'), help='single nvidia-smi device index')
    parser.add_argument('--vram-tier', default=os.environ.get('BASALT_VRAM_TIER', 'auto'),
                        help='auto, or a lower planning capacity in GiB; does not emulate hardware')
    for key in ('kv-resident', 'spec', 'vram-reserve-mib', 'min-free-vram-mib', 'min-free-ram-gib', 'pool-workers', 'port'):
        parser.add_argument('--' + key, type=int, default=os.environ.get('BASALT_' + key.upper().replace('-', '_')))
    parser.add_argument('--max-context', type=int, default=os.environ.get('BASALT_MAX_CONTEXT', '0'), help='0: size for this pack and available memory')
    parser.add_argument('--vision', choices=('auto', 'on', 'off'), default=os.environ.get('BASALT_VISION', 'auto'))
    parser.add_argument('--adapt-swaps', type=int, help='manual expert migration limit per base round, 0 disables swaps')
    parser.add_argument('--max-running', type=int, help='requested GPU sessions; the loader checks available memory')
    parser.add_argument('--dm-a3b', action='store_true')
    parser.add_argument('--queue-cost', action=argparse.BooleanOptionalAction, default=None,
                        help='Balance CPU and PCIe work. --no-queue-cost keeps the original placement rule.')
    parser.add_argument('--vram-value', action='store_true', help='rank expert swaps by saved service time')
    parser.add_argument('--q8-index', action='store_true', help='indexed Q8_0 candidates and adaptive verification length')
    parser.add_argument('--scenario', choices=SCENARIOS,
                        default=os.environ.get('BASALT_SCENARIO', 'agent'),
                        help='resource profile; limits adapt to total and available RAM')
    parser.add_argument('--ampere-top8', action='store_true', help='use the experimental 256-expert CUDA warp reduction')
    parser.add_argument('--no-branch-cache', action='store_true', help='keep turn/root checkpoints only')
    parser.add_argument('--short-read', default=os.environ.get('BASALT_SHORT_READ'),
                        help='auto or a fixed text threshold in tokens (0 disables verify reads)')
    args = parser.parse_args()
    if args.scenario not in SCENARIOS or args.vision not in ('auto', 'on', 'off'):
        parser.error('invalid BASALT_SCENARIO or BASALT_VISION')
    if args.gpu < 0 or any(v is not None and v < 0 for v in (args.min_free_ram_gib, args.min_free_vram_mib, args.pool_workers)):
        parser.error('GPU index, minimum free memory and worker count must be nonnegative')
    if args.adapt_swaps is not None and not 0 <= args.adapt_swaps <= 2**29 - 1:
        parser.error('--adapt-swaps must be a nonnegative base round size')
    if args.max_running is not None and not 1 <= args.max_running <= 64:
        parser.error('--max-running must be 1..64')
    if args.reproducible and (args.queue_cost or args.vram_value):
        parser.error('--reproducible cannot be used with --queue-cost or --vram-value')
    if args.port is not None and not 1 <= args.port <= 65535:
        parser.error('--port must be 1..65535')
    if args.vram_tier != 'auto' and (not args.vram_tier.isdecimal() or int(args.vram_tier) < 1):
        parser.error('--vram-tier must be auto or a positive capacity in GiB')
    if args.short_read not in (None, 'auto'):
        rows = args.short_read.lstrip('0') or '0'
        if (not args.short_read.isascii() or not args.short_read.isdecimal() or len(rows) > 10 or int(rows) > 2**31 - 1):
            parser.error('--short-read must be auto or a nonnegative token count up to 2147483647')
        args.short_read = rows
    if args.dm_a3b and (args.queue_cost or args.vram_value):
        parser.error('host expert scheduling requires device planning off')
    engine = ROOT / 'bin' / 'basalt.exe'
    if not engine.is_file():
        parser.error('Missing bin/basalt.exe. Extract the Windows release ZIP or run Build-Windows.cmd.')
    if not args.model:
        parser.error('--model or BASALT_MODEL is required')
    model = Path(args.model).expanduser().resolve()
    if not model.is_file():
        raise SystemExit(f'Not found: {model}')
    total, free = gpu_memory(args.gpu)
    ram = psutil.virtual_memory()
    capacity = total if args.vram_tier == 'auto' else min(total, int(args.vram_tier) * 1024)
    try:
        mf = ModelFile(str(model))
        meta = json.loads(mf.read('meta'))
        if not isinstance(meta, dict):
            raise ValueError('invalid pack metadata')
        budget = plan(meta, {k: s[1] for k, s in mf.sections.items()}, capacity, free, ram.available >> 20,
                      scenario=args.scenario, context=args.max_context, kv_resident=args.kv_resident,
                      spec=args.spec, reserve_mib=args.vram_reserve_mib, vision=args.vision, q8_index=args.q8_index,
                      slots=args.max_running or 1)
    except (OSError, ValueError, KeyError, TypeError, struct.error) as exc:
        parser.error(str(exc))
    max_context = budget.context
    if not args.max_context:
        print(f'Auto context: {max_context} positions per session; use --max-context N for a specific limit.', flush=True)
    min_free_vram = max(budget.load_mib, args.min_free_vram_mib or 0)
    min_ram = max(budget.host_mib, (args.min_free_ram_gib or 0) * 1024)
    alias = args.alias or meta.get('name') or model.stem
    profile = None
    if args.expert_profile:
        profile = Path(args.expert_profile).expanduser().resolve()
    elif budget.profile_key:
        for folder in (ROOT / 'configs', ROOT / 'data/profiles'):
            candidate = folder / (budget.profile_key + '.prof')
            if candidate.is_file():
                profile = candidate
                break
    if budget.profile_key and not profile:
        parser.error(f'no ranking for {budget.profile_key}; supply --expert-profile')
    if profile and not profile.is_file():
        parser.error(f'not found: {profile}')
    if not args.inspect:
        if any((p.info['name'] or '').lower() in ('basalt.exe', 'basalt-next.exe', 'strata-poly.exe', 'control-baseline.exe')
               for p in psutil.process_iter(['name'])):
            raise SystemExit('Another inference engine is running; unload it before this test')
        if ram.available >> 20 < min_ram or free < min_free_vram:
            raise SystemExit(f'Need {min_ram} MiB free RAM and {min_free_vram} MiB free VRAM; '
                             f'available: {ram.available >> 20} and {free} MiB')
    base = ROOT / 'state' / 'next'
    home = base / 'home'
    tmp = base / 'tmp'
    for folder in (home / 'AppData/Local', home / 'AppData/Roaming', tmp, base / 'logs'):
        folder.mkdir(parents=True, exist_ok=True)
    os.environ.update(HOME=str(home), USERPROFILE=str(home), APPDATA=str(home / 'AppData/Roaming'),
                      LOCALAPPDATA=str(home / 'AppData/Local'), TEMP=str(tmp), TMP=str(tmp),
                      PYTHONPATH=f'{ROOT};{ROOT / "deps"}', PYTHONNOUSERSITE='1', PYTHONUTF8='1',
                      PATH=f'{ROOT / "deps/nvidia/cuda_runtime/bin/x64"};{engine.parent};{os.environ["PATH"]}')
    os.chdir(base)
    from serve.engine.modelfile import cache_root
    if Path.home() != home or cache_root().resolve() != home / '.cache/basalt':
        raise SystemExit('Cannot isolate model cache')
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    port = args.port if args.port is not None else 19940
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0 if args.inspect else port))
        port = sock.getsockname()[1]
    words = [str(ROOT / 'serve/server.py'), '--model', str(model), '--alias', alias,
             '--engine-bin', str(engine), '--host', '127.0.0.1', '--port', str(port)]
    if profile is not None:
        words += ['--expert-profile', str(profile)]
    words += ['--scenario', args.scenario, '--gpu', str(args.gpu), '--max-context', str(max_context),
              '--kv', 'int8', '--kv-resident', str(budget.kv_resident), '--spec', str(budget.spec),
              '--vram-reserve-mib', str(budget.reserve_mib), '--min-free-vram-mib', str(min_free_vram),
              '--min-free-ram-mib', str(min_ram), '--prefill', 'auto', '--fit-max-tokens', '--idle-unload', '300', '--lazy']
    if args.pool_workers is not None:
        words += ['--pool-workers', str(args.pool_workers)]
    if budget.drafter:
        words += ['--drafter', budget.drafter]
    if budget.vision:
        words += ['--vision', 'dynamic']
    if profile:
        words += ['--vram-elastic', '--vram-segment-mib', '128', '--resident-experts']

    def next_options():
        words = []
        if args.short_read is not None or args.scenario in ('agent', 'interactive'):
            words += ['--short-read', args.short_read or 'auto']
        if args.adapt_swaps is not None:
            words += ['--adapt-swaps', str(args.adapt_swaps)]
        if args.max_running is not None:
            words += ['--max-running', str(args.max_running)]
        experiments = ['safe_start=1']
        if args.reproducible:
            words.append('--reproducible')
        elif args.scenario != 'benchmark':
            experiments.append('elastic_auto=1')
            if budget.profile_key and profile:
                if args.adapt_swaps is None:
                    experiments.append('swap_auto=1')
                if args.pool_workers is None and not args.inspect:
                    # No paths or prompts in the profile. Pack hashes cover geometry and quantization.
                    try:
                        device = subprocess.check_output(['nvidia-smi', '-i', str(args.gpu),
                            '--query-gpu=compute_cap,driver_version,pci.device_id,pcie.link.gen.max,pcie.link.width.max',
                            '--format=csv,noheader,nounits'], text=True, timeout=10).strip()
                    except (OSError, subprocess.SubprocessError) as exc:
                        print(f'No calibration key: {exc}; using CPU topology', file=sys.stderr)
                    else:
                        stamp = engine.stat()
                        facts = ['generation-1', device, total, ram.total, psutil.cpu_count(False), psutil.cpu_count(),
                                 args.scenario, args.max_context, args.kv_resident, args.vram_tier, args.vram_reserve_mib,
                                 args.max_running, args.adapt_swaps, args.queue_cost, args.min_free_ram_gib, args.min_free_vram_mib,
                                 os.environ.get('PROCESSOR_IDENTIFIER'), stamp.st_size, stamp.st_mtime_ns,
                                 mf.sections['meta'][2].hex(), mf.sections['experts.layout'][2].hex(), budget.spec]
                        os.environ['BASALT_POOL_KEY'] = hashlib.sha256(json.dumps(facts).encode()).hexdigest()
                        experiments.append('pool_auto=1')
            if args.spec is None and budget.drafter == 'dflash2':
                experiments.append('draft_auto=1')
            if args.scenario in ('agent', 'interactive'):
                experiments.append('own_prefill=1')
        # Scheduling must not turn on drafting or change explicit speculative profiles.
        auto_balance = (not args.reproducible and args.scenario in ('agent', 'interactive') and profile and not args.dm_a3b
                        and not args.q8_index and (args.max_running or 1) == 1 and args.adapt_swaps != 0
                        and (budget.spec < 2 or (budget.drafter == 'dflash2' and args.spec is None)))
        if args.queue_cost or (args.queue_cost is None and auto_balance):
            experiments.append('queue_cost=1')
        if args.vram_value:
            experiments.append('vram_value=1')
        if args.q8_index:
            experiments.append('q8_index=1')
        if args.dm_a3b:
            experiments.append('dm_a3b=1')
        if args.ampere_top8:
            experiments.append('ampere_top8=1')
        words += ['--exp', ','.join(experiments)]
        return words

    words.extend(next_options())
    if args.no_branch_cache:
        words += ['--prompt-cache-every', '0']
    print(f'next {args.scenario} gpu={args.gpu} free={free}/{total}MiB budget={capacity}MiB '
          f'ram={ram.available >> 20}/{ram.total >> 20}MiB ctx={max_context} kv={budget.kv_resident} '
          f'drafter={budget.drafter or "off"} spec={budget.spec} reserve={budget.reserve_mib}MiB '
          f'admission={min_free_vram}MiB http://127.0.0.1:{port} cache={cache_root()}', flush=True)
    signal.signal(signal.SIGBREAK, signal.default_int_handler)
    sys.argv = words
    from serve import server
    if not args.inspect:
        return server.main()
    checked = threading.Event()
    def inspect():
        deadline = time.monotonic() + 25
        try:
            while time.monotonic() < deadline:
                conn = http.client.HTTPConnection('127.0.0.1', port, timeout=3)
                try:
                    conn.request('GET', '/health')
                    response = conn.getresponse()
                    data = json.loads(response.read())
                    if response.status == 200 and not data['loaded'] and data['max_context'] == max_context:
                        conn.request('GET', '/v1/status')
                        status = conn.getresponse()
                        if status.status == 200 and json.loads(status.read()):
                            checked.set()
                            print('PASS /health /v1/status unloaded', flush=True)
                        return
                    if response.status != 503 or data.get('status') != 'starting':
                        return
                except ConnectionRefusedError:
                    pass
                finally:
                    conn.close()
                time.sleep(.25)
        finally:
            signal.raise_signal(signal.SIGINT)
    thread = threading.Thread(target=inspect, daemon=True)
    thread.start()
    rc = server.main()
    return rc or int(not checked.is_set())


if __name__ == '__main__':
    sys.exit(main())
