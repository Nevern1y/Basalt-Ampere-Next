"""One local entry point for artifact inspection, component setup and serving."""
import argparse
import http.client
import json
import os
from pathlib import Path
import signal
import sys
import threading

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / 'deps'), str(ROOT / 'tools')]
from serve.config import SCENARIOS, config_name, option_words, read_config, server_options
from serve.local import Problem
from serve.local.catalog import RUNNERS, plan, runner, select


class LauncherParser(argparse.ArgumentParser):
    def error(self, message):
        if '--json' in sys.argv:
            print(json.dumps(Problem('invalid_request', message).payload()))
            self.exit(2)
        super().error(message)


def _configured(parser, args, overrides):
    """Reuse v2 paths, precedence and list syntax. Keep server-only settings in basalt serve."""
    raw = read_config(str(args.config))
    entries = raw['models']
    if not isinstance(entries, list) or not entries or not all(isinstance(e, dict) and e.get('model') for e in entries):
        raise ValueError('Expected models with local file or directory names')
    matches = [e for e in entries if not args.entry or e.get('alias') == args.entry]
    if len(matches) != 1:
        raise ValueError('Choose one configured alias with --entry, or use basalt serve for native multi-model routing')
    known = server_options(parser)
    base = args.config.resolve().parent
    argv = []
    merged = {}
    for where, section in [('server', raw.get('server', {})), ('engine', raw.get('engine', {})), ('models', matches[0])]:
        if not isinstance(section, dict):
            raise ValueError(f'{where} must be an object')
        for key, value in section.items():
            name = config_name(key)
            if name == 'host' and where == 'server' and value == '127.0.0.1':
                continue
            if (name not in known or name in ('install', 'examples', 'repo', 'download', 'allow-downloads', 'revision',
                    'engine-bin', 'components', 'state', 'download-dir', 'entry', 'inspect', 'plan', 'json', 'library')
                    or (where == 'server') != (name == 'port') or (name in ('alias', 'model') and where != 'models')
                    or (name == 'artifact' and where == 'engine')):
                raise ValueError(f'{where}.{key} is not a launcher option; use basalt serve --config for native server settings')
            merged[name] = (where, key, value)
    for name, (where, key, value) in merged.items():
        if name == 'expert-profile':
            if not value:
                continue
            value = str(base / Path(value).expanduser())
        if name == 'vision' and value == 'dynamic':
            value = 'on'
        if name == 'vision' and value in ('on', 'auto'):
            argv += ['--vision', value]
        else:
            argv.extend(option_words(where, key, value, known[name], base))
    return parser.parse_args(argv + overrides)


def arguments(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    parser = LauncherParser(description='Basalt Ampere Next | local inference', allow_abbrev=False)
    parser.add_argument('--config', type=Path, help='v2 configuration with launcher settings')
    parser.add_argument('--entry', help='alias to choose from --config')
    parser.add_argument('--inspect', action='store_true', help='registration only, no model requests')
    parser.add_argument('--reproducible', action='store_true',
                        help='Use fixed costs instead of live timings. Match resources across runs.')
    parser.add_argument('--model', default=os.environ.get('BASALT_MODEL'), help='local file or directory (no network)')
    parser.add_argument('--alias', default=os.environ.get('BASALT_ALIAS'), help='API model alias; default: pack metadata name')
    parser.add_argument('--expert-profile', default=os.environ.get('BASALT_EXPERT_PROFILE', ''), help='optional profile; default: matching shipped profile')
    parser.add_argument('--gpu', default=os.environ.get('BASALT_GPU'), help='0, 1,0, all or cpu; default depends on backend')
    parser.add_argument('--vram-tier', default=os.environ.get('BASALT_VRAM_TIER', 'auto'),
                        help='auto, or a lower planning capacity in GiB; does not emulate hardware')
    for key in ('kv-resident', 'spec', 'vram-reserve-mib', 'min-free-vram-mib', 'min-free-ram-gib', 'ram-reserve-mib', 'pool-workers', 'port'):
        parser.add_argument('--' + key, type=int, default=os.environ.get('BASALT_' + key.upper().replace('-', '_')))
    parser.add_argument('--resident-budget-gib', type=float,
                        default=os.environ.get('BASALT_RESIDENT_BUDGET_GIB'),
                        help='cap RAM expert tier at N GiB (hottest first, native Basalt only)')
    parser.add_argument('--max-context', type=int, default=os.environ.get('BASALT_MAX_CONTEXT', '0'), help='0: size for this pack and available memory')
    parser.add_argument('--kv', choices=('fp16', 'compressed', 'int8', 'fp8', 'nvfp4', 'rotated', 'rotated-lsa', 'fp16-lsa',
                                         'hybrid-kvarn4', 'hybrid-kvarn4-lsa', 'hybrid-kvarn3-qjl', 'hybrid-kvarn7v6'),
                        help='Muse / dense Qwen: compressed selects hybrid-kvarn7v6; omit for model default. '
                             'Rotated KV and sparse attention (-lsa) are approximate.')
    parser.add_argument('--dense-draft', choices=('auto', 'lookup', 'dflash2'),
                        help='Muse: choose before loading; auto avoids new target spill, lookup uses no neural weights')
    parser.add_argument('--dense-prefill', choices=('fp16', 'int8'),
                        help='All-ATX prompt gate/up only; int8 is approximate, decode stays A16')
    parser.add_argument('--atx-activations', choices=('fp16', 'int8'),
                        help='Muse Glimmer ATX activations (default: fp16; int8 may change the output)')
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
    parser.add_argument('--backend', choices=['auto', *RUNNERS.values()], default='auto')
    parser.add_argument('--components', type=Path, default=ROOT / 'components')
    parser.add_argument('--state', type=Path, default=ROOT / 'state/next')
    binary = 'basalt.exe' if os.name == 'nt' else 'basalt'
    parser.add_argument('--engine-bin', type=Path, default=ROOT / 'bin' / binary)
    parser.add_argument('--install', choices=['llama', 'transformers'], help='set up an optional local component and exit')
    parser.add_argument('--plan', action='store_true', help='check metadata, backend and memory without loading weights')
    parser.add_argument('--json', action='store_true', help='machine-readable result')
    parser.add_argument('--gpu-mode', choices=['peer', 'split'], default=os.environ.get('BASALT_GPU_MODE'))
    parser.add_argument('--gpu-share', default=os.environ.get('BASALT_GPU_SHARE'))
    parser.add_argument('--library', action='append', type=Path, default=[], help='directory visible in the local model picker')
    parser.add_argument('--allow-downloads', action='store_true', help='enable Hugging Face downloads from the loopback dashboard')
    parser.add_argument('--repo', help='Hugging Face owner/repo, metadata only unless --download is set')
    parser.add_argument('--revision', help='commit, branch or tag; downloads require the resolved commit')
    parser.add_argument('--artifact', help='file in the chosen repository or directory')
    parser.add_argument('--download', action='store_true', help='download only the selected artifact and its dependencies')
    parser.add_argument('--download-dir', type=Path, default=ROOT / 'models')
    parser.add_argument('--examples', action='store_true', help='list pinned public examples without network access')
    args = parser.parse_args(argv)
    if args.config:
        if args.repo or args.install or args.examples:
            parser.error('--config selects a local model, not a download or installation')
        try:
            args = _configured(parser, args, argv)
        except (TypeError, ValueError) as exc:
            parser.error(str(exc))
    elif args.entry:
        parser.error('--entry requires --config')
    if args.kv == 'compressed':
        args.kv = 'hybrid-kvarn7v6'
    if args.vram_reserve_mib is not None and args.vram_reserve_mib < 0:
        parser.error('--vram-reserve-mib cannot be negative')
    if (args.repo or args.examples or args.install) and args.inspect:
        parser.error('--inspect only registers local artifacts')
    if args.scenario not in SCENARIOS or args.vision not in ('auto', 'on', 'off'):
        parser.error('invalid BASALT_SCENARIO or BASALT_VISION')
    if any(v is not None and v < 0 for v in (args.min_free_ram_gib, args.min_free_vram_mib, args.ram_reserve_mib, args.pool_workers)):
        parser.error('Minimum free memory, RAM reserve, and worker count must be nonnegative')
    if args.resident_budget_gib is not None:
        import math
        if not math.isfinite(args.resident_budget_gib) or args.resident_budget_gib <= 0:
            parser.error('--resident-budget-gib must be a finite number > 0')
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
        if not args.short_read:
            parser.error('--short-read needs a threshold or auto')
        rows = args.short_read.lstrip('0') or '0'
        if (not args.short_read.isascii() or not args.short_read.isdecimal() or len(rows) > 10 or int(rows) > 2**31 - 1):
            parser.error('--short-read must be auto or a nonnegative token count up to 2147483647')
        args.short_read = rows
    if args.dm_a3b and (args.queue_cost or args.vram_value):
        parser.error('host expert scheduling requires device planning off')
    if args.plan and args.inspect:
        parser.error('choose --plan or --inspect')
    if args.download and not (args.repo and args.revision and args.artifact):
        parser.error('--download requires --repo, --revision COMMIT and --artifact')
    if args.repo and not args.revision:
        parser.error('specify --revision explicitly')
    if args.max_context < 0 or args.max_context >= 2**31:
        parser.error('--max-context must be 0 (auto) or a positive 32-bit integer')
    if args.gpu_mode not in (None, 'peer', 'split'):
        parser.error('invalid GPU mode')
    for attr in ('components', 'engine_bin', 'state', 'download_dir'):
        setattr(args, attr, getattr(args, attr).expanduser().resolve())
    args.library = [path.expanduser().resolve() for path in args.library]
    return args


def _remote(args):
    from serve.local import hub
    info = hub.describe(args.repo, args.revision, args.artifact)
    if args.backend != 'auto' and info.get('backend') and info['backend'] != args.backend:
        raise Problem('unsupported_format', 'The selected backend cannot load this format')
    if not args.download:
        return info
    if args.revision != info['sha']:
        raise Problem('invalid_artifact', 'Repeat --download with --revision ' + info['sha'])
    last = -1

    def progress(done, total):
        nonlocal last
        percent = 100 * done // max(1, total)
        if percent != last:
            print(f'{percent}%  {done}/{total} bytes', file=sys.stderr, flush=True)
            last = percent

    path = hub.download(info, args.download_dir, progress, threading.Event())
    return dict(info, local=str(path))


def _serve(args, selection):
    from serve.local.gateway import Server
    from serve.local.library import Library
    from serve.local.manager import Manager
    manager = Manager()
    library = Library(args, manager)
    if selection:
        library.add(selection.path)
    port = 0 if args.inspect else args.port or 19940
    try:
        server = Server(port, library)
    except OSError as exc:
        raise Problem('port_unavailable', f'Cannot bind 127.0.0.1:{port}; choose another --port') from exc
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    if hasattr(signal, 'SIGBREAK'):
        signal.signal(signal.SIGBREAK, lambda *_: stop.set())
    started = False
    try:
        if selection:
            manager.register(selection)
        threading.Thread(target=server.serve_forever, name='local-server', daemon=True).start()
        started = True
        if args.inspect:
            client = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=10)
            try:
                for route in ('/health', '/v1/status'):
                    client.request('GET', route)
                    response = client.getresponse()
                    data = json.loads(response.read())
                    if response.status != 200 or not data or data.get('loaded') or data.get('max_context', selection.facts['context']) != selection.facts['context']:
                        raise Problem('registration_failed', f'Unexpected registration result: {route}')
            finally:
                client.close()
            return dict(status='registered', loaded=False, plan=selection.facts)
        threading.Thread(target=manager.idle, name='worker-idle', daemon=True).start()
        print(f'Basalt Ampere Next  http://127.0.0.1:{port}/library  API: http://127.0.0.1:{port}/v1', flush=True)
        if selection:
            print(f"{selection.args.alias} | {selection.backend} | context {selection.facts['context']} | first request loads weights", flush=True)
        while not stop.wait(.5):
            pass
    finally:
        if started:
            server.shutdown()
        server.server_close()
        library.stop()
        manager.close()


def run(args):
    if args.examples:
        from serve.local.hub import EXAMPLES
        return EXAMPLES
    if args.install:
        result = runner(args.install).install(args.components)
        return result or {'installed': args.install}
    if args.repo:
        return _remote(args)
    if args.download_dir.is_dir() and not args.library and (args.allow_downloads or not args.model):
        args.library.append(args.download_dir)
    selection = None
    if args.model:
        selection = plan(select(Path(args.model), args.artifact), args)
        if args.plan:
            return selection.facts
    elif args.plan or args.inspect or not (args.library or args.allow_downloads):
        raise Problem('invalid_artifact', 'Choose --model FILE_OR_DIR, --library DIRECTORY or --repo OWNER/NAME')
    return _serve(args, selection)


def main():
    args = arguments()
    try:
        result = run(args)
        if result is not None:
            if args.inspect and not args.json:
                print('PASS /health /v1/status unloaded')
            print(json.dumps(result, indent=None if args.json else 2, ensure_ascii=False, default=str))
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, http.client.HTTPException) as exc:
        error = exc if isinstance(exc, Problem) else Problem('invalid_artifact', str(exc))
        if args.json:
            print(json.dumps(error.payload()))
        else:
            print(f'{error.code}: {error}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
