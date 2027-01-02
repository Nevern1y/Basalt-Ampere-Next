"""Loopback frontend. Only the native server receives the native API surface."""
from __future__ import annotations

import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
import json
import mimetypes
import os
import select
import socket
import threading
from typing import cast
from urllib.parse import unquote

from serve import ROOT
from serve.handler import HTTP_BODY_S, _serves, request_path
from serve.handler_body import BadBody, _client_gone, body_reading
from serve.local import Problem
from serve.local.catalog import runner
from serve.local.stream_result import GenerationResult
from serve.security import FORWARDING_HEADERS, FORWARDING_PREFIXES

WEB = ROOT / 'serve/web'
GENERATION = {'/v1/chat/completions': 'chat', '/v1/completions': 'completion', '/v1/responses': 'responses',
              '/v1/messages': 'chat', '/api/v1/generate': 'completion', '/api/extra/generate/stream': 'completion'}
STATUS = ('/v1/status', '/health', '/api/health', '/v1/models', '/models')
STREAMS = ('/api/logs/stream', '/api/state/stream')
ERRORS = {'resource_busy': 409, 'model_not_found': 404, 'load_failed': 503, 'forbidden': 403, 'backend_missing': 503}


def validate(item, path, data):
    features = item.facts['features']
    if item.backend != 'basalt' and path not in ('/v1/completions', '/v1/chat/completions', '/v1/responses'):
        raise Problem('unsupported_feature', f'{path} requires the native API')
    required = {GENERATION[path]} if path in GENERATION else set()
    if data.get('tools') or data.get('tool_choice') not in (None, 'none'):
        required.add('tools')
    if data.get('reasoning_effort') not in (None, 'none') or data.get('enable_thinking'):
        required.add('reasoning')
    if isinstance(data.get('response_format'), dict) and data['response_format'].get('type') == 'json_schema':
        required.add('json_schema')
    messages = data.get('messages', data.get('input'))
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict):
                continue
            content = message.get('content', message)
            for part in content if isinstance(content, list) else [content]:
                if isinstance(part, dict) and part.get('type') in ('image_url', 'input_image', 'image'):
                    required.add('vision')
    missing = required.difference(features)
    if missing:
        raise Problem('unsupported_feature', 'Unavailable with this model and backend: ' + ', '.join(sorted(missing)))
    if item.backend == 'llama':
        runner('llama').validate_request(path, data, item.facts)


class Server(ThreadingHTTPServer):
    allow_reuse_address = os.name != 'nt'

    def server_bind(self):
        if os.name == 'nt':
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def __init__(self, port, library):
        self.library = library
        super().__init__(('127.0.0.1', port), Gateway)


class Gateway(body_reading(SimpleNamespace(max_payload=32 << 20)), BaseHTTPRequestHandler):
    @property
    def local(self):
        return cast(Server, self.server)

    timeout = HTTP_BODY_S
    disable_nagle_algorithm = True
    sent = False

    def _disconnected(self):
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            return bool(readable) and _client_gone(self.connection)
        except (OSError, ValueError):
            return True

    def log_message(self, format, *args):
        # No URLs, prompts or API keys in the access log.
        return

    def _send(self, code, mime, body):
        self.send_response(code)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('X-Frame-Options', 'DENY')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.end_headers()
        self.sent = True
        self.wfile.write(body)

    def _json(self, data, code=200):
        if not self.sent:
            self._send(code, 'application/json; charset=utf-8', json.dumps(data, ensure_ascii=False).encode())

    def _secure(self):
        hosts = self.headers.get_all('Host', [])
        port = self.local.server_port
        if len(hosts) != 1 or hosts[0].lower() not in (f'127.0.0.1:{port}', f'localhost:{port}', 'localhost', '127.0.0.1'):
            raise Problem('forbidden', 'Loopback Host required')
        origins = self.headers.get_all('Origin', [])
        names = [k.lower().replace('_', '-') for k in self.headers]
        if (origins and origins != ['http://' + hosts[0]]) or self.headers.get('Sec-Fetch-Site') in ('cross-site', 'same-site') or any(
                n in FORWARDING_HEADERS or n.startswith(FORWARDING_PREFIXES) for n in names):
            raise Problem('forbidden', 'Local same-origin requests only')
        if self.headers.defects or len(self.headers.get_all('Content-Length', [])) > 1:
            raise Problem('invalid_request', 'Malformed request headers')
        if 'Transfer-Encoding' in self.headers and ('Content-Length' in self.headers or not self._chunked()):
            raise Problem('invalid_request', 'Ambiguous body encoding')
        if self.command == 'POST' and origins and not self._is_json_content_type():
            raise Problem('forbidden', 'JSON required')

    def do_GET(self):
        try:
            self._secure()
            self._dispatch(request_path(self.path))
        except BadBody as exc:
            self._json(Problem('invalid_request', str(exc)).payload(), exc.status)
        except Problem as exc:
            self._json(exc.payload(), ERRORS.get(exc.code, 400))
        except (ValueError, RecursionError) as exc:
            self._json(Problem('invalid_request', str(exc)).payload(), 400)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            if not self.sent and not self._disconnected():
                self._json(Problem('load_failed', 'Backend connection closed').payload(), 502)
        except (OSError, http.client.HTTPException):
            self._json(Problem('load_failed', 'Local worker disconnected; check its log and retry').payload(), 502)

    do_POST = do_GET

    def _dispatch(self, path):
        lib = self.local.library
        manager = lib.manager
        post = self.command == 'POST'
        if lib.args.no_ui and (path in ('/library', '/native') or path.startswith('/api/library/') or not _serves(path, 'no_ui')):
            return self.send_error(404)
        if not post and path in ('', '/library', '/native', '/api-monitor'):
            page = 'index.html' if path in ('/native', '/api-monitor') else 'library.html'
            return self._send(200, 'text/html; charset=utf-8', (WEB / page).read_bytes())
        if not post and path.startswith(('/web/', '/fonts/')):
            _, group, name = path.split('/', 2)
            folder = WEB if group == 'web' else WEB / 'fonts'
            file = folder / name
            if (not name.isascii() or '/' in name or '\\' in name or ':' in name or
                    file.suffix not in ('.woff2', '.js', '.css', '.png', '.svg', '.webp') or not file.is_file()):
                return self.send_error(404)
            mime = 'text/javascript' if file.suffix == '.js' else mimetypes.guess_type(name)[0]
            return self._send(200, mime or 'application/octet-stream', file.read_bytes())
        if path.startswith('/api/library/'):
            if self.headers.get('X-Basalt-Library') != '1':
                raise Problem('forbidden', 'Use the local model library')
            if not post and path == '/api/library/status':
                return self._json(lib.status())
            if not post or not self._is_json_content_type():
                raise Problem('invalid_request', 'POST application/json required')
            return self._json(lib.control(path.split('/')[-1], self._object(self._body(16384))))
        if not post and (path in STATUS or path.startswith(('/models/', '/v1/models/'))):
            return self._status(manager, path)
        if not post and path in GENERATION:
            return self._json(Problem('invalid_request', 'Generation requires POST').payload(), 405)
        raw = self._body() if post else None
        data = self._object(raw) if raw else {}
        alias = data.get('model')
        if post and path in ('/v1/unload', '/unload', '/models/unload'):
            manager.unload(alias)
            return self._json({'status': 'unloaded', 'loaded': False, 'loading': False, 'local': manager.status()})
        if post and path in ('/v1/load', '/load', '/models/load'):
            with manager.request(alias, load=True):
                return self._status(manager, '/v1/status', loaded=True)
        if path in STREAMS and not post:
            # Dashboard observers must not prevent a switch. Their connection ends with the worker.
            with manager.lock:
                worker = manager.worker
            if not worker or worker.selection.backend != 'basalt':
                raise Problem('unsupported_feature', 'Native telemetry unavailable')
            return self._relay(worker, raw, False, watch_disconnect=True)
        generate = post and path in GENERATION
        with manager.request(alias, load=generate, validate=lambda item: validate(item, path, data)) as worker:
            self._relay(worker, raw, generate, watch_disconnect=generate)

    @staticmethod
    def _object(raw):
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise Problem('invalid_request', 'Expected a JSON object')
        return value

    def _status(self, manager, path, loaded=False):
        with manager.lock:
            summary = manager.status()
            item, worker = manager.selected, manager.worker
        facts = summary['plan'] or {}
        alias = facts.get('alias')
        row = {'id': alias, 'object': 'model', 'owned_by': facts.get('backend'), 'max_context': facts.get('context')}
        models = [row] if item else []
        if path not in STATUS and (not item or unquote(path.split('/models/', 1)[1]) != alias):
            raise Problem('model_not_found', 'Unknown model')
        native = {}
        if worker and item and item.backend == 'basalt' and summary['state'] != 'error':
            code, native = worker.fetch('GET', path)
            if code != 200:
                return self._json(native, code)
        if path in ('/health', '/api/health'):
            return self._json({'status': 'ok', 'service': 'basalt', 'model': alias, 'max_context': facts.get('context'),
                               'loaded': summary['state'] == 'ready', 'loading': summary['state'] == 'loading',
                               'images': 'vision' in facts.get('features', []), **native, 'api_key': False,
                               'backend': facts.get('backend'), 'state': summary['state'], 'generated': summary['generated']})
        if path == '/v1/status':
            default_plan = ({
                'context': facts.get('context'),
                'max_context': facts.get('context'),
                'slots': facts.get('slots'),
                'kv': facts.get('kv'),
                'draft_bytes': facts.get('draft_bytes'),
                'spec': facts.get('spec'),
                'drafter': facts.get('drafter') or None,
                'vision': facts.get('vision'),
                'gpu_mode': facts.get('gpu_mode'),
                'devices': facts.get('devices'),
            } if item else None)
            status = {'service': 'basalt', 'models': models, 'model': alias, 'backend': facts.get('backend'),
                      'loaded': summary['state'] == 'ready', 'loading': summary['state'] == 'loading',
                      'context': {'native': facts.get('context')}, 'vision': {'enabled': 'vision' in facts.get('features', [])},
                      'launch_plan': default_plan, **native,
                      'requested': facts.get('requested'),
                      'actual': native.get('actual') if summary['state'] == 'ready' else None,
                      'local': summary}
            if native.get('launch_plan') is None:
                status['launch_plan'] = default_plan
            if loaded:
                status['status'] = 'loaded'
            return self._json(status)
        if path in ('/models', '/v1/models'):
            return self._json(native or {'object': 'list', 'data': models, 'models': models})
        return self._json(native or row)

    def _relay(self, worker, raw, generate, *, watch_disconnect=False):
        conn = http.client.HTTPConnection('127.0.0.1', worker.port, timeout=1800)
        done = threading.Event()
        sock_lock = threading.Lock()
        watcher = None
        cancelled = False
        try:
            headers = worker.headers
            for name, value in self.headers.items():
                if name.lower().startswith('x-') or name.lower() in ('accept', 'anthropic-version', 'anthropic-beta'):
                    headers[name] = value
            conn.connect()
            sock = conn.sock
            assert sock is not None

            def disconnect():
                nonlocal cancelled
                while not done.wait(.2):
                    if self._disconnected():
                        cancelled = True
                        with sock_lock:
                            try:
                                sock.shutdown(socket.SHUT_RDWR)
                            except OSError:
                                pass
                        return

            if watch_disconnect:
                if self._disconnected():
                    return
                watcher = threading.Thread(target=disconnect, daemon=True, name='local-cancel')
                watcher.start()
            conn.request(self.command, self.path, raw, headers)
            with conn.getresponse() as response:
                self.send_response(response.status)
                for key in ('Content-Type', 'Content-Length', 'Retry-After', 'X-Request-Id', 'Cache-Control'):
                    value = response.getheader(key)
                    if value is not None:
                        self.send_header(key, value)
                self.send_header('Connection', 'close')
                self.end_headers()
                self.sent = True
                # Preserve streaming and backpressure without buffering or re-encoding completions.
                # A 200 may be followed by an SSE error, an interrupted stream, or no output.
                manager = self.local.library.manager
                result = None
                if generate and response.status == 200 and not manager.generated:
                    streaming = response.headers.get_content_type() == 'text/event-stream'
                    result = GenerationResult(request_path(self.path), streaming)
                while block := response.read1(65536):
                    self.wfile.write(block)
                    if result:
                        result.feed(block)
                if result and not cancelled and not response.length and result.success():
                    with manager.lock:
                        if manager.worker is worker:
                            manager.generated = True
        finally:
            done.set()
            if watcher is not None:
                watcher.join(timeout=2)
            with sock_lock:
                conn.close()
