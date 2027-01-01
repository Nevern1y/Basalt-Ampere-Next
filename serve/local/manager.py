"""A model owns its worker, private loopback channel and state. Never retarget a live request."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
import hashlib
import http.client
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import tempfile
import threading
import time

from serve import ROOT
from serve.engine import lifeline
from serve.local import Problem
from serve.local.catalog import Selection, runner


@contextmanager
def lease(folder: Path, resource: str):
    """The OS drops this lock on exit, even on a crash. Do not unlink another process's inode."""
    folder.mkdir(parents=True, exist_ok=True)
    name = hashlib.sha256(resource.encode()).hexdigest()
    with (folder / (name + '.lock')).open('a+b') as stream:
        try:
            if os.name == 'nt':
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise Problem('resource_busy', f'{resource} is in use by another local instance; unload it first') from exc
        yield


def _environment(selection, home, temp):
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(
        ('HF_', 'HUGGING_FACE_', 'HUGGINGFACE_', 'LLAMA_', 'GGML_', 'MTMD_', 'BASALT_', 'PYTHON'))}
    env.update(HOME=str(home), USERPROFILE=str(home), XDG_CACHE_HOME=str(home / '.cache'),
               TMPDIR=str(temp), TEMP=str(temp), TMP=str(temp), HF_HUB_OFFLINE='1',
               HF_HUB_DISABLE_TELEMETRY='1', PYTHONNOUSERSITE='1', PYTHONUTF8='1')
    if os.name == 'nt':
        env.update(APPDATA=str(home / 'AppData/Roaming'), LOCALAPPDATA=str(home / 'AppData/Local'))
        for key in ('APPDATA', 'LOCALAPPDATA'):
            Path(env[key]).mkdir(parents=True, exist_ok=True)
    if selection.backend == 'basalt':
        env['PYTHONPATH'] = os.pathsep.join([str(ROOT), str(ROOT / 'deps'), str(ROOT / 'tools'),
                                             *filter(None, os.environ.get('PYTHONPATH', '').split(os.pathsep))])
        env['PATH'] = os.pathsep.join([str(selection.args.engine_bin.parent), str(ROOT / 'bin'), env.get('PATH', '')])
        env.update(runner('basalt').environment(selection.path, selection.args, selection.facts))
    elif selection.backend == 'llama':
        env['CUDA_VISIBLE_DEVICES'] = ','.join(d['uuid'] for d in selection.facts['devices'])
    return env


class Worker:
    def __init__(self, selection: Selection):
        self.selection = selection
        self.resources = ExitStack()
        self.process: subprocess.Popen | None = None
        self.actual_at_load = None
        self.key = secrets.token_hex(32)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            self.port = sock.getsockname()[1]

    def alive(self):
        return self.process is not None and self.process.poll() is None

    def _command(self):
        item = self.selection
        return runner(item.backend).command(item.path, item.args, item.facts, self.port)

    def start(self, stopping):
        item = self.selection
        folder = item.args.state / 'sessions' / item.state_key
        self.resources.enter_context(lease(item.args.state / 'locks', 'cache:' + item.state_key))
        home = folder / 'home'
        home.mkdir(parents=True, exist_ok=True)
        temp = Path(self.resources.enter_context(tempfile.TemporaryDirectory(dir=folder)))
        env = _environment(item, home, temp)
        args = self._command()
        if item.backend == 'basalt':
            keyfile = temp / 'access'
            keyfile.write_text(self.key, encoding='ascii')
            args += ['--image-remote-only', '--api-key-file', str(keyfile)]
        elif item.backend == 'llama':
            env['LLAMA_API_KEY'] = self.key
        else:
            env['BASALT_WORKER_KEY'] = self.key
        cwd = Path(args[0]).parent if item.backend == 'llama' else folder
        with (folder / 'worker.log').open('wb') as log:
            self.process = lifeline.popen(args, cwd=cwd, stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=env)
        deadline = time.monotonic() + 600
        while not stopping.is_set() and time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise Problem('load_failed', f'{item.backend} exited with {self.process.returncode}; inspect sessions/{item.state_key}/worker.log')
            try:
                code, result = self.fetch('GET', '/health', timeout=2)
                if code == 200 and result.get('status') == 'ok':
                    if not self._owns_listener():
                        raise Problem('port_unavailable', 'Private port conflict: listener is not the launched worker')
                    if item.backend == 'basalt' and (result.get('model') != item.args.alias or result.get('loaded')):
                        raise Problem('load_failed', 'Native lazy registration returned the wrong model or load state')
                    return
            except (OSError, http.client.HTTPException):
                pass
            stopping.wait(.1)
        raise Problem('load_failed', 'Timed out or stopped waiting for backend readiness')

    def _owns_listener(self):
        # Venv launchers may forward to a child interpreter on Windows.
        import psutil
        assert self.process is not None
        try:
            root = psutil.Process(self.process.pid)
            for child in [root, *root.children(recursive=True)]:
                for channel in child.net_connections(kind='tcp4'):
                    if channel.status == psutil.CONN_LISTEN and channel.laddr == ('127.0.0.1', self.port):
                        return True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return False
        return False

    @property
    def headers(self):
        return {'Authorization': 'Bearer ' + self.key, 'Content-Type': 'application/json', 'Connection': 'close'}

    def fetch(self, method, path, timeout=30):
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=timeout)
        try:
            conn.request(method, path, b'{}' if method == 'POST' else None, self.headers)
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    def close(self):
        try:
            proc = self.process
            if proc is not None and proc.poll() is None:
                try:
                    if os.name == 'nt' and self.selection.backend == 'basalt':
                        # Windows TerminateProcess skips Python cleanup. Release CUDA first.
                        try:
                            self.fetch('POST', '/unload', timeout=8)
                        except (OSError, ValueError, http.client.HTTPException):
                            pass
                    if os.name == 'nt' and proc.poll() is None:
                        # A venv redirector may still have children even on a failed startup, before /health.
                        import psutil
                        try:
                            children = psutil.Process(proc.pid).children(recursive=True)
                        except psutil.NoSuchProcess:
                            children = []
                        for child in reversed(children):
                            try:
                                child.terminate()
                            except psutil.NoSuchProcess:
                                pass
                        _, live = psutil.wait_procs(children, timeout=10)
                        for child in live:
                            try:
                                child.kill()
                            except psutil.NoSuchProcess:
                                pass
                    if proc.poll() is None:
                        proc.terminate()
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        finally:
            self.resources.close()


class Manager:
    worker_type = Worker

    def __init__(self):
        self.lock = threading.RLock()
        self.start_lock = threading.Lock()
        self.stopping = threading.Event()
        self.selected = None
        self.worker = None
        self.state = 'empty'
        self.error = None
        self.generated = False
        self.active = 0
        self.last_used = time.monotonic()
        self.changing = False
        self.gpu = ExitStack()

    def status(self):
        with self.lock:
            if self.worker and not self.worker.alive():
                self.state = 'error'
                self.error = 'Worker exited; unload or retry the model'
            return dict(state=self.state, generated=self.generated, active=self.active, changing=self.changing,
                        actual_at_load=self.worker.actual_at_load if self.worker and self.state == 'ready' else None,
                        error=self.error, plan=self.selected.facts if self.selected else None)

    def _stop(self):
        with self.lock:
            previous, self.worker = self.worker, None
        try:
            if previous:
                previous.close()
        finally:
            self.gpu.close()

    @contextmanager
    def _change(self):
        with self.lock:
            if self.active or self.changing:
                raise Problem('resource_busy', 'Wait for running and queued requests or cancel them before switching')
            self.changing = True
        try:
            with self.start_lock:
                yield
        finally:
            with self.lock:
                self.changing = False

    def register(self, selection, *, load=False):
        with self._change():
            self._stop()
            with self.lock:
                self.selected = selection
                self.generated = False
                self.error = None
                self.state = 'registered'
            if load or selection.backend == 'basalt' and (selection.args.inspect or not selection.facts.get('conversion')):
                self._start(load)

    def unload(self, alias=None, *, if_idle_for=None):
        with self._change():
            if if_idle_for is not None:
                with self.lock:
                    if self.state != 'ready' or time.monotonic() - self.last_used < if_idle_for:
                        return False
            self._check(alias)
            self._stop()
            with self.lock:
                self.state = 'registered'
                self.error = None
                self.generated = False
            return True

    def _check(self, alias):
        if not self.selected or alias is not None and alias != self.selected.args.alias:
            raise Problem('model_not_found', 'Select a registered model from /v1/models')

    def _reserve(self, item):
        # Shared between launcher ports and distinct state directories for this OS user.
        for device in item.facts['devices']:
            if device.get('uuid'):
                self.gpu.enter_context(lease(Path.home() / '.cache/basalt/locks', device['uuid']))

    def _start(self, load):
        if self.stopping.is_set():
            raise Problem('load_failed', 'Server is stopping')
        if self.worker and not self.worker.alive():
            self._stop()
            self.generated = False
        if self.worker and (not load or self.state == 'ready'):
            return self.worker
        with self.lock:
            self.state = 'loading' if load else 'registering'
            self.error = None
        worker = self.worker
        assert self.selected is not None
        try:
            if load:
                item = self.selected.refresh()
                self._reserve(item)
                if worker and item.state_key != self.selected.state_key:
                    worker.close()
                    worker = self.worker = None
                self.selected = item
            if worker is None:
                worker = self.worker_type(self.selected)
                worker.start(self.stopping)
            if load and self.selected.backend == 'basalt':
                code, result = worker.fetch('POST', '/v1/load', timeout=900)
                if code != 200:
                    raise Problem('load_failed', str(result.get('error', {}).get('message', 'Engine refused load')))
                if not result.get('loaded') or result.get('context', {}).get('native') != self.selected.facts['context']:
                    raise Problem('load_failed', 'Native engine did not load the planned context')
                actual = result.get('actual')
                expected = self.selected.facts
                for field in ('dense_prefill', 'attention'):
                    if field in expected and (not isinstance(actual, dict) or actual.get(field) != expected[field]
                                              or actual.get('kv') != expected['kv']):
                        raise Problem('load_failed', f'Native engine did not preserve the planned {field} or KV setting')
                if 'atx_activations' in expected:
                    if not isinstance(actual, dict):
                        raise Problem('load_failed', 'Native engine did not report the active ATX settings')
                    for key in ('atx_activations', 'kv', 'spec'):
                        if actual.get(key) != expected[key]:
                            raise Problem('load_failed', f'Native engine did not preserve the planned {key} setting')
                    if actual.get('drafter') != (expected['drafter'] or None):
                        raise Problem('load_failed', 'Native engine did not preserve the planned drafter')
                if isinstance(actual, dict):
                    if actual.get('slots') != expected['slots']:
                        raise Problem('load_failed', 'Native engine did not preserve the planned slot count')
                    if actual.get('vision') != expected['vision']:
                        raise Problem('load_failed', 'Native engine did not preserve the planned vision setting')
                worker.actual_at_load = actual
            with self.lock:
                self.worker = worker
                self.state = 'ready' if load else 'registered'
            return worker
        except (Problem, OSError, ValueError, subprocess.SubprocessError, http.client.HTTPException) as exc:
            with self.lock:
                self.state, self.error, self.worker = 'error', str(exc), None
                self.generated = False
            try:
                if worker:
                    worker.close()
            finally:
                self.gpu.close()
            if isinstance(exc, Problem):
                raise
            raise Problem('load_failed', str(exc)) from exc

    @contextmanager
    def request(self, alias, *, load, validate=None):
        with self.lock:
            if self.changing:
                raise Problem('resource_busy', 'Model is changing; retry after registration')
            self._check(alias)
            if validate:
                validate(self.selected)
            self.active += 1
        try:
            with self.start_lock:
                worker = self._start(load)
            yield worker
        finally:
            with self.lock:
                self.active -= 1
                self.last_used = time.monotonic()

    def idle(self):
        while not self.stopping.wait(5):
            with self.lock:
                if self.state != 'ready' or self.active or self.changing or time.monotonic() - self.last_used < 300:
                    continue
            try:
                self.unload(if_idle_for=300)
            except Problem:
                continue

    def close(self):
        self.stopping.set()
        with self.start_lock:
            self._stop()
