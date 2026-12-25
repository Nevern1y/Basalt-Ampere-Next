"""Private single-slot HTTP worker. Run with the component Python -I, never from a model directory."""
import hmac
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import select
import socket
import sys
import time
import uuid

os.environ.update(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false',
                  HF_HUB_DISABLE_PROGRESS_BARS='1', TRANSFORMERS_VERBOSITY='error')

import torch
from jinja2 import TemplateError
from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream
from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig, PreTrainedTokenizerFast
from transformers.models.auto.auto_factory import _get_model_class

sys.path.append(str(Path(__file__).resolve().parents[2]))
from serve.local import Problem
from serve.local.transformers import _inspect


def load(path, identity):
    data = _inspect(path)
    if identity != data['facts']['artifact_id']:
        raise Problem('invalid_artifact', 'The model changed after planning.')
    # Pass data, not a repository, to the runtime. There is no directory search,
    # model-supplied import, generation plugin, pickle or fallback checkpoint.
    config = {k: v for k, v in data['config'].items() if not k.startswith('_') and k not in
              ('attn_implementation', 'experts_implementation', 'use_kernels', 'kernels', 'name_or_path')}
    arch = config.pop('model_type')
    cfg = AutoConfig.for_model(arch, **config)
    tokenizer = Tokenizer.from_file(str(data['tokenizer']))
    special = {}
    for source in (data['special'], data['token']):
        for key in ('bos_token', 'eos_token', 'pad_token', 'unk_token', 'sep_token'):
            value = source.get(key)
            if isinstance(value, dict):
                value = value.get('content')
            if isinstance(value, str):
                special[key] = value
    tok = PreTrainedTokenizerFast(tokenizer_object=tokenizer, chat_template=data['template'], **special)
    weights = {}
    for file in data['files']:
        weights.update(load_file(str(file), device='cpu'))
    model_class = _get_model_class(cfg, AutoModelForCausalLM._model_mapping)
    model, info = model_class.from_pretrained(
        None, config=cfg, state_dict=weights, dtype=torch.float32, local_files_only=True,
        use_safetensors=True, output_loading_info=True)
    if info['missing_keys'] or info['mismatched_keys'] or info.get('error_msgs'):
        raise Problem('incompatible_layout', 'Missing or incompatible checkpoint tensors.')
    if len(tok) > model.get_input_embeddings().weight.shape[0]:
        raise Problem('incompatible_layout', 'Tokenizer vocabulary exceeds model embeddings.')
    for name in ('eos_token_id', 'bos_token_id', 'pad_token_id'):
        value = data['generation'].get(name, getattr(model.generation_config, name, None))
        setattr(model.generation_config, name, value if value is not None else getattr(tok, name))
    return model.eval(), tok


def require(test, message, code='invalid_request'):
    if not test:
        raise Problem(code, message)


def prepare(body, chat, tok, model, context, alias):
    require(isinstance(body, dict), 'Expected JSON object.')
    require(body.get('model', alias) == alias, 'Unknown model.')
    key = 'messages' if chat else 'prompt'
    require(not body.keys() - {key, 'model', 'stream', 'stream_options', 'temperature', 'top_p', 'top_k',
                               'stop', 'max_tokens', 'max_completion_tokens', 'seed', 'n', 'user'},
            'Unsupported request option for CPU generation.', 'unsupported_feature')
    require(type(body.get('stream', False)) is bool and body.get('n', 1) == 1, 'Expected boolean stream and n=1.')
    options = body.get('stream_options', {})
    require(isinstance(options, dict) and not options.keys() - {'include_usage'} and
            type(options.get('include_usage', False)) is bool, 'Invalid stream_options.')
    stops = body.get('stop')
    if stops is None:
        stops = []
    if isinstance(stops, str):
        stops = [stops]
    require(isinstance(stops, list) and len(stops) <= 4 and all(isinstance(s, str) and 0 < len(s) <= 1024 for s in stops),
            'Expected up to four nonempty stop strings.')
    prompt = body.get(key)
    if chat:
        require(tok.chat_template, 'This model is completion-only.', 'unsupported_feature')
        require(isinstance(prompt, list) and prompt and all(
            isinstance(m, dict) and m.keys() == {'role', 'content'} and m['role'] in ('user', 'assistant', 'system')
            and isinstance(m['content'], str) for m in prompt), 'Expected plain text messages.', 'unsupported_feature')
        prompt = tok.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    require(isinstance(prompt, str) and prompt, 'Expected a non-empty text prompt.')
    ids = tok.encode(prompt, add_special_tokens=not chat)
    require(ids and len(ids) < context, 'Prompt exceeds context or contains no tokens.', 'context_length_exceeded')
    require(not ('max_tokens' in body and 'max_completion_tokens' in body), 'Use only one token limit.')
    limit = body.get('max_tokens', body.get('max_completion_tokens', min(128, context - len(ids))))
    require(type(limit) is int and limit > 0, 'Expected a positive token limit.')
    require(limit + len(ids) <= context, 'Prompt plus generation exceeds context.', 'context_length_exceeded')
    temp, top_p, top_k = body.get('temperature', 1), body.get('top_p', 1), body.get('top_k', 0)
    require(type(temp) in (int, float) and 0 <= temp <= 2 and type(top_p) in (int, float) and 0 < top_p <= 1
            and type(top_k) is int and 0 <= top_k <= 2**31, 'Invalid temperature, top_p or top_k.')
    seed = body.get('seed')
    if seed is not None:
        require(type(seed) is int and 0 <= seed < 2**63, 'Invalid seed.')
        torch.manual_seed(seed)
    defaults = model.generation_config
    eos = defaults.eos_token_id
    pad = defaults.pad_token_id
    if pad is None and eos is not None:
        pad = eos[0] if isinstance(eos, list) else eos
    config = GenerationConfig(max_new_tokens=limit, eos_token_id=eos, pad_token_id=pad, bos_token_id=defaults.bos_token_id,
                              do_sample=temp > 0, temperature=float(temp) if temp else 1.,
                              top_p=float(top_p) if temp else 1., top_k=top_k if temp else 50)
    return torch.tensor([ids]), config, stops


class Output:
    """Synchronous generate() streamer; hold only a possible stop-string suffix."""
    def __init__(self, handler, tok, stops, emit):
        self.handler, self.stops, self.emit = handler, stops, emit
        self.decoder = DecodeStream(skip_special_tokens=True)
        self.backend = tok.backend_tokenizer
        self.pending = ''
        self.count = 0
        self.prompt = True
        self.stopped = False
        self.last = None

    def put(self, value):
        if self.prompt:
            self.prompt = False
            return
        # generate may already have prefetched a token before checking the stop criterion.
        if self.stopped:
            return
        sock = self.handler.connection
        if select.select([sock], [], [], 0)[0] and not sock.recv(1, socket.MSG_PEEK):
            raise ConnectionAbortedError()
        self.count += 1
        self.last = value.item()
        self.pending += self.decoder.step(self.backend, self.last) or ''
        match = min((self.pending.index(s) for s in self.stops if s in self.pending), default=None)
        if match is not None:
            self.emit(self.pending[:match])
            self.pending = ''
            self.stopped = True
        else:
            cut = len(self.pending)
            for s in self.stops:
                pos = self.pending.find(s[0], max(0, len(self.pending) - len(s) + 1))
                while pos >= 0 and pos < cut:
                    if s.startswith(self.pending[pos:]):
                        cut = pos
                        break
                    pos = self.pending.find(s[0], pos + 1)
            if cut:
                self.emit(self.pending[:cut])
                self.pending = self.pending[cut:]

    def end(self):
        if self.pending:
            self.emit(self.pending)

    def __call__(self, input_ids, scores, **kwargs):
        return self.stopped


class Handler(BaseHTTPRequestHandler):
    timeout = 30

    def log_message(self, *args):
        pass  # No prompts or request targets in logs.

    def reply(self, status, payload):
        raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def authorize(self):
        if self.server.key and not hmac.compare_digest(self.headers.get('Authorization', '').encode(), self.server.key):
            self.reply(401, {'error': {'code': 'unauthorized'}})
            return False
        return True

    def do_GET(self):
        if self.authorize():
            if self.path == '/health':
                self.reply(200, {'status': 'ok'})
            else:
                self.reply(404, {'error': {'code': 'not_found'}})

    def do_POST(self):
        if not self.authorize():
            return
        path = self.path.split('?', 1)[0]
        chat = path == '/v1/chat/completions'
        server = self.server
        try:
            require(chat or path == '/v1/completions', 'Unknown endpoint.')
            length = int(self.headers.get('Content-Length', '0'))
            require(0 < length <= 4 << 20, 'Invalid request length.')
            body = json.loads(self.rfile.read(length))
            if server.reproducible and isinstance(body, dict) and body.get('seed') is None:
                body['seed'] = 0
            ids, config, stops = prepare(body, chat, server.tok, server.model, server.context, server.alias)
        except Problem as exc:
            return self.reply(400, exc.payload())
        except (ValueError, TypeError, KeyError, RecursionError, OverflowError, TemplateError):
            return self.reply(400, Problem('invalid_request', 'Invalid request or prompt for this tokenizer.').payload())
        streaming = body.get('stream', False)
        envelope = dict(id=('chatcmpl-' if chat else 'cmpl-') + uuid.uuid4().hex, created=int(time.time()),
                        model=server.alias, object=('chat.completion.chunk' if streaming else 'chat.completion')
                        if chat else 'text_completion')
        chunks = []

        def event(choices, **extra):
            self.wfile.write(b'data: ' + json.dumps(dict(envelope, choices=choices, **extra)).encode() + b'\n\n')

        def choice(text, reason=None):
            row = dict(index=0, finish_reason=reason)
            if chat:
                row['delta' if streaming else 'message'] = dict(content=text) if streaming else dict(role='assistant', content=text)
            else:
                row['text'] = text
            return row

        def emit(text):
            if text:
                if streaming:
                    event([choice(text)])
                else:
                    chunks.append(text)

        out = Output(self, server.tok, stops, emit)
        try:
            if streaming:
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                if chat:
                    event([dict(index=0, delta=dict(role='assistant'), finish_reason=None)])
            server.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=config,
                                  streamer=out, stopping_criteria=[out])
            n = ids.shape[-1]
            usage = dict(prompt_tokens=n, completion_tokens=out.count, total_tokens=n + out.count)
            eos = config.eos_token_id
            eos_list = (eos if isinstance(eos, list) else [eos]) if eos is not None else []
            reason = 'stop' if out.stopped or out.last in eos_list else 'length'
            if streaming:
                event([choice('', reason)])
                if body.get('stream_options', {}).get('include_usage'):
                    event([], usage=usage)
                self.wfile.write(b'data: [DONE]\n\n')
            else:
                self.reply(200, dict(envelope, choices=[choice(''.join(chunks), reason)], usage=usage))
        except (ConnectionError, TimeoutError):
            return
        except (ValueError, RuntimeError, MemoryError, IndexError) as exc:
            error = dict(error=dict(code='generation_error', message=f'CPU generation failed: {type(exc).__name__}'))
            if streaming:
                self.wfile.write(b'data: ' + json.dumps(error).encode() + b'\n\n')
            else:
                self.reply(500, error)


def main():
    path, identity, context, alias, port, reproducible = sys.argv[1:]
    torch.set_num_threads(min(8, torch.get_num_threads()))
    torch.use_deterministic_algorithms(bool(int(reproducible)))
    model, tok = load(Path(path), identity)
    key = os.environ.pop('BASALT_WORKER_KEY', '')
    with HTTPServer(('127.0.0.1', int(port)), Handler) as server:
        server.key = ('Bearer ' + key).encode() if key else None
        server.model, server.tok = model, tok
        server.reproducible = bool(int(reproducible))
        server.context, server.alias = int(context), alias
        server.serve_forever()


if __name__ == '__main__':
    main()
