import time, json, os, re, secrets, sys, gc, signal, threading, tempfile
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

base = Path(__file__).resolve().parent
sys.path.insert(0, str(base))
from guard import checked
import voice_route as voice
import prompt_gen as pgen
import opencode_prompt as ocp
import evolve
sys.path.append(str(base.parent / 'hooks'))
import personal
from fastcore import Editor
import mlx.core as mx

try:
    _info = mx.device_info()
    if _info.get('max_recommended_working_set_size'):
        mx.set_wired_limit(_info['max_recommended_working_set_size'])
except Exception:
    pass
mx.set_cache_limit(512 * 1024 ** 2)

cfg = json.loads((base / 'local.json').read_text())
model = cfg['model']
secret = cfg['token']
models = tuple(dict.fromkeys((model, 'Qwen3-4B-Instruct-2507-4bit', 'Qwen2.5-1.5B-Instruct-4bit')))
IDLE_UNLOAD_SECONDS = int(cfg.get('idle_unload_seconds', 300))
_NEEDS_EDIT = re.compile(r'(?i)(?:\b(?:ну|типа|короче|как бы|э+м*|ммм+|хм+)\b|\b([а-яёa-z]{2,})\s*,?\s+\1\b)')

_mlock = threading.Lock()
_pcache_lock = threading.Lock()
_preroute_lock = threading.Lock()
_preroute_timer = None
_preroute_cancel = None
_preroute_ev = None
_preroute_digest = None

_session_token = secrets.token_hex(32)
_session_path = voice.ticket_path.with_name('handy-session.json')
_prompt_cache = {}
_translate_cache = {}
_tcache_lock = threading.Lock()
_bg_key = None
_bg_cancel = None
_bg_done = None

engine = None
loaded = None
last = 0

def _clear_session_file():
    try:
        _session_path.unlink(missing_ok=True)
    except OSError:
        pass

def ensure_session_file(force=False):
    tmp_name = None
    try:
        if not _session_path.parent.exists():
            return
        if not force and _session_path.exists():
            return
        with tempfile.NamedTemporaryFile(mode='w', dir=_session_path.parent, delete=False) as tmp:
            tmp_name = tmp.name
            json.dump(dict(token=_session_token), tmp)
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, _session_path)
        tmp_name = None
    except OSError:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass

def _ensure_loaded_locked(name):
    global engine, loaded, last
    if loaded != name or engine is None:
        _release_locked()
        engine = Editor(base / name)
        loaded = name
        if name == model:
            voice.warmup(engine)
            pgen.warmup(engine)
    last = time.monotonic()
    return engine

def _release_locked():
    global engine, loaded
    engine = None
    loaded = None
    with _pcache_lock:
        _prompt_cache.clear()
    gc.collect()
    mx.clear_cache()

def _tcache_put(key, value):
    with _tcache_lock:
        if key in _translate_cache:
            _translate_cache.pop(key)
        elif len(_translate_cache) >= 32:
            _translate_cache.pop(next(iter(_translate_cache)))
        _translate_cache[key] = value


def _cache_put(key, value):
    with _pcache_lock:
        if key in _prompt_cache:
            _prompt_cache.pop(key)
        elif len(_prompt_cache) >= 8:
            _prompt_cache.pop(next(iter(_prompt_cache)))
        _prompt_cache[key] = value

def cancel_bg_prompt(except_key=None):
    with _pcache_lock:
        if _bg_cancel is not None and (except_key is None or _bg_key != except_key):
            _bg_cancel.set()

def schedule_bg_prompt(text, mode='clear'):
    global _bg_key, _bg_cancel, _bg_done
    if not cfg.get('bg_prompt_enabled', True):
        return
    t = text.strip()
    if not t or len(t) < 12 or len(t) > 1800 or '<|' in t or t[0] in '/$@':
        return
    key = (mode, t)
    with _pcache_lock:
        if key in _prompt_cache:
            return
        if _bg_key == key and _bg_done is not None and not _bg_done.is_set() and _bg_cancel is not None and not _bg_cancel.is_set():
            return
        if _bg_cancel is not None:
            _bg_cancel.set()
        cancel_ev = threading.Event()
        done_ev = threading.Event()
        _bg_key = key
        _bg_cancel = cancel_ev
        _bg_done = done_ev

    def worker():
        global last
        res = ''
        try:
            if not cancel_ev.is_set():
                if ocp.is_enabled(cfg, mode):
                    res = ocp.rewrite(t, mode, cfg, cancel_event=cancel_ev)
                if not res and not cancel_ev.is_set():
                    with _mlock:
                        if not cancel_ev.is_set():
                            eng = _ensure_loaded_locked(model)
                            res = pgen.rewrite(t, mode, eng, cancel_event=cancel_ev)
                            last = time.monotonic()
        except Exception:
            res = ''
        if res:
            _cache_put(key, res)
        done_ev.set()

    threading.Thread(target=worker, daemon=True).start()

def already_clean(s):
    t = s.strip()
    if not t or _NEEDS_EDIT.search(t):
        return False
    if t[0].islower():
        return False
    words = t.split()
    return len(words) <= 3 and t[-1] in '.!?'

def edit(s, name):
    global last
    if not s.strip() or len(s) > 1800 or '<|' in s or '```' in s:
        return s
    s, hits = personal.apply(s)
    if already_clean(s):
        last = time.monotonic()
        return s
    cancel_bg_prompt()
    pp_mode = cfg.get('post_process_mode', 'clear')
    if cfg.get('post_process_backend') == 'opencode' and ocp.is_enabled(cfg, pp_mode):
        try:
            out = ocp.rewrite(s, pp_mode, cfg)
            if out:
                evolve.record(s, out, cfg)
                return out
        except Exception:
            pass
    with _mlock:
        eng = _ensure_loaded_locked(name)
        try:
            return checked(s, eng.raw(s, hits))
        finally:
            last = time.monotonic()

def cancel_preroute():
    global _preroute_timer, _preroute_cancel, _preroute_ev, _preroute_digest
    with _preroute_lock:
        t = _preroute_timer
        c = _preroute_cancel
        ev = _preroute_ev
        d = _preroute_digest
        _preroute_timer = None
        _preroute_cancel = None
        _preroute_ev = None
        _preroute_digest = None
    if t is not None:
        t.cancel()
    if c is not None:
        c.set()
    if ev is not None:
        voice.finish_preroute(d, ev, None)

def schedule_preroute(reg, delay=0.0):
    global _preroute_timer, _preroute_cancel, _preroute_ev, _preroute_digest
    cancel_preroute()
    if not reg:
        return
    digest, text, ev = reg
    cancel_ev = threading.Event()
    quick = voice.quick(text)
    if quick is not None:
        voice.finish_preroute(digest, ev, quick)
        if delay <= 0:
            schedule_bg_prompt(text, 'clear')
        else:
            def bg_only():
                if not cancel_ev.is_set():
                    schedule_bg_prompt(text, 'clear')
            t = threading.Timer(delay, bg_only)
            t.daemon = True
            with _preroute_lock:
                _preroute_timer = t
                _preroute_cancel = cancel_ev
            t.start()
        return

    def worker():
        global last
        if cancel_ev.is_set():
            voice.finish_preroute(digest, ev, None)
            return
        result = ''
        try:
            remote_res = ocp.classify_route(text, cfg, cancel_event=cancel_ev)
            if remote_res is not None:
                result = remote_res
            else:
                cancel_bg_prompt()
                with _mlock:
                    if cancel_ev.is_set():
                        voice.finish_preroute(digest, ev, None)
                        return
                    eng = _ensure_loaded_locked(model)
                    result = voice.classify(text, eng)
                    last = time.monotonic()
        except Exception:
            result = ''
        if cancel_ev.is_set():
            voice.finish_preroute(digest, ev, None)
            return
        voice.finish_preroute(digest, ev, result)
        schedule_bg_prompt(text, 'clear')

    with _preroute_lock:
        _preroute_cancel = cancel_ev
        _preroute_ev = ev
        _preroute_digest = digest
        if delay > 0:
            t = threading.Timer(delay, worker)
            t.daemon = True
            _preroute_timer = t
            t.start()
        else:
            threading.Thread(target=worker, daemon=True).start()

def _read_exact(rfile, size):
    buf = bytearray()
    while len(buf) < size:
        chunk = rfile.read(size - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)

class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    def log_message(self, *args):
        pass
    def setup(self):
        super().setup()
        self.connection.settimeout(15)
    def reply(self, data, status=200, cors=False):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        if cors:
            self.send_header('Access-Control-Allow-Origin', voice.ORIGIN)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Connection', 'close')
        self.end_headers()
        self.wfile.write(body)
    def send_text(self, text):
        body = text.encode('utf-8')
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', voice.ORIGIN)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Type', 'text/plain; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Connection', 'close')
        self.end_headers()
        self.wfile.write(body)
    def auth(self):
        if self.headers.get('Origin') or not secrets.compare_digest(
            self.headers.get('Authorization', '').encode('utf-8'),
            ('Bearer ' + secret).encode('utf-8'),
        ):
            self.reply({}, 401)
            return False
        return True
    def _parse_len(self):
        try:
            return int(self.headers.get('Content-Length', '0'))
        except ValueError:
            return -1
    def do_GET(self):
        if not self.auth():
            return
        if self.path == '/status':
            return self.reply(dict(
                active=loaded,
                prompt_backend=cfg.get('prompt_backend', 'local'),
                opencode_model=cfg.get('opencode_model', ocp.DEFAULT_MODEL),
                mlx_bytes=mx.get_active_memory(),
                cache_bytes=mx.get_cache_memory(),
            ))
        self.reply({'object': 'list', 'data': [{'id': m, 'object': 'model', 'owned_by': 'local'} for m in dict.fromkeys(models)]})
    def do_POST(self):
        global last
        if self.path == '/voice/translate':
            origin = self.headers.get('Origin')
            size = self._parse_len()
            if self.headers.get('Host') != '127.0.0.1:' + str(cfg['port']) or origin not in (None, voice.ORIGIN) or not 66 < size <= 65536:
                return self.reply({}, 403, cors=True)
            raw_bytes = _read_exact(self.rfile, size)
            if raw_bytes is None:
                return self.reply({}, 400, cors=True)
            raw = raw_bytes.decode('utf-8', errors='replace')
            parts = raw.split('\n', 1)
            if len(parts) != 2 or not secrets.compare_digest(parts[0].encode('utf-8'), _session_token.encode('ascii')):
                return self.reply({}, 403, cors=True)
            text = parts[1].strip()
            if not text:
                return self.reply({}, 400, cors=True)
            with _tcache_lock:
                cached = _translate_cache.get(text)
            if cached is not None:
                self.send_text(cached)
                return
            req_cancel = threading.Event()
            stream_status = {}
            chunks = []
            self.send_response(200)
            self.send_header('Access-Control-Allow-Origin', voice.ORIGIN)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Type', 'text/plain; charset=utf-8')
            self.send_header('Transfer-Encoding', 'chunked')
            self.send_header('Connection', 'close')
            self.end_headers()
            try:
                for delta in ocp.translate_stream(text, cfg, cancel_event=req_cancel, status=stream_status):
                    chunks.append(delta)
                    data = delta.encode('utf-8')
                    try:
                        self.wfile.write(f'{len(data):x}\r\n'.encode('ascii') + data + b'\r\n')
                        self.wfile.flush()
                    except OSError:
                        req_cancel.set()
                        break
            except Exception:
                pass
            try:
                self.wfile.write(b'0\r\n\r\n')
                self.wfile.flush()
            except OSError:
                pass
            if stream_status.get('completed') and not req_cancel.is_set():
                full = ''.join(chunks).strip()
                if full:
                    _tcache_put(text, full)
            return

        if self.path == '/voice/prompt':
            origin = self.headers.get('Origin')
            size = self._parse_len()
            if self.headers.get('Host') != '127.0.0.1:' + str(cfg['port']) or origin not in (None, voice.ORIGIN) or not 66 < size <= 8192:
                return self.reply({}, 403, cors=True)
            raw_bytes = _read_exact(self.rfile, size)
            if raw_bytes is None:
                return self.reply({}, 400, cors=True)
            raw = raw_bytes.decode('utf-8', errors='replace')
            parts = raw.split('\n', 2)
            if len(parts) != 3 or not secrets.compare_digest(parts[0].encode('utf-8'), _session_token.encode('ascii')) or parts[1] not in pgen.PROMPTS:
                return self.reply({}, 403, cors=True)
            mode, text = parts[1], parts[2].strip()
            if not text or len(text) > 2500 or '<|' in text:
                return self.reply({}, 400, cors=True)
            cancel_preroute()
            key = (mode, text)
            cached = None
            wait_ev = None
            with _pcache_lock:
                cached = _prompt_cache.get(key)
                if (
                    cached is None
                    and _bg_key == key
                    and _bg_done is not None
                    and not _bg_done.is_set()
                    and (_bg_cancel is None or not _bg_cancel.is_set())
                ):
                    wait_ev = _bg_done
            if cached is not None:
                self.send_text(cached)
                if mode == 'clear':
                    schedule_bg_prompt(text, 'expert')
                return
            use_opencode = ocp.is_enabled(cfg, mode)
            if wait_ev is not None:
                # For OpenCode bg job wait for it to finish instead of restarting from scratch; for local cancel quickly to stream live
                wait_timeout = 8.0 if use_opencode else 0.35
                if wait_ev.wait(timeout=wait_timeout):
                    with _pcache_lock:
                        cached = _prompt_cache.get(key)
                    if cached:
                        self.send_text(cached)
                        if mode == 'clear':
                            schedule_bg_prompt(text, 'expert')
                        return
            cancel_bg_prompt()
            chunks = []
            req_cancel = threading.Event()
            stream_status = {}
            headers_sent = False

            def _send_chunked_headers():
                nonlocal headers_sent
                if headers_sent:
                    return
                self.send_response(200)
                self.send_header('Access-Control-Allow-Origin', voice.ORIGIN)
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Type', 'text/plain; charset=utf-8')
                self.send_header('Transfer-Encoding', 'chunked')
                self.send_header('Connection', 'close')
                self.end_headers()
                headers_sent = True

            def _write_delta(delta):
                chunks.append(delta)
                data = delta.encode('utf-8')
                try:
                    self.wfile.write(f'{len(data):x}\r\n'.encode('ascii') + data + b'\r\n')
                    self.wfile.flush()
                    return True
                except OSError:
                    req_cancel.set()
                    return False

            if use_opencode:
                _send_chunked_headers()
                try:
                    for delta in ocp.rewrite_stream(text, mode, cfg, cancel_event=req_cancel, status=stream_status):
                        if not _write_delta(delta):
                            break
                except Exception:
                    pass

            if not chunks and not req_cancel.is_set():
                with _mlock:
                    try:
                        eng = _ensure_loaded_locked(model)
                    except Exception:
                        if not headers_sent:
                            return self.reply({}, 503, cors=True)
                        eng = None
                    if eng is not None:
                        _send_chunked_headers()
                        try:
                            for delta in pgen.rewrite_stream(text, mode, eng, cancel_event=req_cancel, status=stream_status):
                                if not _write_delta(delta):
                                    break
                        finally:
                            last = time.monotonic()
            if headers_sent:
                try:
                    self.wfile.write(b'0\r\n\r\n')
                    self.wfile.flush()
                except OSError:
                    pass
            if stream_status.get('completed') and not req_cancel.is_set():
                full = pgen._clean_output(''.join(chunks))
                if full:
                    _cache_put(key, full)
                    if mode == 'clear':
                        schedule_bg_prompt(text, 'expert')
            return

        if self.path == '/voice/route':
            origin = self.headers.get('Origin')
            size = self._parse_len()
            if self.headers.get('Host') != '127.0.0.1:' + str(cfg['port']) or origin not in (None, voice.ORIGIN) or size != 128:
                return self.reply({}, 403, cors=True)
            raw_bytes = _read_exact(self.rfile, 128)
            if raw_bytes is None:
                return self.reply({}, 400, cors=True)
            ticket, digest = raw_bytes[:64], raw_bytes[64:]
            if not all(i in b'0123456789abcdef' for i in digest):
                return self.reply({}, 400, cors=True)
            dhex = digest.decode('ascii')
            ok, text, ev, val = voice.take_with_ticket(ticket, dhex)
            if not ok:
                return self.reply({}, 403, cors=True)
            if not text:
                return self.send_text('')
            pre = voice.read_preroute(dhex, ev, val)
            if pre is not None:
                return self.send_text(pre)
            quick = voice.quick(text)
            if quick is not None:
                return self.send_text(quick)
            remote_res = ocp.classify_route(text, cfg)
            if remote_res is not None:
                return self.send_text(remote_res)
            cancel_bg_prompt()
            with _mlock:
                eng = _ensure_loaded_locked(model)
                try:
                    res = voice.classify(text, eng)
                finally:
                    last = time.monotonic()
            return self.send_text(res)

        if self.path == '/voice/register':
            if not self.auth():
                return
            size = self._parse_len()
            reg = None
            if 0 < size <= 8000:
                raw_bytes = _read_exact(self.rfile, size)
                if raw_bytes is not None:
                    reg = voice.register(raw_bytes.decode('utf-8', errors='replace'))
            self.reply({})
            schedule_preroute(reg, delay=0.15)
            return

        if not self.auth():
            return
        cancel_preroute()
        cancel_bg_prompt()
        try:
            size = self._parse_len()
            if not 0 < size <= 65536 or self.path != '/v1/chat/completions':
                raise ValueError()
            raw_bytes = _read_exact(self.rfile, size)
            if raw_bytes is None:
                raise ValueError()
            payload = json.loads(raw_bytes.decode('utf-8', errors='replace'))
            msg = payload['messages'][-1]
            s = msg['content']
            if msg['role'] != 'user' or payload['model'] not in models or not isinstance(s, str):
                raise ValueError()
        except Exception:
            return self.reply({}, 400)
        try:
            out = edit(s, model)
        except Exception:
            return self.reply({}, 503)
        try:
            reg = voice.register(out) if out.strip() else None
        except Exception:
            reg = None
        self.reply({
            'id': 'local',
            'object': 'chat.completion',
            'created': int(time.time()),
            'model': payload['model'],
            'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': out}, 'finish_reason': 'stop'}],
        })
        if cfg.get('post_process_backend') == 'opencode' and out.strip():
            _cache_put((cfg.get('post_process_mode', 'clear'), out.strip()), out.strip())
        schedule_preroute(reg)

class Server(ThreadingHTTPServer):
    daemon_threads = True
    def handle_error(self, *args):
        pass
    def service_actions(self):
        voice.expire()
        ensure_session_file()
        if engine is not None and time.monotonic() - last >= IDLE_UNLOAD_SECONDS:
            if _mlock.acquire(blocking=False):
                try:
                    if engine is not None and time.monotonic() - last >= IDLE_UNLOAD_SECONDS:
                        _release_locked()
                finally:
                    _mlock.release()

def _on_sigterm(*_):
    voice.clear_ticket()
    _clear_session_file()
    os._exit(0)

signal.signal(signal.SIGTERM, _on_sigterm)
ensure_session_file(force=True)
if not cfg.get('lazy_local_model', False):
    try:
        with _mlock:
            _ensure_loaded_locked(model)
    except Exception:
        pass
Server(('127.0.0.1', cfg['port']), Handler).serve_forever(poll_interval=3)
