import time,json,os,re,secrets,sys,gc,threading,tempfile
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base))
from guard import checked
import voice_route as voice
import prompt_gen as pgen
sys.path.append(str(base.parent/'hooks'))
import personal
from fastcore import Editor
import mlx.core as mx
try:
 _info=mx.device_info()
 if _info.get('max_recommended_working_set_size'):
  mx.set_wired_limit(_info['max_recommended_working_set_size'])
except Exception:pass
mx.set_cache_limit(512*1024**2)
cfg=json.loads((base/'local.json').read_text())
model=cfg['model']
secret=cfg['token']
models=(model,'Qwen2.5-1.5B-Instruct-4bit')
IDLE_UNLOAD_SECONDS=1800
_NEEDS_EDIT=re.compile(r'(?i)(?:\b(?:ну|типа|короче|как бы|э+м*|ммм+|хм+)\b|\b([а-яёa-z]{2,})\s*,?\s+\1\b)')
_mlock=threading.Lock()
_preroute_timer=None
_session_token=secrets.token_hex(32)
_session_path=voice.ticket_path.with_name('handy-session.json') if voice.ticket_path else None
_pcache_lock=threading.Lock()
_prompt_cache={}
_bg_key=None
_bg_cancel=None
_bg_done=None
_bg_result=None
engine=None
loaded=None
last=0

def ensure_session_file(force=False):
 if not _session_path:return
 try:
  if (force or not _session_path.exists()) and _session_path.parent.exists():
   with tempfile.NamedTemporaryFile(mode='w',dir=_session_path.parent,delete=False) as tmp:
    json.dump(dict(token=_session_token),tmp)
   os.replace(tmp.name,_session_path)
 except OSError:pass

def _ensure_loaded_locked(name):
 global engine,loaded,last
 if loaded!=name or engine is None:
  _release_locked()
  engine=Editor(base/name)
  loaded=name
  if name==model:
   voice.warmup(engine)
   pgen.warmup(engine)
 last=time.monotonic()
 return engine

def _release_locked():
 global engine,loaded
 engine=None
 loaded=None
 gc.collect()
 mx.clear_cache()

def cancel_bg_prompt(except_key=None):
 global _bg_cancel
 with _pcache_lock:
  if _bg_cancel is not None and (except_key is None or _bg_key!=except_key):
   _bg_cancel.set()

def schedule_bg_prompt(text,mode='clear'):
 global _bg_key,_bg_cancel,_bg_done,_bg_result
 t=text.strip()
 if not t or len(t)<12 or len(t)>1800 or t[0] in '/$@':return
 key=(mode,t)
 with _pcache_lock:
  if key in _prompt_cache:return
  if _bg_key==key and _bg_done is not None and not _bg_done.is_set():return
  if _bg_cancel is not None:_bg_cancel.set()
  cancel_ev=threading.Event()
  done_ev=threading.Event()
  _bg_key=key
  _bg_cancel=cancel_ev
  _bg_done=done_ev
  _bg_result=None
 def worker():
  global last,_bg_result
  res=''
  try:
   if not cancel_ev.is_set():
    with _mlock:
     if not cancel_ev.is_set():
      eng=_ensure_loaded_locked(model)
      res=pgen.rewrite(t,mode,eng,cancel_event=cancel_ev)
      last=time.monotonic()
  except Exception:
   res=''
  with _pcache_lock:
   if res and not cancel_ev.is_set():
    if len(_prompt_cache)>=8:_prompt_cache.clear()
    _prompt_cache[key]=res
   if _bg_key==key and _bg_done is done_ev:
    _bg_result=res
  done_ev.set()
 threading.Thread(target=worker,daemon=True).start()

def already_clean(s):
 t=s.strip()
 if not t or _NEEDS_EDIT.search(t):return False
 if t[0].islower():return False
 words=t.split()
 return len(words)<=3 and t[-1] in '.!?'

def edit(s,name):
 global last
 if not s.strip() or len(s)>1800 or '<|' in s or '```' in s:return s
 s,hits=personal.apply(s)
 if already_clean(s):
  last=time.monotonic()
  return s
 cancel_bg_prompt()
 with _mlock:
  eng=_ensure_loaded_locked(name)
  try:
   return checked(s,eng.raw(s,hits))
  finally:
   last=time.monotonic()

def cancel_preroute_timer():
 global _preroute_timer
 t=_preroute_timer
 _preroute_timer=None
 if t is not None:t.cancel()

def schedule_preroute(reg,delay=0.0):
 global _preroute_timer
 cancel_preroute_timer()
 if not reg:return
 digest,text,ev=reg
 quick=voice.quick(text)
 if quick is not None:
  voice.finish_preroute(digest,ev,quick)
  if delay<=0:schedule_bg_prompt(text,'clear')
  else:
   t=threading.Timer(delay,lambda:schedule_bg_prompt(text,'clear'))
   t.daemon=True
   _preroute_timer=t
   t.start()
  return
 def worker():
  global last
  result=''
  try:
   cancel_bg_prompt()
   with _mlock:
    eng=_ensure_loaded_locked(model)
    result=voice.classify(text,eng)
    last=time.monotonic()
  except Exception:
   result=''
  voice.finish_preroute(digest,ev,result)
  schedule_bg_prompt(text,'clear')
 if delay>0:
  t=threading.Timer(delay,worker)
  t.daemon=True
  _preroute_timer=t
  t.start()
 else:
  threading.Thread(target=worker,daemon=True).start()

class Handler(BaseHTTPRequestHandler):
 protocol_version='HTTP/1.1'
 def log_message(self,*args):pass
 def setup(self):
  super().setup()
  self.connection.settimeout(12)
 def reply(self,data,status=200):
  body=json.dumps(data,ensure_ascii=False).encode()
  self.send_response(status)
  self.send_header('Content-Type','application/json; charset=utf-8')
  self.send_header('Content-Length',str(len(body)))
  self.send_header('Connection','close')
  self.end_headers()
  self.wfile.write(body)
 def send_text(self,text):
  body=text.encode('utf-8')
  self.send_response(200)
  self.send_header('Access-Control-Allow-Origin',voice.ORIGIN)
  self.send_header('Cache-Control','no-store')
  self.send_header('Content-Type','text/plain; charset=utf-8')
  self.send_header('Content-Length',str(len(body)))
  self.send_header('Connection','close')
  self.end_headers()
  self.wfile.write(body)
 def auth(self):
  if self.headers.get('Origin') or not secrets.compare_digest(self.headers.get('Authorization','').encode(),('Bearer '+secret).encode()):
   self.reply({},401);return False
  return True
 def do_GET(self):
  if not self.auth():return
  if self.path=='/status':
   return self.reply(dict(active=loaded,mlx_bytes=mx.get_active_memory(),cache_bytes=mx.get_cache_memory()))
  self.reply({'object':'list','data':[{'id':m,'object':'model','owned_by':'local'} for m in dict.fromkeys(models)]})
 def do_POST(self):
  global last
  if self.path=='/voice/prompt':
   origin=self.headers.get('Origin')
   size=int(self.headers.get('Content-Length','0'))
   if self.headers.get('Host')!='127.0.0.1:'+str(cfg['port']) or origin not in (None,voice.ORIGIN) or not 66<size<=8192:
    return self.reply({},403)
   raw=self.rfile.read(size).decode('utf-8',errors='replace')
   parts=raw.split('\n',2)
   if len(parts)!=3 or not secrets.compare_digest(parts[0],_session_token) or parts[1] not in pgen.PROMPTS:
    return self.reply({},403)
   mode,text=parts[1],parts[2].strip()
   cancel_preroute_timer()
   key=(mode,text)
   cached=None
   wait_ev=None
   with _pcache_lock:
    cached=_prompt_cache.get(key)
    if cached is None and _bg_key==key and _bg_done is not None and not _bg_done.is_set():
     wait_ev=_bg_done
   if cached is not None:
    self.send_text(cached)
    if mode=='clear':schedule_bg_prompt(text,'expert')
    return
   if wait_ev is not None:
    wait_ev.wait(timeout=8)
    with _pcache_lock:
     cached=_prompt_cache.get(key)
    if cached:
     self.send_text(cached)
     if mode=='clear':schedule_bg_prompt(text,'expert')
     return
   cancel_bg_prompt()
   # Stream tokens live with chunked transfer encoding (~45ms TTFT)
   self.send_response(200)
   self.send_header('Access-Control-Allow-Origin',voice.ORIGIN)
   self.send_header('Cache-Control','no-store')
   self.send_header('Content-Type','text/plain; charset=utf-8')
   self.send_header('Transfer-Encoding','chunked')
   self.send_header('Connection','close')
   self.end_headers()
   chunks=[]
   req_cancel=threading.Event()
   with _mlock:
    eng=_ensure_loaded_locked(model)
    try:
     for delta in pgen.rewrite_stream(text,mode,eng,cancel_event=req_cancel):
      chunks.append(delta)
      data=delta.encode('utf-8')
      try:
       self.wfile.write(f'{len(data):x}\r\n'.encode('ascii')+data+b'\r\n')
       self.wfile.flush()
      except OSError:
       req_cancel.set()
       break
    finally:
     last=time.monotonic()
   try:
    self.wfile.write(b'0\r\n\r\n')
    self.wfile.flush()
   except OSError:pass
   full=pgen._clean_output(''.join(chunks))
   if full and not req_cancel.is_set():
    with _pcache_lock:
     if len(_prompt_cache)>=8:_prompt_cache.clear()
     _prompt_cache[key]=full
    if mode=='clear':schedule_bg_prompt(text,'expert')
   return
  if self.path=='/voice/route':
   origin=self.headers.get('Origin')
   size=self.headers.get('Content-Length')
   if self.headers.get('Host')!='127.0.0.1:'+str(cfg['port']) or origin not in (None,voice.ORIGIN) or size!='128':
    return self.reply({},403)
   ticket=self.rfile.read(64)
   digest=self.rfile.read(64)
   if not voice.valid(ticket):return self.reply({},403)
   if not all(i in b'0123456789abcdef' for i in digest):
    return self.send_text('')
   dhex=digest.decode()
   text,ev,val=voice.take(dhex)
   if not text:return self.send_text('')
   pre=voice.read_preroute(dhex,ev,val)
   if pre is not None:return self.send_text(pre)
   quick=voice.quick(text)
   if quick is not None:return self.send_text(quick)
   cancel_bg_prompt()
   with _mlock:
    eng=_ensure_loaded_locked(model)
    try:
     res=voice.classify(text,eng)
    finally:last=time.monotonic()
   return self.send_text(res)
  if self.path=='/voice/register':
   if not self.auth():return
   size=int(self.headers.get('Content-Length','0'))
   reg=voice.register(self.rfile.read(size).decode()) if 0<size<=8000 else None
   self.reply({})
   schedule_preroute(reg,delay=0.025)
   return
  if not self.auth():return
  cancel_preroute_timer()
  cancel_bg_prompt()
  try:
   size=int(self.headers.get('Content-Length','0'))
   if not 0<size<=65536 or self.path!='/v1/chat/completions':raise ValueError()
   payload=json.loads(self.rfile.read(size))
   msg=payload['messages'][-1]
   s=msg['content']
   if msg['role']!='user' or payload['model'] not in models or not isinstance(s,str):raise ValueError()
  except Exception:return self.reply({},400)
  try:out=edit(s,model)
  except Exception:return self.reply({},503)
  reg=voice.register(out) if out.strip() else None
  self.reply({'id':'local','object':'chat.completion','created':int(time.time()),'model':payload['model'],'choices':[{'index':0,'message':{'role':'assistant','content':out},'finish_reason':'stop'}]})
  schedule_preroute(reg)

class Server(ThreadingHTTPServer):
 daemon_threads=True
 def handle_error(self,*args):pass
 def service_actions(self):
  voice.expire()
  ensure_session_file()
  if engine is not None and time.monotonic()-last>=IDLE_UNLOAD_SECONDS:
   if _mlock.acquire(blocking=False):
    try:
     if engine is not None and time.monotonic()-last>=IDLE_UNLOAD_SECONDS:_release_locked()
    finally:_mlock.release()

ensure_session_file(force=True)
try:
 with _mlock:_ensure_loaded_locked(model)
except Exception:pass
Server(('127.0.0.1',cfg['port']),Handler).serve_forever(poll_interval=3)
