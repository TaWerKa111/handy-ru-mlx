"""One-use handoff from Handy to the desktop composer. No disk history."""
import hashlib, re, secrets, time, os, json, tempfile, threading
from pathlib import Path
def _resolve_ticket_path():
    env_dir = os.environ.get('HANDY_TICKET_DIR')
    if env_dir:
        return Path(env_dir).expanduser() / 'handy-ticket.json'
    try:
        cfg = json.loads((Path(__file__).resolve().parent / 'local.json').read_text())
        if cfg.get('ticket_dir'):
            return Path(cfg['ticket_dir']).expanduser() / 'handy-ticket.json'
    except Exception:
        pass
    return None

ticket_path = _resolve_ticket_path()
def clear_ticket():
    if not ticket_path:
        return
    try:ticket_path.unlink(missing_ok=True)
    except OSError:pass
clear_ticket()

ORIGIN = os.environ.get('HANDY_ORIGIN', 'http://127.0.0.1')
_lock = threading.Lock()
_recent = None
_preroute_digest = None
_preroute_event = None
_preroute_value = None

def valid(ticket):
    with _lock:
        _expire_locked()
        return bool(_recent and secrets.compare_digest(_recent[3].encode(),ticket))

def register(text):
    global _recent, _preroute_digest, _preroute_event, _preroute_value
    text = text.strip()
    if not text:
        return None
    nonce=secrets.token_hex(32)
    digest=hashlib.sha256(text.encode()).hexdigest()
    ev=threading.Event()
    with _lock:
        _recent = (time.monotonic(), digest, text, nonce)
        _preroute_digest = digest
        _preroute_event = ev
        _preroute_value = None
    if ticket_path and ticket_path.parent.exists():
        try:
            with tempfile.NamedTemporaryFile(mode='w',dir=ticket_path.parent,delete=False) as tmp:
                json.dump(dict(nonce=nonce,until=int(time.time()*1000)+10000),tmp)
            os.replace(tmp.name,ticket_path)
        except OSError:
            pass
    return digest, text, ev

def finish_preroute(digest, ev, value):
    global _preroute_value
    with _lock:
        if _preroute_digest == digest and _preroute_event is ev:
            _preroute_value = value
    ev.set()

def _expire_locked():
    global _recent, _preroute_digest, _preroute_event, _preroute_value
    if _recent and time.monotonic() - _recent[0] > 10:
        _recent = None
        _preroute_digest = None
        if _preroute_event is not None:
            _preroute_event.set()
        _preroute_event = None
        _preroute_value = None
        clear_ticket()

def expire():
    with _lock:
        _expire_locked()

def take(digest):
    global _recent, _preroute_digest, _preroute_event, _preroute_value
    with _lock:
        _expire_locked()
        if _recent and secrets.compare_digest(_recent[1], digest):
            text = _recent[2]
            ev = _preroute_event if _preroute_digest == digest else None
            val = _preroute_value if _preroute_digest == digest else None
            _recent = None
            clear_ticket()
            return text, ev, val
    return None, None, None

def read_preroute(digest, ev, val):
    if val is not None:
        return val
    if ev is not None and ev.wait(timeout=1.5):
        with _lock:
            if _preroute_digest == digest:
                return _preroute_value
    return None

SYSTEM = """Классифицируй запрос разработчика одной цифрой 0-7:
0=обычный разговор или общий вопрос НЕ про код/проект (macOS, быт, софт, советы)
1=как устроен код в проекте / где лежит в коде
2=причина бага, ошибки, сбоя, падения
3=код-ревью PR или аудит кода
4=написать/изменить/починить код или фичу
5=архитектура системы, выбор подхода, микросервисы
6=улучшить/собрать промпт или ТЗ
7=переосмыслить задачу с позиции эксперта

Примеры:
"Посоветуй менеджер окон для macOS" -> 0
"Спасибо, всё ок" -> 0
"Как в проекте работает авторизация?" -> 1
"Почему падает вебсокет в проде?" -> 2
"Сделай ревью PR на уязвимости" -> 3
"Добавь тёмную тему в сайдбар" -> 4
"Вынести биллинг в микросервис или оставить монолит?" -> 5
"Собери чёткий промпт для агента" -> 6
"Посмотри на задачу глазами архитектора" -> 7
Ответь только одной цифрой."""
ROUTES = ('','how','why','interrogate','poteto-mode','architect','sharpen','reframe')

DIRECT = [
 ('reframe',r'ре[йи]?фре[йи]?м|ри[йи]?фре[йи]?м|reframe|переосмысл|друго[йг]о? (?:сторон|угл|ракурс)|другим углом|профессиональн\w* (?:термин|точк|язык)|как (?:бы )?(?:эксперт|профессионал)'),
 ('sharpen',r'шарпен|sharpen|переформулир|перепиш\w* (?:мне |мой |этот )?(?:запрос|(?:промп?т|prompt))|(?:улучш|сформулир|состав|уточн|подготов|сделай|напиш|усил)\w*.{0,36}(?:(?:промп?т|prompt)|формулировк|техническое задание)|(?:промп?т|prompt) (?:получше|для агента)'),
 ('blast-radius',r'что (?:ещё |еще )?(?:может сломаться|заденет|затронет)|радиус (?:изменений|поражения)|blast radius|оцен\w* влияние (?:прав|измен)'),
 ('in-your-own-words',r'(?:скажи|перескажи|повтори|объясни).{0,35}своими словами|как ты (?:меня |это )?понял'),
 ('recall',r'вспомни.{0,48}(?:вчера|недел|прошл|делал|обсужд|проект)|восстанови контекст'),
 ('ketchup',r'введи (?:меня )?в курс дела|что (?:я пропустил|изменилось пока|сделано за это время)|что у нас по статусу'),
 ('teach',r'научи меня|объясни (?:мне )?(?:с нуля|как новичку|простыми словами)'),
 ('unslop',r'убери (?:из текста )?(?:воду|канцелярит|нейросет)|сделай текст (?:живым|человеч)|очеловечь'),
 ('technical-writing',r'(?:напиши|обнови|составь|подготовь).{0,25}(?:документац|инструкцию|readme|ридми|руководство)'),
 ('tdd',r'через tdd|по tdd|начни с (?:падающего )?теста|напиши (?:сначала )?(?:регрессионный|падающий) тест'),
 ('architect',r'продум\w*.{0,22}архитектур|спроектируй архитектур'),
]
def quick(text):
    if not text or len(text)>1800 or re.search(r'(?i)(?:^[/$@]|<\||\x60\x60\x60|ничего не делай|не надо делать|отмени|без (?:скилл|pstack)|не используй (?:скилл|pstack))',text):
        return ''
    if re.fullmatch(r'(?i)(?:да|нет|ладно|окей|ок|спасибо|понял|привет|отлично|давай|хорошо|продолжай|супер|[\W_])+',text):
        return ''
    if re.search(r'(?i)\b(?:не (?:делай|проводи) (?:ревью|анализ)|не (?:проверяй|смотри) (?:pr|пулл? реквест))\b',text):
        return ''
    t=text.casefold().replace('ё','е')
    if not re.search(r'\bне (?:нужно |надо )?(?:переформулир|переосмысл|улучш|перепис|перепиш|делай рефрейм)',t):
        for skill,pattern in DIRECT:
            if re.search(r'\b(?:'+pattern+')',t):
                if skill in ('technical-writing','tdd') and readonly(text):return ''
                return skill
    if re.search(r'(?i)^(?:пожалуйста[, ]+|давай[, ]+)*(?:посмотри|проверь|отревьюй|сделай ревью|проведи ревью|ревью|разнеси)\b.{0,65}\b(?:pr|пулл?[- ]?реквест|пиар)\b',text) and not re.search(r'(?i)\b(?:смержи|влей|исправь|почини|задеплой|внеси)\b',text):
        return 'interrogate'
    if re.search(r'(?i)^(?:почему|выясни[, ]+почему|разберись[, ]+почему)\b',text) and not re.search(r'(?i)\b(?:исправь|почини|поправь|реализуй|сделай)\b',text):
        return 'why'
    if re.search(r'(?i)^(?:ну[, ]+|давай[, ]+|пожалуйста[, ]+)*(?:добавь|добавим|почини|поправь|реализуй|исправь|внедри|сделай|обнови|отрефактори|интегрируй)\b', text) and not readonly(text) and not re.search(r'(?i)\b(?:ревью|анализ|промпт|план|обзор|аудит|архитектур\w*|исследование|оценку|разбор|сравнение|формулировк\w*)\b', text):
        return 'poteto-mode'
    if re.search(r'(?i)^(?:объясни[, ]+)?(?:как (?:у нас |сейчас )?(?:работает|устроен)|где (?:у нас )?(?:лежит|находится|хранится))',text):
        return 'how'
    return None

def readonly(text):
    return re.search(r'(?i)(без (?:изменений|правок|реализации)|только (?:изучи|посмотри|объясни|проверь|анализ|план)|не (?:меняй|вноси|трогай код|реализуй|пиши код|исправляй)|код (?:пока )?не трогай)',text)

def warmup(editor):
    from mlx_lm.models.cache import make_prompt_cache
    import mlx.core as mx
    if hasattr(editor,'voice_cache'):
        return
    def tokens(t):
        ids=editor.tok.apply_chat_template([dict(role='system',content=SYSTEM),dict(role='user',content=t)],tokenize=True,add_generation_prompt=True,enable_thinking=False)
        return getattr(ids,'input_ids',ids)
    a,b=tokens('Я'),tokens('A')
    n=next(i for i,(x,y) in enumerate(zip(a,b)) if x!=y)
    cache=make_prompt_cache(editor.model)
    editor.model(mx.array([a[:n]]),cache=cache)
    mx.eval([c.state for c in cache])
    editor.voice_cache=(a[:n],cache)

def classify(text, editor):
    from copy import copy
    import mlx.core as mx
    def tokens(t):
        ids=editor.tok.apply_chat_template([dict(role='system',content=SYSTEM),dict(role='user',content=t)],tokenize=True,add_generation_prompt=True,enable_thinking=False)
        return getattr(ids,'input_ids',ids)
    if not hasattr(editor,'voice_cache'):
        warmup(editor)
    prefix,cache=editor.voice_cache
    ids=tokens(text)
    if ids[:len(prefix)]!=prefix:return ''
    h=editor.model.model(mx.array([ids[len(prefix):]]),cache=[copy(c) for c in cache])
    logits=editor._head(h[:,-1:,:])
    answer=editor.tok.decode([int(mx.argmax(logits[0,0]).item())]).strip()
    if answer not in tuple('1234567'):return ''
    result=ROUTES[int(answer)]
    if result=='poteto-mode' and readonly(text):return ''
    if result in ('sharpen','reframe') and re.search(r'(?i)не (переформулир|переосмысл|улучш|перепиш)',text):return ''
    return result
