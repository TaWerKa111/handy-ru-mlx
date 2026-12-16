"""Fast local prompt rewriting using pre-cached Qwen3-4B chat few-shots, deepcopy COW caches, async_eval, and streaming."""
import time
from copy import deepcopy
import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

PROMPTS = {
    "clear": (
        "Перепиши голосовой черновик в чёткий, лаконичный запрос к ИИ-ассистенту (обращение на «ты»).\n"
        "НЕ отвечай на вопрос, НЕ выполняй задачу и НЕ добавляй требований, которых не было в черновике.\n"
        "Убери слова-паразиты, запинки и повторы. Сохрани все факты, названия, отрицания и ограничения.\n"
        "Разговорный и IT-сленг передавай точно по смыслу и грамотным русским языком, никогда не подменяй слова созвучными. 1–3 предложения.\n"
        "Верни только готовый запрос без префиксов и кавычек."
    ),
    "expert": (
        "Преврати голосовой черновик в чёткое, структурированное задание к ИИ-ассистенту (обращение на «ты»).\n"
        "НЕ отвечай на вопрос и НЕ выполняй задачу — напиши сразу само задание исполнителю. "
        "НИКОГДА не пиши в ответе фразы вроде «промпт для ИИ-ассистента» — в строке «Результат:» указывай конкретный результат работы по задаче.\n"
        "Сохрани все факты, названия и ограничения; НИКОГДА не выдумывай ограничения, которых не было в черновике "
        "(если ограничений нет — полностью опусти строку «Ограничения»).\n"
        "Разговорный и IT-сленг передавай точно по смыслу и грамотным русским языком, не подменяй слова созвучными. Подходит для любых тем: код, macOS, софт, быт, тексты.\n"
        "Формат (компактно, 2–3 строки, без кавычек и пояснений):\n"
        "Задача: ...\n"
        "Ограничения: ... (только если есть в черновике)\n"
        "Результат: ..."
    ),
    "en_prompt": (
        "Rewrite the Russian voice draft into a clear, direct prompt for an AI assistant in simple, plain English (B1 level).\n"
        "Rules:\n"
        "1. Use short, simple sentences and common everyday or IT words. Avoid complex or rare vocabulary.\n"
        "2. Do NOT answer the question, do NOT execute the task, and do NOT add requirements that were not in the draft.\n"
        "3. Remove filler words, stutters, and repetitions. Keep all facts, names, negations, and constraints.\n"
        "4. Return ONLY the ready prompt without quotes, prefixes, or explanations."
    ),
}

FEWSHOTS = {
    "clear": [
        (
            "Черновик: Блин, хочу чтобы на маке окна сами по углам раскидывались, желательно бесплатное опенсорс и не жрало батарею",
            "Подбери бесплатный open-source менеджер окон для macOS с привязкой к углам экрана и минимальным расходом батареи.",
        ),
        (
            "Черновик: Слушай, у нас там в боте оплата падает когда два раза жмут кнопку, посмотри без правок сначала",
            "Найди причину падения оплаты в боте при двойном нажатии кнопки. Код пока не меняй — сначала покажи проблемное место и объясни причину сбоя.",
        ),
        (
            "Черновик: Давай короче прогоним автотесты на новом API, проверим крайние случаи и добьёмся чтобы ничего не падало под нагрузкой",
            "Проведи полное тестирование нового API, проверь крайние случаи и обеспечь стабильную работу под нагрузкой.",
        ),
        (
            "Черновик: А почему у меня мак начинает шуметь как только докер открываю, это нормально вообще?",
            "Почему MacBook начинает сильно шуметь сразу после запуска Docker и нормально ли это?",
        ),
    ],
    "expert": [
        (
            "Черновик: Слушай, у нас там в боте оплата падает когда два раза жмут кнопку, посмотри без правок сначала",
            "Задача: Найди причину падения обработки оплаты в боте при двойном нажатии кнопки (проверь гонку запросов и идемпотентность).\n"
            "Ограничения: Код пока не изменять — только анализ.\n"
            "Результат: Точное место сбоя в коде, объяснение причины и варианты безопасного исправления.",
        ),
        (
            "Черновик: Блин, хочу чтобы на маке окна сами по углам раскидывались, желательно бесплатное опенсорс и не жрало батарею",
            "Задача: Подбери менеджер окон для macOS с привязкой окон к углам и краям экрана.\n"
            "Ограничения: Бесплатный, open-source, минимальная нагрузка на CPU и батарею.\n"
            "Результат: 2–3 лучших варианта с кратким сравнением по расходу батареи, горячим клавишам и актуальности поддержки.",
        ),
        (
            "Черновик: Давай короче прогоним автотесты на новом API, проверим крайние случаи и добьёмся чтобы ничего не падало под нагрузкой",
            "Задача: Проведи всестороннее тестирование нового API, включая граничные случаи и проверку под нагрузкой, выяви сбои и устрани их.\n"
            "Результат: Список найденных проблем, проверенные исправления и подтверждение стабильной работы под нагрузкой.",
        ),
        (
            "Черновик: А почему у меня мак начинает шуметь как только докер открываю, это нормально вообще?",
            "Задача: Объясни, почему MacBook начинает сильно раскручивать вентиляторы сразу после запуска Docker, и оцени, нормально ли это.\n"
            "Результат: Основные причины нагрузки, как проверить источник и практические способы снизить шум.",
        ),
    ],
    "en_prompt": [
        (
            "Черновик: Слушай, у нас там в боте оплата падает когда два раза жмут кнопку, посмотри без правок сначала",
            "Check why payment fails in the bot when the user clicks the button twice. Do not change code yet — first show the bug and explain the cause.",
        ),
        (
            "Черновик: Давай короче добавим темную тему в сайдбар но старые стили не ломай и сначала покажи план",
            "Add a dark theme to the sidebar without breaking existing styles. Show the plan first before editing code.",
        ),
    ],
}

MAX_TOKENS = {
    "clear": 150,
    "expert": 220,
    "en_prompt": 160,
}

_LEADS = ("Запрос:", "Промпт:", "Готовый промпт:", "Улучшенный запрос:")
_QUOTE_PAIRS = {'"': '"', "«": "»"}

def _tokens(editor, mode, text):
    msgs = [dict(role="system", content=PROMPTS[mode])]
    for u, a in FEWSHOTS[mode]:
        msgs.append(dict(role="user", content=u))
        msgs.append(dict(role="assistant", content=a))
    msgs.append(dict(role="user", content=f"Черновик: {text}"))
    ids = editor.tok.apply_chat_template(
        msgs,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return getattr(ids, "input_ids", ids)

def _clean_output(text):
    result = text.strip()
    if result.startswith("```") and result.endswith("```"):
        lines = result.splitlines()
        if len(lines) >= 3:
            result = "\n".join(lines[1:-1]).strip()
    changed = True
    while changed:
        changed = False
        for lead in _LEADS:
            if result.startswith(lead):
                result = result[len(lead):].strip()
                changed = True
        if len(result) >= 2 and result[0] in _QUOTE_PAIRS and result[-1] == _QUOTE_PAIRS[result[0]]:
            result = result[1:-1].strip()
            changed = True
    return result

def warmup(editor):
    if not hasattr(editor, "prompt_caches"):
        editor.prompt_caches = {}
    for mode in PROMPTS:
        if mode in editor.prompt_caches:
            continue
        a, b = _tokens(editor, mode, "Я"), _tokens(editor, mode, "A")
        n = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
        cache = make_prompt_cache(editor.model)
        editor.model(mx.array([a[:n]]), cache=cache)
        mx.eval([c.state for c in cache])
        editor.prompt_caches[mode] = (a[:n], cache)

def rewrite_stream(text, mode, editor, cancel_event=None, status=None):
    """Yield UTF-8-safe incremental text deltas. Sets status['completed']=True on clean EOS."""
    if status is not None:
        status["completed"] = False
    text = text.strip()
    if not text or len(text) > 2500 or "<|" in text or mode not in PROMPTS:
        return
    if not hasattr(editor, "prompt_caches") or mode not in editor.prompt_caches:
        warmup(editor)
    prefix, base_cache = editor.prompt_caches[mode]
    ids = _tokens(editor, mode, text)
    if ids[:len(prefix)] == prefix:
        cache = deepcopy(base_cache)
        suffix = ids[len(prefix):]
    else:
        cache = make_prompt_cache(editor.model)
        suffix = ids
    ends = editor.tok.eos_token_ids
    limit = max(MAX_TOKENS[mode], min(320, len(suffix) + 60))
    start = time.monotonic()
    out = []
    emitted = ""
    stripped_open_quote = None
    finished_cleanly = False

    def emit_delta(final=False):
        nonlocal emitted, stripped_open_quote
        decoded = editor.tok.decode(out)
        if not final and "\ufffd" in decoded:
            return None
        cleaned = decoded.lstrip()
        # Hold back emission while cleaned could still turn into a leading prefix/quote
        if not final and not emitted:
            if not cleaned:
                return None
            if any(lead.startswith(cleaned) for lead in _LEADS):
                return None
        # Strip known prefixes before emitting anything
        if not emitted:
            for lead in _LEADS:
                if cleaned.startswith(lead):
                    cleaned = cleaned[len(lead):].lstrip()
                    break
            if cleaned and cleaned[0] in _QUOTE_PAIRS and stripped_open_quote is None:
                # Only strip opening quote if text hasn't started emitting yet
                stripped_open_quote = cleaned[0]
                cleaned = cleaned[1:]
                if not final and not cleaned:
                    return None
        else:
            for lead in _LEADS:
                if cleaned.startswith(lead):
                    cleaned = cleaned[len(lead):].lstrip()
                    break
            if stripped_open_quote is not None and cleaned.startswith(stripped_open_quote):
                cleaned = cleaned[1:]

        if final:
            cleaned = cleaned.rstrip()
            if stripped_open_quote is not None and cleaned.endswith(_QUOTE_PAIRS[stripped_open_quote]):
                cleaned = cleaned[:-1].rstrip()
        elif stripped_open_quote is not None and cleaned.endswith(_QUOTE_PAIRS[stripped_open_quote]):
            # Hold back potential closing quote until either more chars arrive or final=True drops it
            cleaned = cleaned[:-1]

        if cleaned.startswith(emitted) and len(cleaned) > len(emitted):
            delta = cleaned[len(emitted):]
            emitted = cleaned
            return delta
        return None

    if mode == "clear":
        src = editor.tok.encode(text, add_special_tokens=False)
        src_index = {}
        for j, st in enumerate(src):
            src_index.setdefault(st, []).append(j)
        h = editor.model.model(mx.array([suffix]), cache=cache)
        tok_id = int(mx.argmax(editor._head(h[:, -1:, :])[0, 0]).item())
        if tok_id in ends:
            finished_cleanly = True
        else:
            out.append(tok_id)
            d = emit_delta()
            if d:
                yield d
            pending = [tok_id]
            block = 6
            while len(out) < limit:
                if time.monotonic() - start > 10 or (cancel_event is not None and cancel_event.is_set()):
                    return
                best, pos = 0, -1
                for j in src_index.get(out[-1], ()):
                    length = 1
                    while length < min(j + 1, len(out), 6) and src[j - length] == out[-1 - length]:
                        length += 1
                    if length > best:
                        pos, best = j + 1, length
                draft = src[pos:pos + block] if (pos != -1 and pos < len(src)) else []
                if draft:
                    h = editor.model.model(mx.array([pending + draft]), cache=cache)
                    preds = mx.argmax(editor._head(h)[0], axis=-1).tolist()
                    done = False
                    for k, t in enumerate(preds):
                        if t in ends:
                            done = True
                            finished_cleanly = True
                            break
                        out.append(t)
                        if k == len(draft) or draft[k] != t:
                            break
                    if done:
                        break
                    for c in cache:
                        c.trim(len(draft) - k)
                    pending = [t]
                else:
                    h = editor.model.model(mx.array([pending]), cache=cache)
                    t = int(mx.argmax(editor._head(h[:, -1:, :])[0, 0]).item())
                    if t in ends:
                        finished_cleanly = True
                        break
                    out.append(t)
                    pending = [t]
                d = emit_delta()
                if d:
                    yield d
            if len(out) >= limit:
                finished_cleanly = True
    else:
        def step(x):
            h = editor.model.model(x, cache=cache)
            return mx.argmax(editor._head(h[:, -1:, :])[0, 0])
        try:
            y = step(mx.array([suffix]))
            mx.async_eval(y)
            for _ in range(limit):
                if time.monotonic() - start > 12 or (cancel_event is not None and cancel_event.is_set()):
                    return
                next_y = step(y.reshape(1, 1))
                mx.async_eval(next_y)
                tok_id = int(y.item())
                if tok_id in ends:
                    finished_cleanly = True
                    break
                out.append(tok_id)
                y = next_y
                d = emit_delta()
                if d:
                    yield d
            else:
                finished_cleanly = True
        finally:
            mx.synchronize()

    d = emit_delta(final=True)
    if d:
        yield d
    if status is not None and finished_cleanly and not (cancel_event is not None and cancel_event.is_set()):
        status["completed"] = True

def rewrite(text, mode, editor, cancel_event=None):
    st = {}
    chunks = []
    for delta in rewrite_stream(text, mode, editor, cancel_event=cancel_event, status=st):
        if cancel_event is not None and cancel_event.is_set():
            return ""
        chunks.append(delta)
    if not st.get("completed"):
        return ""
    return _clean_output("".join(chunks))
