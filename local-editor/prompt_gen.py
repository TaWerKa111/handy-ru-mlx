"""Fast local prompt rewriting using pre-cached Qwen3-4B KV prefixes, async_eval, and streaming."""
import time
from copy import copy
import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

PROMPTS = {
    "clear": (
        "Перепиши черновик пользователя в чёткий, лаконичный запрос к ИИ-ассистенту.\n"
        "НЕ отвечай на вопрос и НЕ выполняй задачу — только сформулируй сам запрос от первого лица.\n"
        "Убери слова-паразиты, сохрани все факты, термины и ограничения. Не выдумывай лишнего. 1–3 предложения.\n"
        "Пример 1.\n"
        "Черновик: Блин, хочу чтобы на маке окна сами по углам раскидывались, желательно бесплатное опенсорс и не жрало батарею\n"
        "Запрос: Подбери бесплатный open-source менеджер окон для macOS с привязкой к углам экрана и минимальным расходом батареи. Кратко сравни 2–3 лучших варианта.\n"
        "Пример 2.\n"
        "Черновик: Слушай, у нас там в боте оплата падает когда два раза жмут кнопку, посмотри без правок сначала\n"
        "Запрос: Найди причину падения оплаты в боте при двойном нажатии кнопки. Код пока не меняй — покажи проблемное место и объясни, почему возникает сбой."
    ),
    "expert": (
        "Переосмысли черновик пользователя с позиции сильного специалиста и оформи структурированный промпт для ИИ-ассистента.\n"
        "НЕ отвечай на вопрос и НЕ выполняй задачу — верни только готовый промпт.\n"
        "Сохрани все исходные факты и ограничения; НИКОГДА не придумывай ограничения, которых не было в черновике (если ограничений нет — просто опусти строку «Ограничения»). Используй точные термины предметной области (подходит для любых тем: macOS, софт, разработка, бизнес, тексты).\n"
        "Формат (компактно, до 5–6 строк):\n"
        "Цель: ...\n"
        "Ограничения: ...\n"
        "Что нужно в ответе: ...\n"
        "Верни только этот промпт без кавычек и пояснений."
    ),
}

MAX_TOKENS = {
    "clear": 120,
    "expert": 180,
}

def _tokens(editor, mode, text):
    user_msg = f"Черновик: {text}"
    ids = editor.tok.apply_chat_template(
        [dict(role="system", content=PROMPTS[mode]), dict(role="user", content=user_msg)],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return getattr(ids, "input_ids", ids)

def _clean_output(text):
    result = text.strip()
    for lead in ("Запрос:", "Промпт:"):
        if result.startswith(lead):
            result = result[len(lead):].strip()
    if len(result) >= 2 and (
        (result[0] == '"' and result[-1] == '"') or (result[0] == "«" and result[-1] == "»")
    ):
        result = result[1:-1].strip()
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

def rewrite_stream(text, mode, editor, cancel_event=None):
    """Yield incremental UTF-8 safe text deltas; uses lookup drafting for 'clear' and async_eval for 'expert'."""
    text = text.strip()
    if not text or len(text) > 2500 or mode not in PROMPTS:
        return
    if not hasattr(editor, "prompt_caches") or mode not in editor.prompt_caches:
        warmup(editor)
    prefix, base_cache = editor.prompt_caches[mode]
    ids = _tokens(editor, mode, text)
    if ids[:len(prefix)] == prefix:
        cache = [copy(c) for c in base_cache]
        suffix = ids[len(prefix):]
    else:
        cache = make_prompt_cache(editor.model)
        suffix = ids
    ends = editor.tok.eos_token_ids
    limit = MAX_TOKENS[mode]
    start = time.monotonic()
    out = []
    emitted = ""

    def emit_delta(final=False):
        nonlocal emitted
        decoded = editor.tok.decode(out)
        if not final and "\ufffd" in decoded:
            return None
        cleaned = _clean_output(decoded) if final else decoded.lstrip()
        for lead in ("Запрос:", "Промпт:"):
            if cleaned.startswith(lead):
                cleaned = cleaned[len(lead):].lstrip()
        if not final and (cleaned.startswith('"') or cleaned.startswith("«")):
            cleaned = cleaned[1:]
        if cleaned.startswith(emitted) and len(cleaned) > len(emitted):
            delta = cleaned[len(emitted):]
            emitted = cleaned
            return delta
        return None

    if mode == "clear":
        src = editor.tok.encode(text, add_special_tokens=False)
        h = editor.model.model(mx.array([suffix]), cache=cache)
        tok_id = int(mx.argmax(editor._head(h[:, -1:, :])[0, 0]).item())
        if tok_id in ends:
            return
        out.append(tok_id)
        d = emit_delta()
        if d:
            yield d
        pending = [tok_id]
        block = 6
        while len(out) < limit:
            if time.monotonic() - start > 8 or (cancel_event is not None and cancel_event.is_set()):
                return
            best, pos = 0, -1
            last_tok = out[-1]
            for j, st in enumerate(src):
                if st != last_tok:
                    continue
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
                    break
                out.append(t)
                pending = [t]
            d = emit_delta()
            if d:
                yield d
    else:
        def step(x):
            h = editor.model.model(x, cache=cache)
            return mx.argmax(editor._head(h[:, -1:, :])[0, 0])
        y = step(mx.array([suffix]))
        mx.async_eval(y)
        for _ in range(limit):
            if time.monotonic() - start > 8 or (cancel_event is not None and cancel_event.is_set()):
                return
            next_y = step(y.reshape(1, 1))
            mx.async_eval(next_y)
            tok_id = int(y.item())
            if tok_id in ends:
                break
            out.append(tok_id)
            y = next_y
            d = emit_delta()
            if d:
                yield d

    d = emit_delta(final=True)
    if d:
        yield d

def rewrite(text, mode, editor, cancel_event=None):
    chunks = []
    for delta in rewrite_stream(text, mode, editor, cancel_event=cancel_event):
        if cancel_event is not None and cancel_event.is_set():
            return ""
        chunks.append(delta)
    return _clean_output("".join(chunks))
