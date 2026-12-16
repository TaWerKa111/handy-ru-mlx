"""Self-evolving local voice dictionary: distills recurring ASR->LLM corrections into personal.json."""
import fcntl
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

base = Path(__file__).resolve().parent
sys.path.insert(0, str(base))
sys.path.append(str(base.parent / "hooks"))

import opencode_prompt as ocp
import personal

BUFFER_PATH = base / "evolve_buffer.json"
LOG_PATH = base / "evolve.log"
MAX_BUFFER = 50
DEFAULT_INTERVAL = 25

_LOCK = threading.Lock()
_REFLECTING = False

REFLECT_SYSTEM = (
    "You maintain a personal speech-to-text correction dictionary for a Russian-speaking software developer.\n"
    "You are given pairs of (raw Russian ASR transcript -> understood meaning).\n"
    "Extract ONLY clear, high-confidence ASR misrecognitions of technical terms, tools, frameworks, products, or proper nouns "
    "where a Russian phonetic distortion (e.g. 'амархи', 'теласке', 'потейтамод', 'гитхабе') clearly maps to a canonical English/IT spelling "
    "(e.g. 'Omarchy', 'Tailscale', 'poteto-mode', 'GitHub').\n"
    "Strict rules:\n"
    "1. NEVER extract ordinary Russian words, verbs, filler words, or general translations (e.g. NEVER map 'оплата' -> 'payment' or 'кнопка' -> 'button').\n"
    "2. Only include phonetic/brand/IT distortions that GigaAM misheard (Russian letters -> exact canonical Latin IT/product term).\n"
    "3. Keep 'a' lowercase Russian (1-3 words, 3-36 chars) and 'b' exact canonical Latin spelling (2-38 chars).\n"
    "4. Skip anything already in the existing rules list.\n"
    "5. Return ONLY a JSON array of objects: [{\"a\": \"...\", \"b\": \"...\"}]. Return [] if nothing qualifies."
)


def _read_buffer():
    try:
        d = json.loads(BUFFER_PATH.read_text(encoding="utf-8"))
        if isinstance(d, dict) and isinstance(d.get("pairs"), list):
            return d
    except Exception:
        pass
    return {"pairs": [], "since_reflect": 0, "last_reflect_ts": 0}


def _write_buffer(d):
    tmp = BUFFER_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(BUFFER_PATH)


def _log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    try:
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(f"[{ts}] {msg}\n")
    except OSError:
        pass


def _is_safe_pair(raw, rewritten):
    if not raw or not rewritten:
        return False
    raw, rewritten = raw.strip(), rewritten.strip()
    if len(raw) < 8 or len(raw) > 600 or len(rewritten) > 800:
        return False
    if "\n" in raw or "`" in raw:
        return False
    if personal.secret.search(raw) or personal.secret.search(rewritten):
        return False
    return True


def _extract_json_array(text):
    if not text:
        return []
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 3:
            s = "\n".join(lines[1:-1]).strip()
    start = s.find("[")
    end = s.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return []
    try:
        arr = json.loads(s[start : end + 1])
        return arr if isinstance(arr, list) else []
    except Exception:
        return []


def _is_valid_tech_rule(a, b):
    if not isinstance(a, str) or not isinstance(b, str):
        return False
    a, b = a.strip(), b.strip()
    if len(a) < 3 or len(a) > 36 or len(b) < 2 or len(b) > 38:
        return False
    if not re.search(r"[а-яё]", a, re.I):
        return False
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._+-]{1,37}", b):
        return False
    # Reuse personal.py's core safety filters (no secrets, no risky verbs/negations)
    if personal.secret.search(a) or personal.secret.search(b):
        return False
    if personal.risk.search(a) or personal.risk.search(b):
        return False
    return personal.valid(a, b)


def reflect(cfg, force=False):
    """Run one reflection pass over buffered pairs and add safe rules to personal.json."""
    global _REFLECTING
    with _LOCK:
        if _REFLECTING:
            return []
        buf = _read_buffer()
        pairs = buf.get("pairs", [])
        interval = int((cfg or {}).get("evolve_interval", DEFAULT_INTERVAL))
        if not pairs or (not force and buf.get("since_reflect", 0) < interval):
            return []
        _REFLECTING = True
        sample = pairs[-MAX_BUFFER:]

    added = []
    try:
        existing = personal.read()
        existing_pairs = [
            f"{r['a']} -> {r['b']}" for r in existing.get("rules", []) if r.get("a") and r.get("b")
        ]
        lines = [f"- ASR: {p['raw']}\n  LLM: {p['out']}" for p in sample]
        user_msg = (
            "Existing rules (skip these):\n"
            + (", ".join(existing_pairs) if existing_pairs else "(none)")
            + "\n\nRecent dictation pairs:\n"
            + "\n".join(lines)
        )
        raw_reply = ocp._call_http_messages(
            [
                {"role": "system", "content": REFLECT_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            max_tokens=1200,
            cfg=cfg,
            temperature=0.1,
        )
        candidates = _extract_json_array(raw_reply)
        if candidates:
            os.umask(0o077)
            with (personal.root / "personal.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                d = personal.read()
                if d.get("enabled", True):
                    known_a = {r["a"].casefold() for r in d.get("rules", [])}
                    for item in candidates:
                        if not isinstance(item, dict):
                            continue
                        a = str(item.get("a", "")).strip()
                        b = str(item.get("b", "")).strip()
                        if not _is_valid_tech_rule(a, b):
                            continue
                        if a.casefold() in known_a:
                            continue
                        if personal.cycle(d, a, b):
                            continue
                        if len(d["rules"]) >= 300:
                            break
                        d["rules"].append(
                            {"a": a, "b": b, "n": 1, "state": "active", "source": "evolve"}
                        )
                        known_a.add(a.casefold())
                        added.append((a, b))
                    if added:
                        personal.write(d)

        with _LOCK:
            buf = _read_buffer()
            buf["since_reflect"] = 0
            buf["last_reflect_ts"] = int(time.time())
            _write_buffer(buf)

        if added:
            _log("LEARNED: " + ", ".join(f"{a} -> {b}" for a, b in added))
        else:
            _log(f"reflect ok (scanned {len(sample)} pairs, 0 new rules)")
    except Exception as exc:
        _log(f"reflect error: {type(exc).__name__}")
    finally:
        with _LOCK:
            _REFLECTING = False
    return added


def record(raw_text, rewritten_text, cfg):
    """Non-blocking record of a dictation pair; auto-triggers reflection every N dictations."""
    if not cfg or not cfg.get("evolve_enabled", True):
        return
    if not _is_safe_pair(raw_text, rewritten_text):
        return

    def _worker():
        should_reflect = False
        with _LOCK:
            buf = _read_buffer()
            pairs = buf["pairs"]
            pairs.append({"raw": raw_text.strip(), "out": rewritten_text.strip()})
            if len(pairs) > MAX_BUFFER:
                buf["pairs"] = pairs[-MAX_BUFFER:]
            buf["since_reflect"] = int(buf.get("since_reflect", 0)) + 1
            _write_buffer(buf)
            interval = int(cfg.get("evolve_interval", DEFAULT_INTERVAL))
            if buf["since_reflect"] >= interval and not _REFLECTING:
                should_reflect = True
        if should_reflect:
            reflect(cfg, force=False)

    threading.Thread(target=_worker, daemon=True).start()


if __name__ == "__main__":
    cfg_data = json.loads((base / "local.json").read_text(encoding="utf-8"))
    if "--reflect" in sys.argv:
        learned = reflect(cfg_data, force=True)
        print("Learned:", learned)
    elif "--status" in sys.argv:
        buf = _read_buffer()
        rules = personal.read().get("rules", [])
        print(
            json.dumps(
                {
                    "buffered_pairs": len(buf.get("pairs", [])),
                    "since_reflect": buf.get("since_reflect", 0),
                    "active_rules": len([r for r in rules if r.get("state") == "active"]),
                    "rules": rules,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print("Usage: python evolve.py [--reflect | --status]")
