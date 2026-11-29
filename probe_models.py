#!/usr/bin/env python3
"""Параллельный опрос Cline-моделей через локальный Cline2API-прокси.

Определяет, какие модели реально отвечают: список моделей берётся из админки
прокси (GET /admin/api/models), запросы идут на OpenAI-совместимый
POST /v1/chat/completions с коротким промптом.

Примеры:
    ./probe_models.py                          # все Cline-модели (включая отключённые)
    ./probe_models.py -j 8 --free-only         # только бесплатные, 8 потоков
    ./probe_models.py --enabled-only           # только те, что сейчас в /v1/models
    ./probe_models.py --models cline-free/nemotron-3.5-super-vl

Прокси подставляет fallback-модель, если запрошенная не отвечает, поэтому
успешный HTTP-ответ сам по себе ничего не доказывает. Чтобы это отловить,
скрипт дочитывает лог прокси и берёт оттуда строки «model fallback: "<id>"» —
такие модели помечаются FALLB (ответил не тот, кого просили).

Код возврата: 0 — хотя бы одна модель ответила сама, 1 — ни одна, 2 — не удалось
получить список моделей.
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

DEFAULT_BASE_URL = "http://127.0.0.1:3457"
DEFAULT_LOG_PATH = "/tmp/cline2api.log"
PROBE_PROMPT = "Reply with exactly: OK"
MAX_REASON_LEN = 140
FALLBACK_RE = re.compile(r'model fallback: "([^"]+)"[^\n]*serving via "([^"]+)"')


class LogTail:
    """Запоминает конец файла и возвращает только дописанное за время прогона."""

    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.ok = False
        try:
            self.offset = os.path.getsize(path)
            self.ok = True
        except OSError:
            self.ok = False

    def new_text(self):
        if not self.ok:
            return ""
        try:
            with open(self.path, "r", encoding="utf-8", errors="replace") as f:
                f.seek(self.offset)
                return f.read()
        except OSError:
            self.ok = False
            return ""

    def fallbacks(self):
        """id запрошенной модели → id модели, которая реально ответила."""
        out = {}
        for requested, served in FALLBACK_RE.findall(self.new_text()):
            out[requested] = served
        return out


def http_json(url, payload=None, timeout=30):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers,
                                 method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def fetch_models(base_url):
    """Список моделей из админки; при недоступности — из /v1/models.

    Возвращает (models, from_admin), где каждый элемент — dict с id/provider/
    cost/disabled. Из /v1/models флаги disabled/cost неизвестны.
    """
    try:
        d = http_json(base_url + "/admin/api/models")
        models = d.get("data", {}).get("models") or []
        if models:
            return models, True
    except (urllib.error.URLError, urllib.error.HTTPError, ValueError):
        pass

    d = http_json(base_url + "/v1/models")
    models = [{"id": m["id"], "provider": m.get("owned_by"), "cost": None,
               "disabled": None} for m in d.get("data", [])]
    return models, False


def cline_models(models, from_admin, args):
    if args.models:
        # Явный список важнее каталога: неизвестный прокси ID всё равно
        # опрашиваем — результат покажет, есть ли модель на самом деле.
        known = {m["id"]: m for m in models}
        return [known.get(mid) or {"id": mid, "cost": None, "disabled": None,
                                   "source": None}
                for mid in sorted(dict.fromkeys(args.models))]

    out = []
    for m in models:
        # Cline-модели в админке помечены source=remote; без админки
        # (fallback на /v1/models) берём всё, что не похоже на zen.
        if from_admin:
            if m.get("source") != "remote":
                continue
        elif m.get("provider") != "cline":
            continue
        if args.free_only and m.get("cost") != "free":
            continue
        if args.enabled_only and (m.get("disabled") or m.get("cost") is None):
            continue
        out.append(m)
    return sorted(out, key=lambda m: m["id"])


def probe(base_url, model_id, max_tokens, timeout):
    """Один запрос к модели. Возвращает dict: status ok|empty|fail, ms, reason."""
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": PROBE_PROMPT}],
        "max_tokens": max_tokens,
        "stream": False,
    }
    started = time.time()
    try:
        resp = http_json(base_url + "/v1/chat/completions", payload, timeout)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        reason = f"HTTP {e.code} {extract_error(body)}"
        return {"model": model_id, "status": "fail", "ms": elapsed_ms(started),
                "reason": reason}
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return {"model": model_id, "status": "fail", "ms": elapsed_ms(started),
                "reason": f"timeout/network: {e}"}
    except ValueError as e:
        return {"model": model_id, "status": "fail", "ms": elapsed_ms(started),
                "reason": f"bad json: {e}"}

    ms = elapsed_ms(started)
    choices = resp.get("choices") or []
    msg = (choices[0].get("message") if choices else {}) or {}
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()
    if content:
        return {"model": model_id, "status": "ok", "ms": ms,
                "reason": content.splitlines()[0][:MAX_REASON_LEN]}
    if reasoning:
        # Модель ответила, но всё выхлопное окно ушло в рассуждение
        # (типично для reasoning-моделей при маленьком max_tokens).
        return {"model": model_id, "status": "empty", "ms": ms,
                "reason": f"only reasoning, tokens={token_usage(resp)}"}
    return {"model": model_id, "status": "empty", "ms": ms,
            "reason": f"empty content, tokens={token_usage(resp)}"}


def token_usage(resp):
    u = resp.get("usage") or {}
    return u.get("completion_tokens", 0)


def extract_error(body):
    """Достаём человекочитаемое сообщение из тела ошибки прокси/OpenAI."""
    try:
        d = json.loads(body)
    except ValueError:
        return body.strip().replace("\n", " ")[:MAX_REASON_LEN]
    err = d.get("error")
    if isinstance(err, dict):
        return str(err.get("message") or err)[:MAX_REASON_LEN]
    if isinstance(err, str):
        return err[:MAX_REASON_LEN]
    return json.dumps(d, ensure_ascii=False)[:MAX_REASON_LEN]


def elapsed_ms(started):
    return int((time.time() - started) * 1000)


def main():
    p = argparse.ArgumentParser(
        description="Параллельно опросить Cline-модели через Cline2API-прокси")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL,
                   help=f"адрес прокси (по умолчанию {DEFAULT_BASE_URL})")
    p.add_argument("-j", "--jobs", type=int, default=6,
                   help="сколько запросов одновременно (по умолчанию 6)")
    p.add_argument("--timeout", type=float, default=180.0,
                   help="таймаут одного запроса, сек (по умолчанию 180)")
    p.add_argument("--max-tokens", type=int, default=512,
                   help="лимит ответа; слишком малое значение у reasoning-моделей "
                        "даёт пустой content (по умолчанию 512)")
    p.add_argument("--models", nargs="+", metavar="ID",
                   help="проверить только эти модели")
    p.add_argument("--free-only", action="store_true",
                   help="только бесплатные (cost=free)")
    p.add_argument("--enabled-only", action="store_true",
                   help="только включённые (то, что сейчас отдаётся в /v1/models)")
    p.add_argument("--log", default=os.environ.get("CLINE2API_LOG", DEFAULT_LOG_PATH),
                   help=f"лог прокси для отлова fallback (по умолчанию {DEFAULT_LOG_PATH})")
    p.add_argument("--no-log", action="store_true",
                   help="не читать лог (тогда fallback не отличить от успеха)")
    args = p.parse_args()

    base_url = args.base_url.rstrip("/")
    try:
        models, from_admin = fetch_models(base_url)
    except (urllib.error.URLError, urllib.error.HTTPError, ValueError) as e:
        print(f"не удалось получить список моделей с {base_url}: {e}", file=sys.stderr)
        return 2

    targets = cline_models(models, from_admin, args)
    if not targets:
        print("нет моделей под указанные фильтры", file=sys.stderr)
        return 2

    where = "админка /admin/api/models" if from_admin else "/v1/models"
    print(f"Моделей к опросу: {len(targets)} ({where}), потоков: {args.jobs}, "
          f"таймаут: {args.timeout:g} c")

    tail = None
    if args.no_log:
        print("fallback-детект выключен (--no-log): успех может быть подменённой моделью")
    else:
        tail = LogTail(args.log)
        if not tail.ok:
            print(f"лог {args.log} недоступен: fallback не отличить от успеха, "
                  f"укажите путь через --log")
            tail = None
    print()

    results = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = {pool.submit(probe, base_url, m["id"], args.max_tokens,
                               args.timeout): m["id"] for m in targets}
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            mark = {"ok": "OK   ", "empty": "EMPTY", "fail": "FAIL "}[res["status"]]
            print(f"{mark} {res['ms'] / 1000:6.1f}s  {res['model']}"
                  + ("" if res["status"] == "ok" else f"  — {res['reason']}"))

    # Ответ мог прийти от fallback-модели: правим вердикт по логу прокси.
    if tail:
        for requested, served in tail.fallbacks().items():
            for res in results:
                if res["model"] == requested and res["status"] in ("ok", "empty"):
                    res["status"] = "fallback"
                    res["reason"] = f"served via {served}"
                    print(f"FALLB  {res['ms'] / 1000:6.1f}s  {requested}  "
                          f"— {res['reason']}")

    total_ms = elapsed_ms(started)
    by = lambda st: [r for r in results if r["status"] == st]
    ok, empty, fail, fallback = by("ok"), by("empty"), by("fail"), by("fallback")

    print(f"\nИтого за {total_ms / 1000:.1f} c: ок {len(ok)}, подмена fallback "
          f"{len(fallback)}, пусто {len(empty)}, ошибки {len(fail)} "
          f"из {len(results)}")
    if ok:
        fastest = sorted(ok, key=lambda r: r["ms"])[:3]
        print("Отвечают сами: " + ", ".join(r["model"] for r in ok))
        print("Самые быстрые: " + ", ".join(f"{r['model']} ({r['ms']} мс)"
                                            for r in fastest))
    else:
        print("Ни одна модель не ответила сама — проверьте аккаунты "
              "(/admin/#accounts), лимиты моделей и лог прокси.")
    if fallback:
        print("Ответили чужой моделью (считаются нерабочими): "
              + ", ".join(r["model"] for r in fallback))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
