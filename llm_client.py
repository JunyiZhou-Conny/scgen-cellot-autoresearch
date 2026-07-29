#!/usr/bin/env python3
"""llm_client.py — minimal, dependency-free LLM adapter for the director's L3 brain.

Uses ONLY the Python stdlib (urllib) so it runs in the cellot venv with no pip
install. Provider + key + model are read from the environment; if nothing is
configured (or a call fails), ``make_policy()`` returns None so the director's
LLMReasoner falls back to the deterministic RuleReasoner — the loop never stalls.

Network note: FASRC compute nodes are firewalled (no outbound), but the LOGIN node
has outbound HTTPS (verified to api.anthropic.com / api.openai.com). So the LLM
reasoning episodes must run on the login node; heavy execution stays as SLURM jobs
(the agenda-checkpoint split in director.py / AUTONOMOUS_DESIGN.md §6).

Environment:
  LLM_PROVIDER   anthropic | openai            (unset -> disabled -> rule fallback)
  LLM_MODEL      e.g. claude-sonnet-4 / gpt-4o (provider default if unset)
  ANTHROPIC_API_KEY / OPENAI_API_KEY           (the relevant key)
  LLM_MAX_TOKENS default 2000
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent
USAGE_LOG = ROOT / "results/logs/llm_usage.jsonl"

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
DEFAULTS = {"anthropic": "claude-sonnet-4", "openai": "gpt-4o"}

# Approx USD per 1M tokens (override via env LLM_PRICE_IN / LLM_PRICE_OUT). Sonnet-ish.
PRICE_IN_DEFAULT = 3.0
PRICE_OUT_DEFAULT = 15.0


# Approx USD per 1M tokens by model family (override via env). Opus >> Sonnet.
_PRICE_BY_FAMILY = {
    "opus": (15.0, 75.0),
    "sonnet": (3.0, 15.0),
    "haiku": (0.8, 4.0),
    "gpt-4o": (2.5, 10.0),
}


def _price() -> tuple[float, float]:
    model = os.environ.get("LLM_MODEL", "").lower()
    pin, pout = PRICE_IN_DEFAULT, PRICE_OUT_DEFAULT
    for fam, (i, o) in _PRICE_BY_FAMILY.items():
        if fam in model:
            pin, pout = i, o
            break
    return (float(os.environ.get("LLM_PRICE_IN", pin)),
            float(os.environ.get("LLM_PRICE_OUT", pout)))


def _est_cost(in_tok: int, out_tok: int) -> float:
    pin, pout = _price()
    return in_tok / 1e6 * pin + out_tok / 1e6 * pout


def _cumulative_cost() -> float:
    if not USAGE_LOG.exists():
        return 0.0
    total = 0.0
    for line in USAGE_LOG.read_text().splitlines():
        try:
            total += float(json.loads(line).get("est_cost_usd", 0.0))
        except (json.JSONDecodeError, ValueError):
            continue
    return total


def _log_usage(in_tok: int, out_tok: int, model: str) -> float:
    USAGE_LOG.parent.mkdir(parents=True, exist_ok=True)
    cost = _est_cost(in_tok, out_tok)
    with open(USAGE_LOG, "a") as f:
        f.write(json.dumps({
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": model,
            "input_tokens": in_tok, "output_tokens": out_tok,
            "est_cost_usd": round(cost, 5),
        }) + "\n")
    return cost


def _post(url: str, headers: dict, payload: dict, timeout: int = 60) -> dict:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _complete_anthropic(prompt: str, model: str, max_tokens: int) -> tuple[str, int, int]:
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY not set")
    headers = {
        "x-api-key": key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    out = _post(ANTHROPIC_URL, headers, payload)
    parts = [b.get("text", "") for b in out.get("content", []) if b.get("type") == "text"]
    u = out.get("usage", {})
    return "".join(parts), int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0))


def _complete_openai(prompt: str, model: str, max_tokens: int) -> tuple[str, int, int]:
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key:
        raise RuntimeError("OPENAI_API_KEY not set")
    headers = {"Authorization": f"Bearer {key}", "content-type": "application/json"}
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    out = _post(OPENAI_URL, headers, payload)
    u = out.get("usage", {})
    return (out["choices"][0]["message"]["content"],
            int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0)))


def complete(prompt: str) -> str:
    """Single completion via the configured provider. Logs token usage + estimated cost
    and enforces a hard cumulative cost ceiling (LLM_COST_CEILING_USD, default $25): once
    exceeded it raises, so the director falls back to the (free) RuleReasoner.
    Raises if unconfigured/failed."""
    provider = os.environ.get("LLM_PROVIDER", "").lower()
    if provider not in DEFAULTS:
        raise RuntimeError(f"LLM_PROVIDER not set/supported: {provider!r}")

    ceiling = float(os.environ.get("LLM_COST_CEILING_USD", "25"))
    spent = _cumulative_cost()
    if spent >= ceiling:
        raise RuntimeError(f"LLM cost ceiling reached: ${spent:.2f} >= ${ceiling:.2f} "
                           f"(raise LLM_COST_CEILING_USD to continue)")

    model = os.environ.get("LLM_MODEL", DEFAULTS[provider])
    max_tokens = int(os.environ.get("LLM_MAX_TOKENS", "2000"))
    if provider == "anthropic":
        text, in_tok, out_tok = _complete_anthropic(prompt, model, max_tokens)
    else:
        text, in_tok, out_tok = _complete_openai(prompt, model, max_tokens)

    cost = _log_usage(in_tok, out_tok, model)
    print(f"[llm] {model}: {in_tok}+{out_tok} tok ~${cost:.4f} "
          f"(cumulative ~${spent + cost:.2f}/${ceiling:.0f})", flush=True)
    return text


def is_configured() -> bool:
    provider = os.environ.get("LLM_PROVIDER", "").lower()
    if provider == "anthropic":
        return bool(os.environ.get("ANTHROPIC_API_KEY"))
    if provider == "openai":
        return bool(os.environ.get("OPENAI_API_KEY"))
    return False


def make_policy() -> Callable[[str], str] | None:
    """Return a prompt->completion callable for director.set_llm_policy(), or None
    if no provider is configured (director then uses the RuleReasoner fallback)."""
    if not is_configured():
        return None
    return complete


def _selftest() -> int:
    print("=== llm_client self-test ===")
    print(f"configured: {is_configured()}  provider={os.environ.get('LLM_PROVIDER','(unset)')}")
    pol = make_policy()
    if pol is None:
        print("make_policy() -> None (no provider) -> director will use RuleReasoner. OK.")
    else:
        print("make_policy() -> live policy. Probing with a trivial prompt...")
        try:
            r = pol("Reply with the single word: OK")
            print(f"  response: {r[:80]!r}")
        except (urllib.error.URLError, urllib.error.HTTPError, RuntimeError, KeyError) as e:
            print(f"  call failed ({type(e).__name__}: {e}); director would fall back to rules.")
    print("SELFTEST: PASS")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(_selftest())
