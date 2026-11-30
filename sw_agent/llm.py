"""Minimal, dependency-free LLM client (Anthropic or OpenAI-compatible).

Optional by design: the POC must run (and be evaluated) with no key and no
network.  When ``SWA_LLM_PROVIDER`` is set and a key is present, the
Resolver uses the LLM to rewrite runbook steps into plain language — and the
grounding validator decides whether that output is allowed through.

In production on the phData Intelligence Platform this would be the
platform's model gateway (e.g. Snowflake Cortex ``COMPLETE`` / Bedrock),
which adds central rate limiting, PII filtering and cost tracking.
"""
from __future__ import annotations

import json
import os
import urllib.request

from .config import SETTINGS


class LLMUnavailable(RuntimeError):
    pass


class LLMClient:
    def __init__(self, provider: str, model: str):
        self.provider = provider
        self.model = model
        if provider == "anthropic":
            self.key = os.environ.get("ANTHROPIC_API_KEY")
        elif provider == "openai":
            self.key = os.environ.get("OPENAI_API_KEY")
        else:
            raise LLMUnavailable(f"unknown provider {provider}")
        if not self.key:
            raise LLMUnavailable(f"no API key for {provider}")

    def complete(self, system: str, user: str, max_tokens: int = 1200) -> str:
        try:
            if self.provider == "anthropic":
                req = urllib.request.Request(
                    "https://api.anthropic.com/v1/messages",
                    data=json.dumps({"model": self.model, "max_tokens": max_tokens, "temperature": SETTINGS.llm_temperature,
                                     "system": system, "messages": [{"role": "user", "content": user}]}).encode(),
                    headers={"x-api-key": self.key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    return json.loads(r.read())["content"][0]["text"]
            req = urllib.request.Request(
                os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1") + "/chat/completions",
                data=json.dumps({"model": self.model, "temperature": SETTINGS.llm_temperature,
                                 "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}).encode(),
                headers={"Authorization": f"Bearer {self.key}", "content-type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read())["choices"][0]["message"]["content"]
        except Exception as e:  # noqa: BLE001 — any transport/API failure degrades to extractive
            raise LLMUnavailable(repr(e)[:120]) from e


def make_llm() -> LLMClient | None:
    if SETTINGS.llm_provider in ("", "none"):
        return None
    try:
        return LLMClient(SETTINGS.llm_provider, SETTINGS.llm_model)
    except LLMUnavailable:
        return None
