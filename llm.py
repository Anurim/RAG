"""
Every LLM call in this project goes to Google Gemini.

    pip install openai          # Gemini accepts the OpenAI format
    export GEMINI_API_KEY=...   # free key from https://aistudio.google.com
    python llm.py               # check the key works

Calls are spaced out to stay inside the free limits. If a model is busy or out of
quota, the next one in MODELS is tried. See your limits: aistudio.google.com/rate-limit

    GEMINI_MODEL   try this model first
    GEMINI_RPM     requests per minute you are allowed (default 9)
"""
import json
import os
import re
import threading
import time
from functools import lru_cache

from openai import APIStatusError, OpenAI

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
# Flash-Lite has far higher free limits than Flash. Each model has its own daily quota
MODELS = list(dict.fromkeys(filter(None, [
    os.environ.get("GEMINI_MODEL"), "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"])))
MODEL = MODELS[0]
SECONDS_BETWEEN_CALLS = 60 / float(os.environ.get("GEMINI_RPM") or 9)
MAX_TOKENS = 4096  # leaves room for the model to think before answering
TRIES = 3          # per model. Failed calls can count towards the quota, so keep it low

_next_call = 0.0
_lock = threading.Lock()
_used_up = set()  # models that are out of quota or missing, skipped for this run


@lru_cache
def client():
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY first")
    return OpenAI(api_key=key, base_url=BASE_URL, max_retries=0)  # chat() does the retrying


def _text(text):
    if not (text or "").strip():
        raise RuntimeError("Gemini returned an empty answer")
    return text.strip()


def _wait_turn():
    """Give each call its own time slot, also when several threads call at once."""
    global _next_call
    with _lock:
        slot = max(time.monotonic(), _next_call)
        _next_call = slot + SECONDS_BETWEEN_CALLS
    time.sleep(max(0.0, slot - time.monotonic()))


def chat(messages, **options):
    """Send messages to Gemini, waiting or changing model when a limit is hit."""
    problem = "no model left to try today"
    for model in MODELS:
        if model in _used_up:
            continue
        for attempt in range(1, TRIES + 1):
            _wait_turn()
            try:
                return client().chat.completions.create(
                    model=model, max_tokens=MAX_TOKENS, messages=messages, **options,
                ).choices[0].message
            except APIStatusError as e:
                details, code = e.response.text, e.status_code
                found = re.search(r'"message":\s*"([^"\\]{1,160})', details)
                problem = f"{model}: {code} {found[1] if found else ''}".strip()
                if code == 404 or (code == 429 and "PerDay" in details):
                    _used_up.add(model)
                    print(f"  [Gemini] {model} "
                          f"{'not found' if code == 404 else 'has no free requests left today'}")
                    break
                if code != 429 and code < 500:
                    # a wrong key or a bad request will not fix itself
                    raise RuntimeError(f"Gemini refused: {problem}") from None
                if attempt == TRIES:
                    break
                asked = re.search(r'"retryDelay":\s*"([\d.]+)s"', details)
                wait = (min(float(asked[1]) + 1, 90) if asked
                        else 30 * attempt if code == 429 else 5 * 2 ** attempt)
                print(f"  [Gemini] {'limit reached' if code == 429 else 'server busy'} "
                      f"({code}), waiting {wait:.0f}s...")
                time.sleep(wait)
    raise RuntimeError(f"Gemini unavailable. Last problem: {problem}")


def ask_llm(prompt, system="You are a helpful assistant."):
    """Send one prompt and return the answer as text."""
    return _text(chat([{"role": "system", "content": system},
                       {"role": "user", "content": prompt}]).content)


def ask_with_search(question, search, max_steps=5):
    """Let Gemini call search(query) as often as it needs, then answer."""
    tools = [{"type": "function", "function": {
        "name": "search_docs",
        "description": "Search company policies and support documents.",
        "parameters": {"type": "object", "required": ["query"],
                       "properties": {"query": {"type": "string"}}}}}]
    messages = [{"role": "user", "content": question}]

    for _ in range(max_steps):
        msg = chat(messages, tools=tools)
        if not msg.tool_calls:
            return _text(msg.content)
        messages.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [c.model_dump(exclude_none=True)
                                        for c in msg.tool_calls]})
        for call in msg.tool_calls:
            query = json.loads(call.function.arguments)["query"]
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": search(query)})
    raise RuntimeError("Stopped: too many search steps")


if __name__ == "__main__":
    print(f"Testing {MODEL}...")
    print(ask_llm("Say hello in five words."))
