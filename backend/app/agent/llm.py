"""LLM access with automatic fallback (Groq first for speed; Gemini if Groq is rate-limited or down).

Both are called through the OpenAI-compatible API, so tools/messages have the same shape for each.
Model choice comes from scripts/bench_llm.py results (Nov 2026): Groq qwen/qwen3.8-27b with reasoning
off answered in ~0.1 s and called tools correctly; gpt-oss models invented tools; Gemini 3 free tier was
slow/overloaded, so it is the fallback and the summary model.
"""

import logging

import openai
from openai import AsyncOpenAI

from app.config import settings

log = logging.getLogger("llm")

_RETRYABLE = (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError)


class LLMUnavailable(RuntimeError):
    pass


def assistant_tool_message(msg) -> dict:
    """Turn an assistant message with tool calls back into a request message, keeping provider-specific
    fields (Gemini 3 requires its hidden thought signature to be sent back, or the next call fails)."""
    data = msg.model_dump(exclude_none=True)
    data["role"] = "assistant"
    data["content"] = data.get("content") or ""
    for key in ("refusal", "annotations", "audio", "function_call", "reasoning"):
        data.pop(key, None)
    return data


def _portable(messages: list[dict], provider: str) -> list[dict]:
    """Make a message history safe to send to `provider` after a mid-turn fallback.

    Gemini 3 rejects tool calls it didn't make (no thought signature), so tool steps made by another
    provider are flattened into a plain note. Other providers just get the Gemini-only field removed.
    """
    out: list[dict] = []
    flattened_ids: dict[str, str] = {}
    for m in messages:
        calls = m.get("tool_calls") if m.get("role") == "assistant" else None
        if calls:
            signed = any("extra_content" in tc for tc in calls)
            if provider == "gemini" and not signed:
                for tc in calls:
                    flattened_ids[tc["id"]] = f"{tc['function']['name']}({tc['function']['arguments']})"
                continue
            if provider != "gemini" and signed:
                m = {**m, "tool_calls": [{k: v for k, v in tc.items() if k != "extra_content"} for tc in calls]}
        elif m.get("role") == "tool" and m.get("tool_call_id") in flattened_ids:
            out.append({"role": "system", "content": f"Already done this turn: {flattened_ids[m['tool_call_id']]} -> {m['content']}"})
            continue
        out.append(m)
    return out


def _extra_params(provider: str) -> dict:
    if provider == "groq" and settings.groq_reasoning_effort:
        return {"reasoning_effort": settings.groq_reasoning_effort}  # "none" = no hidden thinking -> fastest replies
    if provider == "gemini" and settings.gemini_reasoning_effort:
        return {"reasoning_effort": settings.gemini_reasoning_effort}
    if provider == "nvidia":
        budget = settings.nvidia_reasoning_budget
        return {"extra_body": {"chat_template_kwargs": {"enable_thinking": budget > 0},
                               **({"reasoning_budget": budget} if budget else {})}}
    return {}


class LLM:
    def __init__(self, prefer: str = "groq"):
        providers = {
            "groq": (settings.groq_api_key, settings.groq_base_url, settings.groq_model),
            "gemini": (settings.gemini_api_key, settings.gemini_base_url, settings.gemini_model),
            "nvidia": (settings.nvidia_api_key, settings.nvidia_base_url, settings.nvidia_model),
        }
        # Nemotron only when asked for (the dashboard assistant): other callers keep their Groq -> Gemini fallback
        order = [prefer] + [p for p in providers if p not in (prefer, "nvidia")]
        self.providers = [
            (name, AsyncOpenAI(api_key=key, base_url=url, timeout=90 if name == "nvidia" else 20, max_retries=0), model)
            for name in order
            for key, url, model in [providers[name]]
            if key
        ]

    async def chat(self, messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.3,
                   max_tokens: int = 600) -> tuple[object, str]:
        """Returns (assistant message, provider name)."""
        if not self.providers:
            raise LLMUnavailable("No LLM API key configured. Set GROQ_API_KEY and/or GEMINI_API_KEY in .env")
        last_error: Exception | None = None
        for name, client, model in self.providers:
            try:
                kwargs = dict(model=model, messages=_portable(messages, name), temperature=temperature,
                              max_tokens=max_tokens, **_extra_params(name))
                if tools:
                    kwargs.update(tools=tools, tool_choice="auto")
                resp = await client.chat.completions.create(**kwargs)
                return resp.choices[0].message, name
            except _RETRYABLE as e:
                log.warning("LLM provider %s failed (%s), trying next", name, type(e).__name__)
                last_error = e
            except openai.APIStatusError as e:
                log.error("LLM provider %s error %s: %s", name, e.status_code, e.message)
                last_error = e
        raise LLMUnavailable(f"All LLM providers failed: {last_error}")
