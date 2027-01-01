"""
Client for OpenAI-compatible chat completion APIs with a free tier, used as
extra providers for the re-typeset engine:

- Cloudflare Workers AI (Gemma 4 26B): 10,000 "neurons" a day for free (a page
  uses ~15), no training on inputs, nothing kept after processing.
- Groq (Qwen 3.8 27B, a preview model): for free, 100 requests a day and 1,000
  output tokens a minute (about one page a minute); a different model family,
  so its mistakes differ from Gemini's.
On their free plans neither can charge anything: a used-up limit is an error.

Model ids carry the provider as a prefix, e.g. "groq/qwen/qwen3.8-27b" or
"cloudflare/@cf/google/gemma-4-26b-a4b-it". Failures are raised as
ProviderError, a GeminiError, so the engine treats every provider the same:
status 429 with daily_quota for a used-up day, 5xx (or Cloudflare's
"capacity exceeded") for busy, 401/403 for a rejected key. Calls are logged
like the Gemini ones (logger "worksheet_cleaner.openai_compat"); keys and page
content are never logged.
"""

import base64
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Tuple

import requests

from gemini_client import RETRY_DELAYS, GeminiError, _redact, clean_api_key

log = logging.getLogger("worksheet_cleaner.openai_compat")

CLOUDFLARE_URL = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1/chat/completions"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
_CLOUDFLARE_DAILY_LIMIT = 3036   # "You have used up your daily free allocation of 10,000 neurons"
_CLOUDFLARE_BUSY = 3040          # "Capacity temporarily exceeded, please try again."
_DAILY_WORDS = re.compile(r"per day|\(RPD\)|\(TPD\)|daily", re.I)
_CLOUDFLARE_ACCOUNT = re.compile(r"[0-9a-f]{32}")


class ProviderError(GeminiError):
    """A failed call to an OpenAI-compatible provider (same fields as GeminiError)."""


@dataclass(frozen=True)
class Provider:
    name: str
    url: str                                   # may contain {account}
    key_name: str                              # entry in the keys dict
    extra_body: Dict = field(default_factory=dict)
    account_key_name: Optional[str] = None     # Cloudflare also needs an account id
    max_tokens: int = 8192                     # a page's HTML needs ~1,000 output tokens


PROVIDERS = {
    "cloudflare": Provider(
        "cloudflare", CLOUDFLARE_URL, "cloudflare_token",
        # Gemma 4 on Cloudflare "thinks" by default: slower and not needed to copy text.
        {"chat_template_kwargs": {"enable_thinking": False}},
        account_key_name="cloudflare_account",
    ),
    "groq": Provider(
        "groq", GROQ_URL, "groq",
        # Instruct mode; JSON output requires the reasoning to be hidden.
        {"reasoning_effort": "none", "reasoning_format": "hidden"},
        # Groq counts prompt + image (~2.6K) + the requested output against the free
        # 8,000 tokens/minute, so asking for 8K output would always be refused (413).
        max_tokens=4000,
    ),
}


def base_model(model: str) -> str:
    """The underlying model, e.g. "gemma-4-26b-a4b-it" for Cloudflare's and Google's Gemma."""
    return split_model(model)[1].rsplit("/", 1)[-1].lower()


def split_model(model: str):
    """("groq", "qwen/qwen3.8-27b") for "groq/qwen/qwen3.8-27b"; (None, model) for Gemini ids."""
    prefix, _, rest = model.partition("/")
    return (prefix, rest) if prefix in PROVIDERS and rest else (None, model)


def provider_of(model: str) -> str:
    """"gemini" for Gemini API model ids, else the provider prefix ("groq", "cloudflare")."""
    return split_model(model)[0] or "gemini"


def credential_names(provider_name: str) -> Tuple[str, ...]:
    """The entries of the keys dict that together make up one account at this provider."""
    if provider_name == "gemini":
        return ("gemini",)
    provider = PROVIDERS[provider_name]
    return tuple(name for name in (provider.key_name, provider.account_key_name) if name)


def has_keys(model: str, keys: Dict[str, str]) -> bool:
    """Whether `keys` has everything this model's provider needs."""
    return all(keys.get(name) for name in credential_names(provider_of(model)))


def _error_details(resp: requests.Response) -> tuple:
    """(message, Cloudflare error code or None) from either error body shape."""
    try:
        body = resp.json()
    except ValueError:
        return resp.text, None
    if isinstance(body, dict):
        errors = body.get("errors")
        if isinstance(errors, list) and errors and isinstance(errors[0], dict):
            return str(errors[0].get("message", resp.text)), errors[0].get("code")
        error = body.get("error")
        if isinstance(error, dict):
            return str(error.get("message", resp.text)), error.get("code")
        if isinstance(error, str):
            return error, None
    return resp.text, None


def call_vision(
    model: str,
    prompt: str,
    jpeg_bytes: bytes,
    keys: Dict[str, str],
    timeout: int = 180,
    on_retry: Optional[Callable[[str], None]] = None,
) -> str:
    """Sends one photo plus the prompt and returns the answer text (JSON requested)."""
    provider_name, model_id = split_model(model)
    if provider_name is None:
        raise ValueError(f"{model} is not an OpenAI-compatible provider model")
    provider = PROVIDERS[provider_name]
    key = clean_api_key(keys.get(provider.key_name, ""), f"{provider.name} API key")
    url = provider.url
    secrets = [key]
    if provider.account_key_name:
        account = clean_api_key(keys.get(provider.account_key_name, ""), f"{provider.name} account id")
        if not _CLOUDFLARE_ACCOUNT.fullmatch(account.lower()):
            raise ProviderError("The Cloudflare account ID should be 32 letters and digits "
                                "(Dashboard > Account home > Account ID).", 401)
        url = url.format(account=account)
        secrets.append(account)

    def redact(text: object) -> str:  # the account id is in the URL, so errors can echo it
        text = _redact(text, key)
        for secret in secrets[1:]:
            text = text.replace(secret, "***")
        return text

    data_url = "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode()
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": data_url, "detail": "high"}},
        ]}],
        "temperature": 0,
        "max_tokens": provider.max_tokens,
        "response_format": {"type": "json_object"},
        **provider.extra_body,
    }

    started = time.monotonic()
    for attempt, delay in enumerate(RETRY_DELAYS, 1):
        attempt_started = time.monotonic()
        try:
            resp = requests.post(url, headers={"Authorization": f"Bearer {key}"},
                                 json=payload, timeout=timeout)
        except requests.ConnectionError as e:  # nothing was sent yet: worth a retry
            log.warning("%s attempt %d: connection failed after %.1f s", model, attempt,
                        time.monotonic() - attempt_started)
            if delay is None:
                raise ProviderError(f"Could not reach {provider.name}: {redact(e)}") from e
            if on_retry:
                on_retry(f"could not connect, retrying in {delay} s")
            time.sleep(delay)
            continue
        except requests.RequestException as e:  # e.g. ReadTimeout: don't wait again
            log.warning("%s attempt %d: %s after %.1f s", model, attempt, type(e).__name__,
                        time.monotonic() - attempt_started)
            raise ProviderError(f"{provider.name} request failed: {redact(e)}") from e

        busy = resp.status_code >= 500
        if resp.status_code == 429:
            _, code = _error_details(resp)
            busy = code == _CLOUDFLARE_BUSY  # Cloudflare's "try again" is not a quota
        if not busy or delay is None:
            break
        log.warning("%s attempt %d: HTTP %d (busy) after %.1f s, retrying in %d s", model,
                    attempt, resp.status_code, time.monotonic() - attempt_started, delay)
        if on_retry:
            on_retry(f"busy (HTTP {resp.status_code}), retrying in {delay} s")
        time.sleep(delay)

    seconds = time.monotonic() - started
    if resp.status_code != 200:
        message, code = _error_details(resp)
        message = redact(message)
        if resp.status_code == 429 and code != _CLOUDFLARE_BUSY:
            daily = code == _CLOUDFLARE_DAILY_LIMIT or bool(_DAILY_WORDS.search(message))
            log.warning("%s: HTTP 429 (%s limit, retry after %s) after %.1f s", model,
                        "daily" if daily else "per-minute", resp.headers.get("retry-after", "?"),
                        seconds)
            raise ProviderError(f"{provider.name} rate limit reached (429): {message}", 429,
                                daily_quota=daily)
        log.warning("%s: HTTP %d after %.1f s in total", model, resp.status_code, seconds)
        raise ProviderError(f"{provider.name} API error ({resp.status_code}): {message}",
                            resp.status_code)

    try:
        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        content = (choice.get("message") or {}).get("content") or ""
    except (ValueError, AttributeError) as e:
        raise ProviderError(f"{provider.name} returned an unreadable answer", 200) from e
    usage = data.get("usage") or {}
    log.info("%s: HTTP 200 in %.1f s, tokens in=%s out=%s", model, seconds,
             usage.get("prompt_tokens", "?"), usage.get("completion_tokens", "?"))
    if isinstance(content, list):  # some providers return content parts
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.S)  # stray reasoning
    if not content.strip():
        raise ProviderError(f"{provider.name} returned no answer", 200)
    return content
