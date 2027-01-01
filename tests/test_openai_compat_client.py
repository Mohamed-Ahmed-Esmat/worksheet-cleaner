"""Tests for the Cloudflare / Groq client and for model chains that mix providers (all mocked)."""

import json
import logging
from unittest import mock

import pytest
import requests

import gemini_client
import openai_compat_client as oc
import retypeset as rt

GROQ = "groq/qwen/qwen3.8-27b"
CLOUDFLARE = "cloudflare/@cf/google/gemma-4-26b-a4b-it"
GEMINI = "gemini-robotics-er-2-preview"
ACCOUNT = "0123456789abcdef0123456789abcdef"
KEYS = {"groq": "gsk_test", "cloudflare_token": "cf_token", "cloudflare_account": ACCOUNT,
        "gemini": "AIzaKey"}
PAGE_JSON = json.dumps({"handwriting": [], "html": "<p>1-Das ist ........ Gitarre .</p>"})


def answer(content, usage=None) -> mock.Mock:
    resp = mock.Mock(status_code=200, text="", headers={})
    resp.json.return_value = {"choices": [{"message": {"content": content}}],
                              "usage": usage or {"prompt_tokens": 2100, "completion_tokens": 300}}
    return resp


def failure(status, body, headers=None) -> mock.Mock:
    resp = mock.Mock(status_code=status, text=json.dumps(body), headers=headers or {})
    resp.json.return_value = body
    return resp


@pytest.fixture
def post():
    with mock.patch.object(oc.requests, "post") as p, mock.patch.object(oc.time, "sleep") as s:
        p.sleep = s
        yield p


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------
def test_model_ids_name_their_provider():
    assert oc.split_model(GROQ) == ("groq", "qwen/qwen3.8-27b")
    assert oc.split_model(CLOUDFLARE) == ("cloudflare", "@cf/google/gemma-4-26b-a4b-it")
    assert oc.split_model(GEMINI) == (None, GEMINI)


def test_has_keys_needs_every_part_of_a_providers_credentials():
    assert oc.has_keys(GROQ, {"groq": "k"}) and not oc.has_keys(GROQ, {})
    assert not oc.has_keys(CLOUDFLARE, {"cloudflare_token": "t"})  # account id missing too
    assert oc.has_keys(CLOUDFLARE, {"cloudflare_token": "t", "cloudflare_account": "a"})
    assert oc.has_keys(GEMINI, {"gemini": "k"}) and not oc.has_keys(GEMINI, {"gemini": ""})


def test_providers_and_their_credentials():
    assert [oc.provider_of(m) for m in (GEMINI, GROQ, CLOUDFLARE)] == ["gemini", "groq", "cloudflare"]
    assert oc.credential_names("cloudflare") == ("cloudflare_token", "cloudflare_account")
    assert oc.credential_names("groq") == ("groq",)
    assert oc.credential_names("gemini") == ("gemini",)


def test_usable_models_need_a_providers_complete_credentials():
    chain = [GEMINI, GROQ, CLOUDFLARE]
    assert rt.usable_models("", {"cloudflare_token": "t"}, chain) == []  # half a Cloudflare pair
    assert rt.usable_models("", {"cloudflare_token": "t", "cloudflare_account": ACCOUNT},
                            chain) == [CLOUDFLARE]
    assert rt.usable_models("AIzaKey", {}, chain) == [GEMINI]
    assert rt.usable_models("AIzaKey", KEYS, chain) == chain


def test_groq_request_shape(post):
    post.return_value = answer(PAGE_JSON)
    assert oc.call_vision(GROQ, "PROMPT", b"jpeg", KEYS) == PAGE_JSON
    url = post.call_args.args[0]
    body = post.call_args.kwargs["json"]
    assert url == "https://api.groq.com/openai/v1/chat/completions"
    assert post.call_args.kwargs["headers"] == {"Authorization": "Bearer gsk_test"}
    assert body["model"] == "qwen/qwen3.8-27b"
    text, image = body["messages"][0]["content"]
    assert text == {"type": "text", "text": "PROMPT"}
    assert image["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert body["response_format"] == {"type": "json_object"} and body["temperature"] == 0
    assert body["reasoning_effort"] == "none" and body["reasoning_format"] == "hidden"
    # Groq counts the requested output against its free 8,000 tokens a minute
    assert body["max_tokens"] == 4000


def test_cloudflare_request_shape(post):
    post.return_value = answer(PAGE_JSON)
    oc.call_vision(CLOUDFLARE, "PROMPT", b"jpeg", KEYS)
    assert post.call_args.args[0] == (
        "https://api.cloudflare.com/client/v4/accounts/" + ACCOUNT + "/ai/v1/chat/completions"
    )
    assert post.call_args.kwargs["headers"] == {"Authorization": "Bearer cf_token"}
    body = post.call_args.kwargs["json"]
    assert body["model"] == "@cf/google/gemma-4-26b-a4b-it"
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in body and body["max_tokens"] == 8192


def test_malformed_cloudflare_account_is_refused_before_sending(post):
    with pytest.raises(oc.ProviderError) as info:
        oc.call_vision(CLOUDFLARE, "P", b"jpeg", {**KEYS, "cloudflare_account": "my-account"})
    assert info.value.status == 401 and not post.called and "32 letters" in str(info.value)


def test_cloudflare_errors_do_not_echo_the_account_id(post):
    post.return_value = failure(404, {"errors": [{
        "code": 7003, "message": f"Could not route to /client/v4/accounts/{ACCOUNT}/ai/v1"}]})
    with pytest.raises(oc.ProviderError) as info:
        oc.call_vision(CLOUDFLARE, "P", b"jpeg", KEYS)
    assert ACCOUNT not in str(info.value) and "/accounts/***/" in str(info.value)


def test_answer_parts_and_stray_reasoning_are_cleaned(post):
    post.return_value = answer([{"type": "text", "text": "<think>hmm</think>"},
                                {"type": "text", "text": PAGE_JSON}])
    assert oc.call_vision(GROQ, "P", b"jpeg", KEYS) == PAGE_JSON


def test_empty_answer_is_an_error(post):
    post.return_value = answer("   ")
    with pytest.raises(oc.ProviderError, match="no answer"):
        oc.call_vision(GROQ, "P", b"jpeg", KEYS)


# ---------------------------------------------------------------------------
# Errors and retries
# ---------------------------------------------------------------------------
def test_groq_daily_limit_is_recognised(post):
    post.return_value = failure(429, {"error": {"message": "Rate limit reached for model "
                                                "`qwen/qwen3.8-27b` on requests per day (RPD): "
                                                "Limit 1000, Used 1000", "type": "requests"}},
                                {"retry-after": "3600"})
    with pytest.raises(oc.ProviderError) as info:
        oc.call_vision(GROQ, "P", b"jpeg", KEYS)
    assert info.value.is_quota and info.value.daily_quota


def test_groq_per_minute_limit_is_not_daily(post):
    post.return_value = failure(429, {"error": {"message": "Rate limit reached on tokens per "
                                                "minute (TPM): Limit 8000"}})
    with pytest.raises(oc.ProviderError) as info:
        oc.call_vision(GROQ, "P", b"jpeg", KEYS)
    assert info.value.is_quota and not info.value.daily_quota


def test_cloudflare_used_up_allocation_is_daily(post):
    post.return_value = failure(429, {"success": False, "errors": [{
        "code": 3036, "message": "You have used up your daily free allocation of 10,000 neurons."}]})
    with pytest.raises(oc.ProviderError) as info:
        oc.call_vision(CLOUDFLARE, "P", b"jpeg", KEYS)
    assert info.value.daily_quota


def test_cloudflare_capacity_error_is_retried_as_busy(post):
    busy = failure(429, {"errors": [{"code": 3040, "message": "Capacity temporarily exceeded"}]})
    post.side_effect = [busy, answer(PAGE_JSON)]
    assert oc.call_vision(CLOUDFLARE, "P", b"jpeg", KEYS) == PAGE_JSON
    assert post.call_count == 2 and [c.args[0] for c in post.sleep.call_args_list] == [2]


def test_server_errors_are_retried_then_reported(post):
    post.return_value = failure(503, {"error": {"message": "overloaded"}})
    with pytest.raises(oc.ProviderError) as info:
        oc.call_vision(GROQ, "P", b"jpeg", KEYS)
    assert post.call_count == 3 and info.value.status == 503 and info.value.is_unavailable


def test_read_timeout_is_not_retried(post):
    post.side_effect = requests.ReadTimeout("slow")
    with pytest.raises(oc.ProviderError):
        oc.call_vision(GROQ, "P", b"jpeg", KEYS)
    assert post.call_count == 1


def test_rejected_key_keeps_its_status_and_is_redacted(post):
    post.return_value = failure(401, {"error": {"message": "Invalid API Key gsk_test"}})
    with pytest.raises(oc.ProviderError) as info:
        oc.call_vision(GROQ, "P", b"jpeg", KEYS)
    assert info.value.status == 401 and "gsk_test" not in str(info.value)


def test_invalid_key_characters_are_rejected_before_sending(post):
    with pytest.raises(gemini_client.GeminiError) as info:
        oc.call_vision(GROQ, "P", b"jpeg", {"groq": "gsk_é"})
    assert info.value.status == 401 and not post.called and "groq API key" in str(info.value)


def test_successful_call_is_logged_with_tokens(post, caplog):
    logger = logging.getLogger("worksheet_cleaner")
    logger.addHandler(caplog.handler)
    try:
        post.return_value = answer(PAGE_JSON)
        with caplog.at_level(logging.INFO, logger="worksheet_cleaner"):
            oc.call_vision(GROQ, "P", b"jpeg", KEYS)
    finally:
        logger.removeHandler(caplog.handler)
    assert f"{GROQ}: HTTP 200 in" in caplog.text and "tokens in=2100 out=300" in caplog.text
    assert "gsk_test" not in caplog.text


# ---------------------------------------------------------------------------
# Chains that mix providers
# ---------------------------------------------------------------------------
def route(responses):
    """requests.post replacement for both clients, answering by provider."""
    calls = []

    def post(url, headers, json, timeout):
        if "api.groq.com" in url:
            calls.append(GROQ)
            return responses[GROQ]
        if "api.cloudflare.com" in url:
            calls.append(CLOUDFLARE)
            return responses[CLOUDFLARE]
        calls.append(GEMINI)
        return responses[GEMINI]

    post.calls = calls
    return post


def gemini_answer(text):
    resp = mock.Mock(status_code=200, text=text)
    resp.json.return_value = {"candidates": [{"content": {"parts": [{"text": text}]}}]}
    return resp


def run_chain(chain, responses, api_key="AIzaKey", extra=None):
    post = route(responses)
    with mock.patch.object(gemini_client.requests, "post", side_effect=post), \
            mock.patch.object(gemini_client.time, "sleep"):
        result = rt.transcribe_page(b"jpeg", api_key, chain=chain,
                                    extra_keys=extra if extra is not None else KEYS)
    return result, post.calls


def test_gemini_and_groq_read_side_by_side():
    result, calls = run_chain([GEMINI, GROQ, CLOUDFLARE],
                              {GEMINI: gemini_answer(PAGE_JSON), GROQ: answer(PAGE_JSON)})
    assert (result.model, result.verify_model) == (GEMINI, GROQ)
    assert sorted(calls) == sorted([GEMINI, GROQ])


def test_models_without_keys_are_left_out():
    result, calls = run_chain([GEMINI, GROQ, CLOUDFLARE],
                              {GROQ: answer(PAGE_JSON), CLOUDFLARE: answer(PAGE_JSON)},
                              api_key="")
    assert (result.model, result.verify_model) == (GROQ, CLOUDFLARE)
    assert GEMINI not in calls


def test_no_key_at_all_is_reported():
    with pytest.raises(rt.RetypeError, match="No API key"):
        rt.transcribe_page(b"jpeg", "", chain=[GEMINI, GROQ], extra_keys={})


def test_rejected_groq_key_does_not_stop_the_other_providers():
    rejected = failure(401, {"error": {"message": "Invalid API Key"}})
    # Groq and Gemini start together; once Groq refuses the key, its other model is skipped.
    result, calls = run_chain(
        [GROQ, GEMINI, "groq/other-model", CLOUDFLARE],
        {GROQ: rejected, GEMINI: gemini_answer(PAGE_JSON), CLOUDFLARE: answer(PAGE_JSON)},
    )
    assert (result.model, result.verify_model) == (GEMINI, CLOUDFLARE)
    assert calls.count(GROQ) == 1  # "groq/other-model" (also sent to Groq) was skipped
    assert any("Groq API key was rejected" in n for n in result.notes)


def test_daily_limit_of_an_extra_provider_is_remembered():
    daily = failure(429, {"errors": [{"code": 3036, "message": "daily free allocation used"}]})
    result, _ = run_chain([CLOUDFLARE, GEMINI, GROQ],
                          {CLOUDFLARE: daily, GEMINI: gemini_answer(PAGE_JSON),
                           GROQ: answer(PAGE_JSON)})
    assert result.exhausted == {CLOUDFLARE}
    assert (result.model, result.verify_model) == (GEMINI, GROQ)


def test_page_too_large_for_a_free_tier_is_not_sent_there_again_today():
    too_big = failure(413, {"error": {"message": "Request too large on tokens per minute (TPM): "
                                                 "Limit 8000, Requested 9100", "type": "tokens"}})
    result, calls = run_chain([GROQ, GEMINI, CLOUDFLARE],
                              {GROQ: too_big, GEMINI: gemini_answer(PAGE_JSON),
                               CLOUDFLARE: answer(PAGE_JSON)})
    assert calls.count(GROQ) == 1  # a 413 is not retried
    assert result.exhausted == {GROQ}
    assert (result.model, result.verify_model) == (GEMINI, CLOUDFLARE)
    assert any("too large for its free tier" in n for n in result.notes)


GOOGLE_GEMMA = "gemma-4-26b-a4b-it"  # the model Cloudflare also serves


def test_the_same_model_from_two_providers_does_not_check_itself():
    result, calls = run_chain([CLOUDFLARE, GOOGLE_GEMMA, GROQ],
                              {CLOUDFLARE: answer(PAGE_JSON), GEMINI: gemini_answer(PAGE_JSON),
                               GROQ: answer(PAGE_JSON)})
    assert (result.model, result.verify_model) == (CLOUDFLARE, GROQ)
    assert GEMINI not in calls  # (route() names every Gemini API call GEMINI)

    result, _ = run_chain([CLOUDFLARE, GOOGLE_GEMMA],
                          {CLOUDFLARE: answer(PAGE_JSON), GEMINI: gemini_answer(PAGE_JSON)})
    assert result.verify_model is None
    assert any("No second model was available" in n for n in result.notes)


def test_the_same_model_from_another_provider_stands_in_when_one_fails():
    down = failure(503, {"error": {"message": "overloaded"}})
    result, _ = run_chain([CLOUDFLARE, GOOGLE_GEMMA, GROQ],
                          {CLOUDFLARE: down, GEMINI: gemini_answer(PAGE_JSON),
                           GROQ: answer(PAGE_JSON)})
    assert (result.model, result.verify_model) == (GOOGLE_GEMMA, GROQ)
