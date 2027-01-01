"""Tests for the re-typeset engine. Gemini calls are always mocked."""

import json
import logging
import os
import re
import threading
from collections import Counter
from unittest import mock

import cv2
import numpy as np
import pypdfium2 as pdfium
import pytest
import requests

import gemini_client
import retypeset as rt

# The chain tests run against a fixed three-model chain, independent of the
# production order (which test_production_chain_order pins separately).
ROBOTICS, FLASH, GEMMA = "gemini-robotics-er-2-preview", "gemini-3-flash-preview", "gemma-4-26b-a4b-it"
PRODUCTION_CHAIN = rt.RETYPE_CHAIN  # read before the fixture below replaces it


@pytest.fixture(autouse=True)
def three_model_chain(monkeypatch):
    monkeypatch.setattr(rt, "RETYPE_CHAIN", (ROBOTICS, FLASH, GEMMA))


def test_production_chain_order():
    assert PRODUCTION_CHAIN == (
        "gemini-robotics-er-2-preview",
        "gemini-3-flash-preview",
        "gemini-3.1-flash-lite",
        "gemma-4-26b-a4b-it",
        "groq/qwen/qwen3.8-27b",
        "cloudflare/@cf/google/gemma-4-26b-a4b-it",
    )

PAGE = (
    "<h1>Grammatik</h1>"
    "<p>1-Das ist ........ Gitarre .</p>"
    "<p>1-Das ist ( der - das - die ) Junge .</p>"
    "<p>4- cool- süß- Junge- Interessant.</p>"
)


def reply(html: str = PAGE, handwriting=None) -> str:
    return json.dumps({"handwriting": handwriting or [], "html": html}, ensure_ascii=False)


def ok(text: str) -> mock.Mock:
    resp = mock.Mock(status_code=200, text=text)
    resp.json.return_value = {"candidates": [{"content": {"parts": [{"text": text}]}}]}
    return resp


def error(status: int, message: str) -> mock.Mock:
    resp = mock.Mock(status_code=status, text=message)
    resp.json.return_value = {"error": {"message": message}}
    return resp


class FakeGemini:
    """Routes generateContent calls by model id and records them."""

    def __init__(self, **responses):
        # keyword = model id with '-' and '.' replaced by '_'
        self.responses = {k: v if isinstance(v, list) else [v] for k, v in responses.items()}
        self.calls = []

    def __call__(self, url, headers, json, timeout):
        model = url.split("/models/")[1].split(":")[0]
        self.calls.append((model, json))
        queue = self.responses[model.replace("-", "_").replace(".", "_")]
        return queue.pop(0) if len(queue) > 1 else queue[0]

    @property
    def models_called(self):
        return [m for m, _ in self.calls]


def key(model: str) -> str:
    return model.replace("-", "_").replace(".", "_")


@pytest.fixture
def fake():
    def install(**responses):
        f = FakeGemini(**{key(m): r for m, r in responses.items()})
        patches = [
            mock.patch.object(gemini_client.requests, "post", side_effect=f),
            mock.patch.object(gemini_client.time, "sleep"),
        ]
        for p in patches:
            p.start()
        install.patches.extend(patches)
        return f

    install.patches = []
    yield install
    for p in install.patches:
        p.stop()


# ---------------------------------------------------------------------------
# parse_reply / generation_config
# ---------------------------------------------------------------------------
def test_parse_reply_reads_json():
    html, hw = rt.parse_reply(reply(handwriting=[{"handwritten": "die"}]))
    assert html == PAGE and hw == [{"handwritten": "die"}]


def test_parse_reply_tolerates_code_fence_and_trailing_text():
    text = "```json\n" + reply() + "\n```"
    assert rt.parse_reply(text)[0] == PAGE
    assert rt.parse_reply("Here you go: " + reply() + " hope this helps")[0] == PAGE


def test_parse_reply_accepts_plain_html():
    assert rt.parse_reply(PAGE) == (PAGE, [])


def test_parse_reply_rejects_reply_without_html():
    with pytest.raises(ValueError):
        rt.parse_reply('{"handwriting": [], "html": ""}')
    with pytest.raises(ValueError):
        rt.parse_reply("Sorry, I cannot help with that.")


def test_generation_config_has_no_thinking_settings_for_gemma():
    assert "thinkingConfig" not in rt.generation_config(GEMMA)
    assert rt.generation_config(ROBOTICS)["thinkingConfig"] == {"thinkingLevel": "minimal"}
    for model in rt.RETYPE_CHAIN:
        cfg = rt.generation_config(model)
        assert cfg["responseMimeType"] == "application/json" and cfg["temperature"] == 0


# ---------------------------------------------------------------------------
# transcribe_page: model chain and cross-check
# ---------------------------------------------------------------------------
def test_reads_with_first_model_and_checks_with_second(fake):
    misread = PAGE.replace("süß- Junge-", "süß- unge-")
    f = fake(**{ROBOTICS: ok(reply()), FLASH: ok(reply(misread))})

    result = rt.transcribe_page(b"jpeg", " key ")

    assert sorted(f.models_called) == sorted([ROBOTICS, FLASH])
    assert (result.model, result.verify_model) == (ROBOTICS, FLASH)
    assert result.flagged == [
        rt.LineDiff("4- cool- süß- Junge- Interessant.", "4- cool- süß- unge- Interessant.")
    ]
    headers_key = gemini_client.requests.post.call_args.kwargs["headers"]["x-goog-api-key"]
    assert headers_key == "key"


def test_identical_readings_are_not_flagged_despite_spacing_and_blank_length(fake):
    other = (PAGE.replace("........", "." * 40)
             .replace("1-Das ist (", "1-Das ist(")
             .replace("Interessant.", "Interessant ."))
    fake(**{ROBOTICS: ok(reply()), FLASH: ok(reply(other))})
    assert rt.transcribe_page(b"jpeg", "k").flagged == []


def test_verify_off_makes_a_single_call(fake):
    f = fake(**{ROBOTICS: ok(reply())})
    result = rt.transcribe_page(b"jpeg", "k", verify=False)
    assert f.models_called == [ROBOTICS] and result.verify_model is None


def quota_error(quota_id: str) -> mock.Mock:
    resp = error(429, "Quota exceeded for metric generate_content_free_tier_requests, limit: 20")
    resp.json.return_value["error"]["details"] = [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
         "violations": [{"quotaId": quota_id, "quotaValue": "20"}]},
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "41s"},
    ]
    return resp


def test_daily_quota_error_falls_back_and_marks_model_exhausted(fake):
    f = fake(**{
        ROBOTICS: quota_error("GenerateRequestsPerDayPerProjectPerModel-FreeTier"),
        FLASH: ok(reply()),
        GEMMA: ok(reply()),
    })
    result = rt.transcribe_page(b"jpeg", "k")
    assert set(f.models_called[:2]) == {ROBOTICS, FLASH} and f.models_called[2] == GEMMA
    assert (result.model, result.verify_model) == (FLASH, GEMMA)
    assert result.exhausted == {ROBOTICS}
    assert any("today's free quota" in n for n in result.notes)


def test_per_minute_quota_error_skips_model_only_for_this_page(fake):
    fake(**{
        ROBOTICS: quota_error("GenerateRequestsPerMinutePerProjectPerModel-FreeTier"),
        FLASH: ok(reply()),
        GEMMA: ok(reply()),
    })
    result = rt.transcribe_page(b"jpeg", "k")
    assert result.model == FLASH and result.exhausted == set()
    assert any("per-minute" in n for n in result.notes)


def test_skipped_models_are_not_called(fake):
    f = fake(**{FLASH: ok(reply()), GEMMA: ok(reply())})
    result = rt.transcribe_page(b"jpeg", "k", skip={ROBOTICS})
    assert ROBOTICS not in f.models_called and result.model == FLASH


def test_overloaded_model_is_retried_then_skipped(fake):
    busy = error(503, "high demand")
    f = fake(**{ROBOTICS: busy, FLASH: ok(reply()), GEMMA: ok(reply())})
    result = rt.transcribe_page(b"jpeg", "k")
    assert f.models_called.count(ROBOTICS) == 3
    assert [c.args[0] for c in gemini_client.time.sleep.call_args_list] == [2, 5]
    assert result.model == FLASH and ROBOTICS not in result.exhausted


def test_unusable_reply_moves_to_next_model(fake):
    f = fake(**{ROBOTICS: ok("I can't read this image."), FLASH: ok(reply()), GEMMA: ok(reply())})
    result = rt.transcribe_page(b"jpeg", "k")
    assert result.model == FLASH and set(f.models_called[:2]) == {ROBOTICS, FLASH}


def test_last_model_reads_without_cross_check(fake):
    fake(**{GEMMA: ok(reply())})
    result = rt.transcribe_page(b"jpeg", "k", skip={ROBOTICS, FLASH})
    assert result.model == GEMMA and result.verify_model is None
    assert any("not double-checked" in n for n in result.notes)


def test_failed_cross_check_still_returns_the_reading(fake):
    fake(**{ROBOTICS: ok(reply()), FLASH: error(500, "boom"), GEMMA: error(500, "boom")})
    result = rt.transcribe_page(b"jpeg", "k")
    assert result.model == ROBOTICS and result.verify_model is None
    assert any("not double-checked" in n for n in result.notes)


def test_rejected_api_key_stops_immediately(fake):
    rejected = error(400, "API key not valid. Please pass a valid API key.")
    f = fake(**{ROBOTICS: rejected, FLASH: rejected, GEMMA: ok(reply())})
    with pytest.raises(rt.RetypeError, match="key was rejected"):
        rt.transcribe_page(b"jpeg", "bad")
    assert sorted(f.models_called) == sorted([ROBOTICS, FLASH])  # Gemma is never tried


def test_all_models_failing_raises(fake):
    fake(**{m: error(500, "boom") for m in rt.RETYPE_CHAIN})
    with pytest.raises(rt.RetypeError, match="No model could read the page"):
        rt.transcribe_page(b"jpeg", "k")


def test_failure_still_reports_models_whose_daily_quota_ran_out(fake):
    daily = quota_error("GenerateRequestsPerDayPerProjectPerModel-FreeTier")
    fake(**{ROBOTICS: daily, FLASH: daily, GEMMA: error(503, "busy")})
    with pytest.raises(rt.RetypeError) as info:
        rt.transcribe_page(b"jpeg", "k")
    assert info.value.exhausted == {ROBOTICS, FLASH}


def test_reply_with_no_printed_text_after_sanitizing_moves_to_next_model(fake):
    empty = ok(reply("<script>alert(1)</script><p>  </p>"))
    fake(**{ROBOTICS: empty, FLASH: ok(reply()), GEMMA: ok(reply())})
    result = rt.transcribe_page(b"jpeg", "k")
    assert result.model == FLASH and any("no printed text" in n for n in result.notes)


def test_everything_skipped_raises_without_calls(fake):
    f = fake()
    with pytest.raises(rt.RetypeError, match="quota"):
        rt.transcribe_page(b"jpeg", "k", skip=set(rt.RETYPE_CHAIN))
    assert f.calls == []


def test_gemma_request_omits_thinking_config(fake):
    f = fake(**{GEMMA: ok(reply())})
    rt.transcribe_page(b"jpeg", "k", skip={ROBOTICS, FLASH})
    payload = f.calls[0][1]
    assert "thinkingConfig" not in payload["generationConfig"]
    assert payload["contents"][0]["parts"][1]["text"] == rt.RETYPE_PROMPT


# ---------------------------------------------------------------------------
# compare_readings
# ---------------------------------------------------------------------------
def test_compare_flags_case_changes_and_missing_lines():
    a = "<p>Spiele mit !</p><p>2-Ich ........ Emil .</p><table><tr><td>ich</td><td></td></tr></table>"
    b = "<p>spiele mit !</p><table><tr><td>ich</td><td></td></tr></table>"
    assert rt.compare_readings(a, b) == [
        rt.LineDiff("Spiele mit !", "spiele mit !"),
        rt.LineDiff("2-Ich ........ Emil .", ""),
    ]


def test_text_lines_splits_blocks_and_table_rows():
    html = "<h2>Titel</h2><p>a<br>b</p><table><tr><th>x</th><th>y</th></tr></table>"
    assert rt.text_lines(html) == ["Titel", "a", "b", "x | y"]


# ---------------------------------------------------------------------------
# sanitize_html
# ---------------------------------------------------------------------------
def test_sanitize_removes_scripts_styles_links_and_attributes():
    raw = (
        '<p style="color:red" onclick="x()">Hallo<script>alert(1)</script></p>'
        '<style>p{}</style><a href="http://evil.example">Link</a>'
        '<table border="1"><tr><td colspan="2" style="x">A</td><td colspan="x">B</td></tr></table>'
        '<p class="num">5</p><p class="evil">6</p>'
    )
    html, figures = rt.sanitize_html(raw)
    assert html == (
        "<p>Hallo</p>Link<table><tr><td colspan=\"2\">A</td><td>B</td></tr></table>"
        '<p class="num">5</p><p>6</p>'
    )
    assert figures == []


def test_sanitize_replaces_pictures_and_records_their_boxes():
    html, figures = rt.sanitize_html(
        '<img src="https://x.example/a.png" data-box="10, 20,300,400"><img data-box="bad">'
    )
    assert html.count("[picture]") == 2 and "src" not in html and "example" not in html
    assert figures == [rt.Figure((10, 20, 300, 400)), rt.Figure(None)]


def test_sanitize_escapes_text_and_widens_blanks():
    html, _ = rt.sanitize_html("<p>1 &lt; 2 und ich ... Saxofon … gut. Ende.</p>")
    assert "1 &lt; 2" in html
    assert "ich " + "." * rt.MIN_BLANK_DOTS + " Saxofon " + "." * rt.MIN_BLANK_DOTS + " gut." in html
    assert "Ende." in html  # a single full stop is not a blank


# ---------------------------------------------------------------------------
# render_pdf / render_preview
# ---------------------------------------------------------------------------
def test_render_pdf_puts_each_worksheet_on_its_own_page_with_umlauts():
    pdf = rt.render_pdf([
        rt.sanitize_html("<h1>Grammatik</h1><p>5-Das ist ( der - das - die ) Fußball .</p>")[0],
        rt.sanitize_html("<p>2- Monopoly- Tennis- Fußball- Mädchen</p>")[0],
    ])
    assert pdf.startswith(b"%PDF")
    doc = pdfium.PdfDocument(pdf)
    try:
        assert len(doc) == 2
        first = doc[0].get_textpage().get_text_bounded()
        second = doc[1].get_textpage().get_text_bounded()
    finally:
        doc.close()
    assert "Fußball" in first and "Mädchen" in second


def test_render_preview_returns_png_per_page():
    pngs = rt.render_preview(rt.render_pdf(["<p>Hallo</p>"]), scale=0.5)
    assert len(pngs) == 1 and pngs[0].startswith(b"\x89PNG")


def test_renderer_cannot_read_local_files_or_the_network():
    # Bypass the sanitizer on purpose: the resource policy is the last line of defence.
    photo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "table_crop.png"))
    plain = rt.render_pdf(["<p>x</p>"])
    with mock.patch("socket.create_connection", side_effect=AssertionError("network used")):
        with_image = rt.render_pdf([f'<p>x</p><img src="{photo}"><img src="http://example.com/a.png">'])
    assert abs(len(with_image) - len(plain)) < 500  # the 47 KB photo was not embedded


def test_render_pdf_wraps_renderer_failures_in_runtime_error():
    from xhtml2pdf import pisa

    with mock.patch.object(pisa, "CreatePDF", side_effect=ValueError("bad table")):
        with pytest.raises(RuntimeError, match="bad table"):
            rt.render_pdf(["<p>x</p>"])
    with mock.patch.object(pisa, "CreatePDF", return_value=mock.Mock(err=2)):
        with pytest.raises(RuntimeError, match="2 error"):
            rt.render_pdf(["<p>x</p>"])


def test_unclosed_table_on_one_page_does_not_swallow_the_next_pages():
    pages = [
        rt.sanitize_html("<h1>Blatt 1</h1><table><tr><td>Name</td><td>Alter")[0],
        rt.sanitize_html("<h1>Blatt 2</h1><p>P2</p>")[0],
        rt.sanitize_html("<h1>Blatt 3</h1><p>P3")[0],
    ]
    doc = pdfium.PdfDocument(rt.render_pdf(pages))
    try:
        texts = [doc[i].get_textpage().get_text_bounded() for i in range(len(doc))]
    finally:
        doc.close()
    assert len(texts) == 3
    assert "Alter" in texts[0] and "P2" in texts[1] and "P3" in texts[2]


# ---------------------------------------------------------------------------
# Review follow-ups: sanitizer robustness
# ---------------------------------------------------------------------------
def test_sanitize_closes_open_tags_and_ignores_stray_end_tags():
    html, _ = rt.sanitize_html("<p>a<b>b</p></td><table><tr><td>x<td>y<tr><td>z")
    assert html == (
        "<p>a<b>b</b></p><table><tr><td>x</td><td>y</td></tr><tr><td>z</td></tr></table>"
    )


def test_self_closing_dropped_tags_do_not_hide_the_rest_of_the_page():
    html, figures = rt.sanitize_html("<p>vor</p><script/><svg/><iframe/><p>nach</p>")
    assert "nach" in html and html.count("[picture]") == 1 and figures == [rt.Figure(None)]
    html, _ = rt.sanitize_html("<p>a</p><svg><text>Logo</text></svg><p>b</p>")
    assert "Logo" not in html and "<p>b</p>" in html


def test_malformed_markup_is_reported_as_value_error():
    with pytest.raises(ValueError, match="malformed HTML"):
        rt.sanitize_html("<p>x</p><![foo[ bar")


def test_malformed_markup_moves_to_next_model(fake):
    fake(**{ROBOTICS: ok(reply("<p>x</p><![foo[ bar")), FLASH: ok(reply()), GEMMA: ok(reply())})
    assert rt.transcribe_page(b"jpeg", "k").model == FLASH


def test_symbols_missing_from_pdf_fonts_get_printable_fallbacks():
    html, _ = rt.sanitize_html("<p>☐ richtig □ falsch ○ ja ◯ nein ☑ ☒ GROẞ</p>")
    assert html == "<p>[   ] richtig [   ] falsch ( ) ja ( ) nein [✓] [✗] GROSS</p>"


def test_oversized_spans_are_dropped():
    html, _ = rt.sanitize_html('<table><tr><td colspan="999">a</td><td rowspan="²">b</td></tr></table>')
    assert "colspan" not in html and "rowspan" not in html


# ---------------------------------------------------------------------------
# Review follow-ups: parsing and comparison
# ---------------------------------------------------------------------------
def test_parse_reply_tolerates_raw_newlines_lists_and_braces_in_prose():
    raw = '{"handwriting": [], "html": "<p>a</p>\n<p>b\tc</p>"}'  # raw newline/tab inside a JSON string
    assert rt.parse_reply(raw)[0] == "<p>a</p>\n<p>b\tc</p>"
    assert rt.parse_reply("[" + reply() + "]")[0] == PAGE
    assert rt.parse_reply("Note {see below}: " + reply())[0] == PAGE


def test_comparable_ignores_spacing_and_blank_length_but_not_letters():
    same = rt._comparable("1-Das ist ...................... Gitarre .")
    assert same == rt._comparable("1-Das  ist … Gitarre.")
    assert rt._comparable("Junge") != rt._comparable("junge")


def test_compare_pairs_misread_line_with_its_counterpart_despite_an_extra_line():
    a = "<p>Titel</p><p>4- cool- süß- Junge- Interessant.</p><p>Ende</p>"
    b = "<p>Titel</p><p>Neue Zeile</p><p>4- cool- süß- unge- Interessant.</p><p>Ende</p>"
    assert rt.compare_readings(a, b) == [
        rt.LineDiff("", "Neue Zeile"),
        rt.LineDiff("4- cool- süß- Junge- Interessant.", "4- cool- süß- unge- Interessant."),
    ]


def test_compare_reports_line_only_in_second_reading():
    assert rt.compare_readings("<p>A</p>", "<p>A</p><p>B</p>") == [rt.LineDiff("", "B")]


# ---------------------------------------------------------------------------
# Review follow-ups: model chain
# ---------------------------------------------------------------------------
def test_cross_check_falls_through_to_gemma_when_flash_is_down(fake):
    f = fake(**{ROBOTICS: ok(reply()), FLASH: error(500, "boom"), GEMMA: ok(reply())})
    result = rt.transcribe_page(b"jpeg", "k")
    assert Counter(f.models_called) == {ROBOTICS: 1, FLASH: 3, GEMMA: 1}
    assert f.models_called[-1] == GEMMA  # Gemma only after Flash gave up
    assert result.verify_model == GEMMA


def test_daily_quota_hit_during_cross_check_is_remembered(fake):
    fake(**{
        ROBOTICS: ok(reply()),
        FLASH: quota_error("GenerateRequestsPerDayPerProjectPerModel-FreeTier"),
        GEMMA: ok(reply()),
    })
    result = rt.transcribe_page(b"jpeg", "k")
    assert result.exhausted == {FLASH} and result.verify_model == GEMMA


def test_retired_model_404_falls_back(fake):
    fake(**{ROBOTICS: error(404, "models/x is not found"), FLASH: ok(reply()), GEMMA: ok(reply())})
    result = rt.transcribe_page(b"jpeg", "k")
    assert result.model == FLASH and any("404" in n for n in result.notes)


def test_403_from_one_model_keeps_the_other_models_reading(fake):
    f = fake(**{ROBOTICS: error(403, "Permission denied"), FLASH: ok(reply()), GEMMA: ok(reply())})
    result = rt.transcribe_page(b"jpeg", "k")
    assert result.model == FLASH and result.verify_model is None
    assert any("key was rejected" in n for n in result.notes)
    assert GEMMA not in f.models_called  # no more models after a rejection


def test_403_on_the_cross_check_keeps_the_main_reading(fake):
    fake(**{ROBOTICS: ok(reply()), FLASH: error(403, "Permission denied"), GEMMA: ok(reply())})
    result = rt.transcribe_page(b"jpeg", "k")
    assert result.model == ROBOTICS and result.verify_model is None
    assert any("not double-checked" in n for n in result.notes)


def test_last_model_note_does_not_promise_another_model(fake):
    daily = quota_error("GenerateRequestsPerDayPerProjectPerModel-FreeTier")
    fake(**{GEMMA: daily})
    with pytest.raises(rt.RetypeError) as info:
        rt.transcribe_page(b"jpeg", "k", skip={ROBOTICS, FLASH})
    assert "today's free quota is used up." in str(info.value)
    assert "next model" not in str(info.value)


def test_daily_quota_detected_from_message_without_details(fake):
    fake(**{ROBOTICS: error(429, "Quota exceeded: requests per day"), FLASH: ok(reply()), GEMMA: ok(reply())})
    assert rt.transcribe_page(b"jpeg", "k").exhausted == {ROBOTICS}


# ---------------------------------------------------------------------------
# Review follow-ups: gemini_client
# ---------------------------------------------------------------------------
def test_connection_errors_are_retried_then_reported_without_status():
    with mock.patch.object(gemini_client.requests, "post", side_effect=requests.ConnectionError("down")) as post, \
            mock.patch.object(gemini_client.time, "sleep") as sleep:
        with pytest.raises(gemini_client.GeminiError) as info:
            gemini_client.call_gemini([], "AIzaKey", "m")
    assert post.call_count == 3 and [c.args[0] for c in sleep.call_args_list] == [2, 5]
    assert info.value.status is None and info.value.is_unavailable


def test_read_timeout_is_not_retried():
    with mock.patch.object(gemini_client.requests, "post", side_effect=requests.ReadTimeout("slow")) as post:
        with pytest.raises(gemini_client.GeminiError):
            gemini_client.call_gemini([], "AIzaKey", "m")
    assert post.call_count == 1


def test_network_failure_moves_to_next_model(fake):
    calls = []

    def post(url, headers, json, timeout):
        calls.append(url)
        if ROBOTICS in url:
            raise requests.ReadTimeout("stalled")
        return ok(reply())

    with mock.patch.object(gemini_client.requests, "post", side_effect=post):
        result = rt.transcribe_page(b"jpeg", "k")
    assert result.model == FLASH and len(calls) == 3


def test_api_key_is_cleaned_and_invalid_keys_never_sent():
    assert gemini_client.clean_api_key(" AIza_x-1\u200b\n") == "AIza_x-1"
    with mock.patch.object(gemini_client.requests, "post") as post:
        with pytest.raises(gemini_client.GeminiError) as info:
            gemini_client.call_gemini([], "AIza\u00e9x", "m")
    assert info.value.status == 401 and not post.called
    assert "\u00e9" not in str(info.value)


def test_api_key_is_redacted_from_network_errors():
    err = requests.ConnectionError("failed for header AIzaSecret123")
    with mock.patch.object(gemini_client.requests, "post", side_effect=err), \
            mock.patch.object(gemini_client.time, "sleep"):
        with pytest.raises(gemini_client.GeminiError) as info:
            gemini_client.call_gemini([], "AIzaSecret123", "m")
    assert "AIzaSecret123" not in str(info.value) and "***" in str(info.value)


# ---------------------------------------------------------------------------
# Pictures
# ---------------------------------------------------------------------------
def photo(boxes_dark=((200, 100, 500, 450),), size=(1300, 1000)) -> bytes:
    """A grey 'photographed' page with dark filled pictures at (y1, x1, y2, x2) pixels."""
    page = np.full((*size, 3), (190, 195, 200), np.uint8)
    for y1, x1, y2, x2 in boxes_dark:
        cv2.rectangle(page, (x1, y1), (x2, y2), (40, 40, 40), -1)
    return cv2.imencode(".jpg", page)[1].tobytes()


def test_parse_box_accepts_only_sane_boxes():
    assert rt.parse_box(" 10, 20 ,300,400 ") == (10, 20, 300, 400)
    for bad in ("", "1,2,3", "5,5,4,9", "1,2,3,4000", "a,b,c,d", "0,0,1000,1000", "-1,0,5,5"):
        assert rt.parse_box(bad) is None, bad


def test_sanitizer_records_pictures_and_handwriting_flag_without_copying_attributes():
    html, figures = rt.sanitize_html(
        '<p>Bild: <img data-box="1,2,300,400" data-handwriting="Yes" src="http://x.example/a.png">'
        '<img data-box="5,5,50,50" data-handwriting="no" data-fig="7" onerror="x()">'
        '<p data-fig="3" class="figure">[picture]</p>'
    )
    assert figures == [rt.Figure((1, 2, 300, 400), True), rt.Figure((5, 5, 50, 50), False)]
    # numbered placeholders come only from the sanitizer, the model's look-alike stays inert
    assert html.count('data-fig="0"') == 1 and html.count('data-fig="1"') == 1
    assert 'data-fig="3"' not in html and 'data-fig="7"' not in html
    assert "<p>Bild: </p><p class=\"figure\" data-fig=\"0\">" in html  # open <p> closed first
    assert "http" not in html and "onerror" not in html


def test_crop_picture_adds_margin_clamps_to_the_page_and_rejects_tiny_boxes():
    page = np.zeros((1000, 2000, 3), np.uint8)
    crop = rt.crop_picture(page, (100, 100, 300, 400))
    assert crop.shape[:2] == (212, 636)  # 200x600 px plus a 3% margin on each side
    assert rt.crop_picture(page, (900, 900, 1000, 1000)).shape[:2] == (103, 206)  # clamped
    assert rt.crop_picture(page, (0, 0, 10, 5)) is None


def test_whiten_background_turns_paper_white_and_keeps_dark_content():
    crop = np.full((100, 100, 3), (190, 195, 200), np.uint8)
    crop[30:70, 30:70] = (40, 40, 40)
    out = rt.whiten_background(crop)
    assert (out[0, 0] == 255).all() and (out[50, 50] < 80).all()


def test_embed_figures_replaces_usable_placeholders_with_data_images():
    html, figures = rt.sanitize_html(
        '<p>a</p><img data-box="154,100,385,450"><img data-box="bad"><p>b</p>'
    )
    out = rt.embed_figures(html, figures, photo())
    assert [f.embedded for f in figures] == [True, False]
    assert out.count('<img src="data:image/jpeg;base64,') == 1
    assert out.count("[picture]") == 1 and "<p>a</p>" in out and "<p>b</p>" in out
    assert re.search(r'style="width: \d+\.\dcm"', out)
    assert out.index("data:image") < out.index("[picture]")  # the good box got the picture


def test_embed_figures_leaves_html_alone_when_the_photo_cannot_be_decoded():
    html, figures = rt.sanitize_html('<img data-box="154,100,385,450">')
    assert rt.embed_figures(html, figures, b"not a jpeg") == html
    assert not figures[0].embedded


def test_picture_width_follows_the_photo_and_keeps_tall_pictures_on_the_page():
    wide = rt.picture_tag(np.zeros((100, 400, 3), np.uint8), (0, 0, 100, 800))
    assert 'width: 15.0cm' in wide  # 80% of the photo width x 17 cm x 1.1
    tall = rt.picture_tag(np.zeros((900, 100, 3), np.uint8), (0, 0, 900, 500))
    assert 'width: 2.0cm' in tall  # 18 cm high at most


def test_transcribe_embeds_pictures_after_the_text_cross_check(fake):
    page_html = '<p>Was ist das?</p><img data-box="154,100,385,450" data-handwriting="yes">'
    other_html = '<p>Was ist das?</p>'  # the second reader may not report the picture at all
    fake(**{ROBOTICS: ok(reply(page_html)), FLASH: ok(reply(other_html))})
    result = rt.transcribe_page(photo(), "k")
    assert result.flagged == []  # pictures are cropped, not read: no false disagreement
    assert result.figures == [rt.Figure((154, 100, 385, 450), True, True)]
    assert "data:image/jpeg;base64," in result.html and "[picture]" not in result.html


def test_rendered_pdf_contains_the_picture_and_still_blocks_other_sources():
    from pypdfium2 import raw as pdfium_c

    html, figures = rt.sanitize_html('<p>x</p><img data-box="154,100,385,450">')
    page_html = rt.embed_figures(html, figures, photo())
    remote = '<img src="http://example.com/a.png">'
    with mock.patch("socket.create_connection") as connect, \
            mock.patch("socket.getaddrinfo") as resolve:
        pdf = rt.render_pdf([page_html + remote])
    assert not connect.called and not resolve.called
    doc = pdfium.PdfDocument(pdf)
    try:
        images = [o for o in doc[0].get_objects() if o.type == pdfium_c.FPDF_PAGEOBJ_IMAGE]
    finally:
        doc.close()
    assert len(images) == 1



def image_sizes_cm(pdf: bytes) -> list:
    from pypdfium2 import raw as pdfium_c

    doc = pdfium.PdfDocument(pdf)
    try:
        sizes = []
        for i in range(len(doc)):
            for o in doc[i].get_objects():
                if o.type == pdfium_c.FPDF_PAGEOBJ_IMAGE:
                    left, bottom, right, top = o.get_pos()
                    sizes.append(((right - left) / 72 * 2.54, (top - bottom) / 72 * 2.54))
        return sizes
    finally:
        doc.close()


def test_picture_in_a_table_cell_keeps_its_size():
    html, figures = rt.sanitize_html(
        '<table><tr><td>Was ist das?</td><td><img data-box="154,100,385,450"></td></tr></table>'
    )
    assert '<td class="pic" data-cell="0">' in html and figures[0].cell == 0
    out = rt.embed_figures(html, figures, photo())
    assert re.search(r'<td class="pic" style="height: \d+\.\dcm">', out) and "data-cell" not in out
    [(width, height)] = image_sizes_cm(rt.render_pdf([out]))
    assert width > 4 and height > 3  # not squeezed into the 34 pt row


def test_two_pictures_in_one_cell_share_it_and_both_fit():
    html, figures = rt.sanitize_html(
        '<table><tr><td><img data-box="0,0,150,200"><img data-box="200,0,350,200"></td>'
        '<td><img data-box="400,0,550,200"></td></tr></table>'
    )
    assert [f.cell for f in figures] == [0, 0, 1] and html.count("data-cell") == 2
    sizes = image_sizes_cm(rt.render_pdf([rt.embed_figures(html, figures, photo())]))
    assert len(sizes) == 3 and all(w > 3 for w, _ in sizes)


def test_picture_cell_that_is_not_last_in_its_row_keeps_its_size():
    # xhtml2pdf takes the row height from the last cell, so every cell of the row is sized.
    html, figures = rt.sanitize_html(
        '<table><tr><td><img data-box="154,100,385,450"></td><td>Was ist das?</td></tr>'
        '<tr><td>a</td><td>b</td></tr></table>'
    )
    out = rt.embed_figures(html, figures, photo())
    first_row, second_row = out.split("</tr>")[:2]
    assert first_row.count('style="height:') == 2 and "style" not in second_row
    [(width, height)] = image_sizes_cm(rt.render_pdf([out]))
    assert width > 4 and height > 3


def test_nested_table_in_a_picture_row_is_left_alone():
    html, figures = rt.sanitize_html(
        '<table><tr><td><img data-box="154,100,385,450"></td>'
        '<td><table><tr><td>x</td></tr></table></td></tr></table>'
    )
    out = rt.embed_figures(html, figures, photo())
    assert out.count('style="height:') == 2  # the two outer cells, not the nested one
    assert "<table><tr><td>x</td></tr></table>" in out


def test_picture_cell_without_a_row_gets_its_own_height():
    html, figures = rt.sanitize_html('<table><td><img data-box="154,100,385,450"></td></table>')
    assert figures[0].cell == 0 and figures[0].row is None
    out = rt.embed_figures(html, figures, photo())
    assert re.search(r'<td class="pic" style="height: \d+\.\dcm">', out)


def test_cell_marks_are_removed_when_no_picture_is_embedded():
    html, figures = rt.sanitize_html('<table><tr><td><img data-box="bad"></td></tr></table>')
    assert "data-cell" not in rt.embed_figures(html, figures, photo())
    assert "data-cell" not in rt.embed_figures(html, figures, b"not a jpeg")


def test_model_cannot_set_a_cell_mark():
    html, _ = rt.sanitize_html('<table><tr><td data-cell="0" style="height: 99cm">a</td></tr></table>')
    assert html == "<table><tr><td>a</td></tr></table>"


def test_model_cannot_set_the_picture_cell_class_itself():
    html, _ = rt.sanitize_html('<table><tr><td class="pic">a</td></tr></table>')
    assert html == "<table><tr><td>a</td></tr></table>"


def test_inline_picture_reopens_the_paragraph_and_its_formatting():
    html, _ = rt.sanitize_html('<p><b>Bild: <img data-box="1,2,300,400"> Ende</b> gut</p>')
    assert html == (
        '<p><b>Bild: </b></p><p class="figure" data-fig="0">[picture]</p><p><b> Ende</b> gut</p>'
    )
    assert rt.text_lines(html) == ["Bild:", "[picture]", "Ende gut"]


def test_text_outside_paragraphs_is_not_glued_to_the_next_line():
    assert rt.text_lines("<p>a</p>bare text<p>c</p>") == ["a", "bare text", "c"]


def test_picture_wrappers_produce_a_single_figure():
    html, figures = rt.sanitize_html('<picture><img data-box="1,2,300,400"></picture><canvas></canvas>')
    assert figures == [rt.Figure((1, 2, 300, 400))] and html.count("[picture]") == 1


@pytest.mark.parametrize("flag, expected", [
    ("yes", True), (" Ja ", True), ("TRUE", True), ("no", False), ("NEIN", False), ("0", False),
    (None, None), ("", None), ("yes|no", None), ("maybe", None),
])
def test_handwriting_flag_is_only_clean_when_the_model_says_so(flag, expected):
    attr = "" if flag is None else f' data-handwriting="{flag}"'
    _, [figure] = rt.sanitize_html(f'<img data-box="1,2,300,400"{attr}>')
    assert figure.has_handwriting is expected


def test_whitening_uses_the_page_paper_when_the_box_cut_into_the_picture():
    rng = np.random.default_rng(0)
    crop = rng.integers(30, 110, (120, 160, 3)).astype(np.uint8)  # all picture, no paper border
    page_paper = np.array([190.0, 195.0, 200.0])
    kept = rt.whiten_background(crop, page_paper)
    washed = rt.whiten_background(crop)
    assert kept.mean() < 120 < washed.mean()


def test_whitening_follows_local_paper_when_the_border_is_paper():
    crop = np.full((100, 100, 3), (150, 155, 160), np.uint8)  # paper in a shadow
    crop[30:70, 30:70] = (40, 40, 40)
    out = rt.whiten_background(crop, np.array([190.0, 195.0, 200.0]))
    assert (out[0, 0] == 255).all() and (out[50, 50] < 80).all()


def test_picture_count_is_capped_and_reported(fake):
    boxes = "".join(f'<img data-box="{10 + 60 * i},10,{60 + 60 * i},60">' for i in range(14))
    fake(**{ROBOTICS: ok(reply("<p>x</p>" + boxes))})
    result = rt.transcribe_page(photo(), "k", verify=False)
    assert sum(f.embedded for f in result.figures) == rt.MAX_PICTURES_PER_PAGE
    assert result.html.count("[picture]") == 2
    assert any("only the first 12" in n for n in result.notes)


def test_total_picture_area_is_capped():
    html, figures = rt.sanitize_html(
        '<img data-box="0,0,800,800"><img data-box="100,100,900,900"><img data-box="5,5,50,50">'
    )
    rt.embed_figures(html, figures, photo())
    assert [f.embedded for f in figures] == [True, False, True]  # 64% + 64% > 100% of the photo


def test_crops_are_scaled_down_to_print_resolution():
    tag = rt.picture_tag(np.zeros((1500, 3000, 3), np.uint8), (0, 0, 500, 1000))
    data = re.search(r"base64,([^\"]+)", tag).group(1)
    import base64

    img = cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[1] == int(17.0 / 2.54 * 200)  # 17 cm at 200 dpi, not 3000 px


def test_two_pictures_each_get_their_own_width():
    html, figures = rt.sanitize_html('<img data-box="0,0,200,300"><img data-box="300,0,500,700">')
    out = rt.embed_figures(html, figures, photo())
    widths = [float(w) for w in re.findall(r"width: (\d+\.\d)cm", out)]
    assert widths == [5.6, 13.1]  # 30% and 70% of the photo width x 17 cm x 1.1, in order


def test_bad_box_before_good_box_keeps_the_order():
    html, figures = rt.sanitize_html('<img data-box="bad"><img data-box="154,100,385,450">')
    out = rt.embed_figures(html, figures, photo())
    assert out.index("[picture]") < out.index("data:image")


def test_pictures_are_embedded_without_the_cross_check(fake):
    f = fake(**{ROBOTICS: ok(reply('<p>x</p><img data-box="154,100,385,450">'))})
    result = rt.transcribe_page(photo(), "k", verify=False)
    assert f.models_called == [ROBOTICS]
    assert result.figures[0].embedded and "data:image/jpeg" in result.html


def test_merge_pdfs_joins_pages_in_order():
    merged = rt.merge_pdfs([rt.render_pdf(["<p>Seite eins</p>"]), rt.render_pdf(["<p>Seite zwei</p>"])])
    doc = pdfium.PdfDocument(merged)
    try:
        texts = [doc[i].get_textpage().get_text_bounded() for i in range(len(doc))]
    finally:
        doc.close()
    assert len(texts) == 2 and "eins" in texts[0] and "zwei" in texts[1]


def test_empty_wrappers_around_a_picture_are_removed():
    html, _ = rt.sanitize_html('<p>a</p><p><img data-box="1,2,300,400"></p><p><b> </b></p><p>b</p>')
    assert html == '<p>a</p><p class="figure" data-fig="0">[picture]</p><p>b</p>'


def test_page_that_spills_over_is_rendered_compact_on_one_sheet():
    long_page = "".join(f"<p>{i}-Das ist ........ Wort {i} .</p>" for i in range(30))
    assert rt.page_count(rt.render_pdf([long_page])) == 2
    assert rt.page_count(rt.render_page(long_page + '<p class="num">5</p>')) == 1


def test_page_that_fits_keeps_the_normal_spacing():
    short_page = "<h1>Grammatik</h1><p>1-Das ist ........ Gitarre .</p>"
    with mock.patch.object(rt, "render_pdf", wraps=rt.render_pdf) as render:
        assert rt.page_count(rt.render_page(short_page)) == 1
    assert [c.kwargs.get("compact", False) for c in render.call_args_list] == [False]


def test_nested_table_rows_stay_inside_their_own_table():
    html, _ = rt.sanitize_html(
        "<table><tr><td>a<table><tr><td>x</td></tr><tr><td>y</td></tr></table></td>"
        "<td>b</td></tr><tr><td>c</td></tr></table>"
    )
    assert html == (
        "<table><tr><td>a<table><tr><td>x</td></tr><tr><td>y</td></tr></table></td>"
        "<td>b</td></tr><tr><td>c</td></tr></table>"
    )
    # a new row still ends the open row of the same table
    assert rt.sanitize_html("<table><tr><td>a<tr><td>b</table>")[0] == (
        "<table><tr><td>a</td></tr><tr><td>b</td></tr></table>"
    )



# ---------------------------------------------------------------------------
# Parallel reads, progress and logging
# ---------------------------------------------------------------------------
def test_reading_and_cross_check_run_at_the_same_time(fake):
    both_waiting = threading.Barrier(2, timeout=5)  # breaks (and fails the test) if run one by one

    def post(url, headers, json, timeout):
        both_waiting.wait()
        return ok(reply())

    with mock.patch.object(gemini_client.requests, "post", side_effect=post):
        result = rt.transcribe_page(b"jpeg", "k")
    assert (result.model, result.verify_model) == (ROBOTICS, FLASH)


def test_progress_messages_follow_each_model(fake):
    fake(**{ROBOTICS: [error(503, "busy"), ok(reply())], FLASH: ok(reply())})
    messages = []
    rt.transcribe_page(b"jpeg", "k", on_progress=messages.append)
    assert f"Reading with {ROBOTICS}..." in messages and f"Reading with {FLASH}..." in messages
    assert f"{ROBOTICS}: busy (HTTP 503), retrying in 2 s" in messages
    assert any(m.startswith(f"{ROBOTICS} read the page in ") for m in messages)
    assert any(m.startswith(f"{FLASH} read the page in ") for m in messages)


def test_progress_reports_failures_and_pictures(fake):
    daily = quota_error("GenerateRequestsPerDayPerProjectPerModel-FreeTier")
    fake(**{ROBOTICS: daily, FLASH: ok(reply('<p>x</p><img data-box="154,100,385,450">')),
            GEMMA: ok(reply())})
    messages = []
    rt.transcribe_page(photo(), "k", on_progress=messages.append)
    assert any(m.startswith(f"{ROBOTICS}: today's free quota is used up") for m in messages)
    assert "Placing the pictures..." in messages


@pytest.fixture
def app_logs(caplog):
    """Captures the app's log lines even when app.py turned off propagation."""
    logger = logging.getLogger("worksheet_cleaner")
    logger.addHandler(caplog.handler)
    old_level = logger.level
    logger.setLevel(logging.INFO)
    yield caplog
    logger.removeHandler(caplog.handler)
    logger.setLevel(old_level)


def test_every_call_is_logged_with_timing_and_tokens_but_never_the_key(fake, app_logs):
    caplog = app_logs
    resp = ok(reply())
    resp.json.return_value["usageMetadata"] = {
        "promptTokenCount": 1265, "candidatesTokenCount": 420, "thoughtsTokenCount": 7,
    }
    fake(**{ROBOTICS: [error(503, "busy"), resp], FLASH: resp})
    with caplog.at_level(logging.INFO, logger="worksheet_cleaner"):
        rt.transcribe_page(b"jpeg", "AIzaSecretKey123")
    text = caplog.text
    assert f"{ROBOTICS} attempt 1: HTTP 503 (busy)" in text
    assert re.search(rf"{re.escape(ROBOTICS)}: HTTP 200 in \d+\.\d s, tokens in=1265 out=420 thinking=7", text)
    summary = re.search(r"page read in \d+\.\d s: (.*); (\d+) line\(s\) flagged", text)
    assert summary and ROBOTICS in summary.group(1) and FLASH in summary.group(1)
    assert "AIzaSecretKey123" not in text


def test_failed_call_is_logged(fake, app_logs):
    caplog = app_logs
    fake(**{ROBOTICS: error(404, "models/x is not found"), FLASH: ok(reply()), GEMMA: ok(reply())})
    with caplog.at_level(logging.INFO, logger="worksheet_cleaner"):
        rt.transcribe_page(b"jpeg", "k")
    assert f"{ROBOTICS}: HTTP 404 after" in caplog.text



def test_a_quick_failure_is_replaced_without_waiting_for_the_other_read():
    gemma_started = threading.Event()

    def post(url, headers, json, timeout):
        if ROBOTICS in url:
            return quota_error("GenerateRequestsPerDayPerProjectPerModel-FreeTier")
        if FLASH in url:  # the slow read: finishes only once Gemma has started
            assert gemma_started.wait(5), "Gemma waited for Flash"
            return ok(reply())
        gemma_started.set()
        return ok(reply())

    with mock.patch.object(gemini_client.requests, "post", side_effect=post):
        result = rt.transcribe_page(b"jpeg", "k")
    assert (result.model, result.verify_model) == (FLASH, GEMMA)


def test_best_model_stays_the_main_reading_whatever_finishes_first():
    def post(url, headers, json, timeout):
        if ROBOTICS in url:
            import time
            time.sleep(0.3)  # the best model answers last
        return ok(reply())

    with mock.patch.object(gemini_client.requests, "post", side_effect=post):
        result = rt.transcribe_page(b"jpeg", "k")
    assert (result.model, result.verify_model) == (ROBOTICS, FLASH)


def test_cancel_stops_new_calls_and_keeps_the_quota_knowledge(fake):
    cancelled = threading.Event()
    both_in_flight = threading.Barrier(2, timeout=5)
    calls = []

    def post(url, headers, json, timeout):
        model = url.split("/models/")[1].split(":")[0]
        calls.append(model)
        both_in_flight.wait()
        cancelled.set()  # the user re-runs the app while both calls are in flight
        return quota_error("GenerateRequestsPerDayPerProjectPerModel-FreeTier")

    with mock.patch.object(gemini_client.requests, "post", side_effect=post):
        with pytest.raises(rt.RetypeError, match="not finished") as info:
            rt.transcribe_page(b"jpeg", "k", cancelled=cancelled)
    assert GEMMA not in calls
    assert info.value.exhausted == {ROBOTICS, FLASH}


def test_failed_model_count_ignores_other_notes(fake, app_logs):
    boxes = "".join(f'<img data-box="{10 + 60 * i},10,{60 + 60 * i},60">' for i in range(14))
    fake(**{ROBOTICS: ok(reply("<p>x</p>" + boxes)), FLASH: ok(reply("<p>x</p>"))})
    rt.transcribe_page(photo(), "k")
    assert "0 model(s) failed" in app_logs.text


def test_dropped_models_are_logged_with_their_reason(fake, app_logs):
    fake(**{ROBOTICS: quota_error("GenerateRequestsPerDayPerProjectPerModel-FreeTier"),
            FLASH: quota_error("GenerateRequestsPerMinutePerProjectPerModel-FreeTier"),
            GEMMA: ok(reply())})
    rt.transcribe_page(b"jpeg", "k")
    text = app_logs.text
    assert f"{ROBOTICS}: HTTP 429 (daily limit" in text and f"{FLASH}: HTTP 429 (per-minute limit" in text
    assert f"{ROBOTICS} dropped after" in text and "today's free quota is used up" in text
    assert re.search(r"2 model\(s\) failed \(", text)


def test_api_key_echoed_in_googles_error_is_redacted_everywhere(fake, app_logs):
    key_value = "AIzaSyD-ThisIsASecretKeyValue1234567"
    echo = error(400, f"Invalid request for key {key_value}")
    fake(**{ROBOTICS: echo, FLASH: echo, GEMMA: echo})
    with pytest.raises(rt.RetypeError) as info:
        rt.transcribe_page(b"jpeg", key_value)
    assert key_value not in str(info.value) and key_value not in app_logs.text


# ---------------------------------------------------------------------------
# Waiting limits
# ---------------------------------------------------------------------------
def _slow_for(slow_models, release):
    """A post() that answers at once, except for `slow_models`, which wait for `release`."""

    def post(url, headers, json, timeout):
        model = url.split("/models/")[1].split(":")[0]
        if model in slow_models:
            release.wait(10)
        return ok(reply())

    return post


def test_slow_cross_check_is_dropped_and_the_page_keeps_its_reading():
    release = threading.Event()
    with mock.patch.object(gemini_client.requests, "post", side_effect=_slow_for({FLASH}, release)):
        started = rt.time.monotonic()
        result = rt.transcribe_page(b"jpeg", "k", check_wait=0.2, time_limit=5)
        waited = rt.time.monotonic() - started
    release.set()
    assert result.model == ROBOTICS and result.verify_model is None
    assert waited < 3
    assert any("too slow to double-check" in note for note in result.notes)


def test_page_gives_up_when_no_model_answers_in_time():
    release = threading.Event()
    slow = set(rt.RETYPE_CHAIN)
    with mock.patch.object(gemini_client.requests, "post", side_effect=_slow_for(slow, release)):
        with pytest.raises(rt.RetypeError, match="within 0 s"):
            rt.transcribe_page(b"jpeg", "k", time_limit=0.3)
    release.set()


def test_each_model_call_has_a_short_timeout(fake):
    f = fake(**{ROBOTICS: ok(reply())})
    rt.transcribe_page(b"jpeg", "k", verify=False)
    assert f.models_called == [ROBOTICS]
    assert gemini_client.requests.post.call_args.kwargs["timeout"] == rt.READ_TIMEOUT
