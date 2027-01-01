"""App-level tests for the Re-typeset engine, run with Streamlit's AppTest (no API calls)."""

import os
import sys
import threading

import pytest
from streamlit.testing.v1 import AppTest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run(script, **kwargs):
    at = AppTest.from_function(script, kwargs={"repo": REPO, **kwargs}, default_timeout=60)
    return at.run()


def _flagged_page(repo):
    import os
    import sys
    from unittest import mock

    sys.path.insert(0, repo)
    import app
    import retypeset as rt

    photo = open(os.path.join(repo, "table_crop.png"), "rb").read()
    result = rt.RetypeResult(
        html="<p>4- cool- süß- Junge- Interessant.</p>",
        model=rt.RETYPE_CHAIN[0],
        verify_model=rt.RETYPE_CHAIN[1],
        flagged=[rt.LineDiff("junge `x` ![img](http://e.example/a.png)", "Junge")],
        figures=[
            rt.Figure((1, 2, 3, 4), has_handwriting=True, embedded=True),   # 1: marked
            rt.Figure(None),                                                 # 2: not located
            rt.Figure((5, 5, 50, 50), has_handwriting=None, embedded=True),  # 3: unsure
            rt.Figure((5, 5, 50, 50), has_handwriting=True, embedded=False), # 4: boxed, not copied
            rt.Figure((5, 5, 50, 50), has_handwriting=False, embedded=True), # 5: clean
        ],
        notes=["a note"],
        exhausted={rt.RETYPE_CHAIN[0]},
    )
    with mock.patch.object(rt, "transcribe_page", return_value=result):
        pdf = app.retype_one_page(1, "p.png", photo, "AIzaKeyOne", True, True)
    import streamlit as st

    st.text("RETURNED PDF " + str(pdf.startswith(b"%PDF")))
    st.text("SKIP " + ",".join(sorted(app.exhausted_models("AIzaKeyOne"))))
    st.text("OTHER KEY " + ",".join(sorted(app.exhausted_models("AIzaKeyTwo"))))


def test_flagged_lines_are_shown_verbatim_with_warnings():
    at = _run(_flagged_page)
    assert not at.exception
    warnings = [w.value for w in at.warning]
    assert any("disagree on 1 line" in w for w in warnings)
    assert any("picture(s) 1 have the student's marks" in w for w in warnings)
    assert any("check picture(s) 3 for the student's marks" in w for w in warnings)
    assert any("2 picture(s) could not be located" in w for w in warnings)
    assert any("3 picture(s) copied" in i.value for i in at.info)
    table = at.dataframe[0].value
    assert list(table["In the PDF"]) == ["junge `x` ![img](http://e.example/a.png)"]
    texts = [t.value for t in at.text]
    assert "RETURNED PDF True" in texts
    # quota bookkeeping belongs to the key that used it up
    assert any(t.startswith("SKIP gemini-robotics-er-2-preview") for t in texts)
    assert "OTHER KEY" in texts  # a different key starts with every model available


def _unrenderable_page(repo):
    import os
    import sys
    from unittest import mock

    sys.path.insert(0, repo)
    import app
    import retypeset as rt

    photo = open(os.path.join(repo, "table_crop.png"), "rb").read()
    result = rt.RetypeResult(html="<p>x</p>", model=rt.RETYPE_CHAIN[0])
    with mock.patch.object(rt, "transcribe_page", return_value=result), \
            mock.patch.object(rt, "render_pdf", side_effect=RuntimeError("layout failed")):
        pdf = app.retype_one_page(2, "q.png", photo, "AIzaKey", True, True)
    import streamlit as st

    st.text("RETURNED [" + pdf.decode() + "]")


def test_page_that_cannot_be_laid_out_is_left_out_with_an_error():
    at = _run(_unrenderable_page)
    assert not at.exception
    assert any("left out" in e.value for e in at.error)
    assert "RETURNED []" in [t.value for t in at.text]


def _unchecked_page(repo):
    import os
    import sys
    from unittest import mock

    sys.path.insert(0, repo)
    import app
    import retypeset as rt

    photo = open(os.path.join(repo, "table_crop.png"), "rb").read()
    result = rt.RetypeResult(html="<p>x</p>", model=rt.RETYPE_CHAIN[2])  # nobody checked it
    with mock.patch.object(rt, "transcribe_page", return_value=result):
        app.retype_one_page(3, "r.png", photo, "AIzaKey", True, False)
        app.retype_one_page(4, "s.png", photo, "AIzaKey", False, False)  # check switched off


def test_page_read_by_one_model_only_gets_a_warning_when_checking_was_asked_for():
    at = _run(_unchecked_page)
    assert not at.exception
    warnings = [w.value for w in at.warning]
    assert any(w.startswith("Page 3 (r.png): the text was read by one model only") for w in warnings)
    assert not any(w.startswith("Page 4") for w in warnings)


def _live_status_page(repo):
    import os
    import sys
    import time
    from unittest import mock

    sys.path.insert(0, repo)
    import app
    import retypeset as rt

    photo = open(os.path.join(repo, "table_crop.png"), "rb").read()
    result = rt.RetypeResult(html="<p>x</p>", model=rt.RETYPE_CHAIN[0], verify_model=rt.RETYPE_CHAIN[1])

    def slow_reading(page_bytes, api_key, verify, skip, on_progress, **other_options):
        on_progress("Reading with model-a...")
        time.sleep(0.8)
        on_progress("model-a read the page in 0.8 s")
        return result

    def failing_reading(page_bytes, api_key, verify, skip, on_progress, **other_options):
        on_progress("Reading with model-a...")
        raise rt.RetypeError("No model could read the page. model-a: failed.")

    with mock.patch.object(rt, "transcribe_page", side_effect=slow_reading):
        app.retype_one_page(1, "p.png", photo, "AIzaKey", True, False)
    with mock.patch.object(rt, "transcribe_page", side_effect=failing_reading):
        app.retype_one_page(2, "q.png", photo, "AIzaKey", True, False)


def test_reading_progress_and_timings_are_shown_live():
    at = _run(_live_status_page)
    assert not at.exception
    lines = [t.value for t in at.text]
    assert any(line.endswith("Reading with model-a...") for line in lines)
    assert any(line.endswith("model-a read the page in 0.8 s") for line in lines)
    assert any("Laid out in" in line for line in lines)
    assert any(e.value.startswith("Page 2 (q.png): No model could read the page") for e in at.error)
    states = [(s.label.split(":")[0], s.state) for s in at.get("status")]
    assert states == [("Page 1", "complete"), ("Page 2", "error")]
    labels = [s.label for s in at.get("status")]
    assert "done in" in labels[0] and "failed after" in labels[1]


def test_retypeset_is_the_default_engine_and_all_engines_load():
    at = AppTest.from_file(os.path.join(REPO, "app.py"), default_timeout=60).run()
    assert not at.exception
    engine = at.sidebar.radio[0]
    assert engine.value.startswith("📄 Re-typeset")
    for option in engine.options:
        at.sidebar.radio[0].set_value(option).run()
        assert not at.exception, option



# ---------------------------------------------------------------------------
# run_with_live_status / remember_quota without a Streamlit run
# ---------------------------------------------------------------------------
class FakeStatus:
    """Collects what run_with_live_status shows; tells the test when a line arrived."""

    def __init__(self):
        self.lines, self.labels = [], []
        self.saw_first_step = threading.Event()

    def text(self, line):
        self.lines.append(line)
        if line.endswith("step one"):
            self.saw_first_step.set()

    def update(self, label=None, state=None):
        self.labels.append(label)


def _import_app():
    sys.path.insert(0, REPO)
    import app  # noqa: E402

    return app


def test_progress_is_shown_while_the_work_is_still_running():
    app = _import_app()
    status = FakeStatus()

    def work(report, cancelled):
        report("step one")
        # finishes only after the script thread has shown "step one": proves it is live
        assert status.saw_first_step.wait(5), "progress was not shown while working"
        report("step two")
        return "done"

    assert app.run_with_live_status(status, "Page 1: reading", work) == "done"
    assert [line.split(" s  ", 1)[1] for line in status.lines] == ["step one", "step two"]
    assert all(label.startswith("Page 1: reading (") for label in status.labels)


def test_interrupted_page_is_cancelled_and_still_records_used_up_quota():
    app = _import_app()
    import retypeset as rt

    class Interrupted(Exception):
        pass

    class InterruptingStatus(FakeStatus):
        def update(self, label=None, state=None):
            raise Interrupted()  # what Streamlit does on Stop / rerun

    finished = threading.Event()
    memory = {"gemini": set()}

    def work(report, cancelled):
        assert cancelled.wait(5), "the work was not told to stop"
        finished.set()
        raise rt.RetypeError("abandoned", {"model-a"})

    with pytest.raises(Interrupted):
        app.run_with_live_status(InterruptingStatus(), "Page 1", work,
                                 on_done=lambda f: app.remember_quota(f, memory))
    assert finished.wait(5) and _wait_until(lambda: memory["gemini"] == {"model-a"})


def _wait_until(condition, seconds=5.0):
    import time

    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.02)
    return False


def test_remember_quota_reads_results_and_page_errors():
    from concurrent.futures import Future

    app = _import_app()
    import retypeset as rt

    memory = {"gemini": set(), "groq": set(), "cloudflare": set()}
    ok = Future()
    ok.set_result(rt.RetypeResult(html="", model="m", exhausted={"model-a", "groq/q"}))
    failed = Future()
    failed.set_exception(rt.RetypeError("no", {"model-b"}))
    crashed = Future()
    crashed.set_exception(ValueError("unrelated"))
    for future in (ok, failed, crashed):
        app.remember_quota(future, memory)
    # each model is remembered under its own provider
    assert memory == {"gemini": {"model-a", "model-b"}, "groq": {"groq/q"}, "cloudflare": set()}


def test_each_providers_quota_day_follows_its_own_reset_time():
    from datetime import datetime, timezone

    app = _import_app()
    evening_in_california = datetime(2026, 11, 28, 5, 0, tzinfo=timezone.utc)
    assert app.quota_day("gemini", evening_in_california) == "2026-11-27"  # Pacific time
    assert app.quota_day("cloudflare", evening_in_california) == "2026-11-28"  # UTC
    assert app.quota_day("groq", evening_in_california) == "2026-11-28"


# ---------------------------------------------------------------------------
# Keys of the extra providers
# ---------------------------------------------------------------------------
def _quota_memory_page(repo):
    import sys

    sys.path.insert(0, repo)
    import app
    import streamlit as st

    keys = {"cloudflare_account": "a" * 32, "cloudflare_token": "t1", "groq": "gsk_one"}
    memory = app.quota_memory("AIzaOne", keys)
    memory["gemini"].add("gemini-x")
    memory["cloudflare"].add("cloudflare/cf-y")
    memory["groq"].add("groq/q-z")

    def show(label, api_key, other_keys):
        st.text(label + " " + ",".join(sorted(app.exhausted_models(api_key, other_keys))))

    show("SAME KEYS", "AIzaOne", keys)
    show("NEW GEMINI KEY", "AIzaTwo", keys)
    show("NEW GROQ KEY", "AIzaOne", {**keys, "groq": "gsk_two"})
    show("NEW CLOUDFLARE ACCOUNT", "AIzaOne", {**keys, "cloudflare_account": "b" * 32})


def test_used_up_quota_is_remembered_per_provider_and_its_own_keys():
    at = _run(_quota_memory_page)
    assert not at.exception
    texts = [t.value for t in at.text]
    assert texts == [
        "SAME KEYS cloudflare/cf-y,gemini-x,groq/q-z",
        "NEW GEMINI KEY cloudflare/cf-y,groq/q-z",  # only Gemini's models start afresh
        "NEW GROQ KEY cloudflare/cf-y,gemini-x",
        "NEW CLOUDFLARE ACCOUNT gemini-x,groq/q-z",
    ]


SERVER_KEYS = {"CLOUDFLARE_ACCOUNT_ID": "a" * 32, "CLOUDFLARE_API_TOKEN": "server_token",
               "GROQ_API_KEY": "gsk_server"}


def _extra_keys_page(repo, server):
    import json
    import os
    import sys
    from unittest import mock

    sys.path.insert(0, repo)
    import app
    import streamlit as st

    names = ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN", "GROQ_API_KEY")
    with mock.patch.dict(os.environ, {n: server.get(n, "") for n in names}):
        keys = app.extra_provider_keys()
    st.text(json.dumps(keys, sort_keys=True))


def _keys_shown(at):
    import json

    return json.loads(at.text[0].value)


def test_configured_cloudflare_pair_is_used_whole_never_mixed_with_a_typed_value():
    at = _run(_extra_keys_page, server=SERVER_KEYS)
    assert not at.exception and not at.warning
    assert _keys_shown(at) == {"cloudflare_account": "a" * 32, "cloudflare_token": "server_token",
                               "groq": "gsk_server"}

    at.text_input(key="extra_key_cloudflare_token").input("typed_token").run()
    assert _keys_shown(at) == {"cloudflare_account": "", "cloudflare_token": "typed_token",
                               "groq": "gsk_server"}
    warning = at.warning[0].value
    assert "Cloudflare needs both" in warning and "replaces all of the app's" in warning

    at.text_input(key="extra_key_cloudflare_account").input("b" * 32).run()
    assert _keys_shown(at)["cloudflare_account"] == "b" * 32 and not at.warning


def test_half_a_cloudflare_pair_is_pointed_out():
    at = _run(_extra_keys_page, server={})
    assert _keys_shown(at) == {"cloudflare_account": "", "cloudflare_token": "", "groq": ""}
    at.text_input(key="extra_key_cloudflare_account").input("a" * 32).run()
    warning = at.warning[0].value
    assert "Cloudflare needs both" in warning and "replaces" not in warning


def test_time_left_uses_the_pages_done_so_far():
    app = _import_app()
    # before any page is timed, the engine's first guess is used
    assert app.time_left([], pages_after=2, elapsed=0, first_guess=10) == 30
    # then the median page time, and the current page counts down to at least 5 s
    assert app.time_left([4, 8, 30], pages_after=1, elapsed=2, first_guess=10) == 6 + 8
    assert app.time_left([8], pages_after=0, elapsed=20, first_guess=10) == 5
    assert app.format_left(12) == "about 10 s"
    assert app.format_left(2) == "about 5 s"
    assert app.format_left(130) == "about 2 min"


def test_page_timer_says_when_a_late_page_will_be_given_up():
    app = _import_app()
    assert app.page_timer(6, expected=10, limit=90) == "6 s of about 10 s"
    assert app.page_timer(20, expected=10, limit=90) == "20 s, slower than usual; gives up by 90 s"
    assert app.page_timer(3, expected=None, limit=None) == "3 s"
