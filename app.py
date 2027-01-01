"""
Streamlit Web Application for Worksheet Cleaner.
Mobile-first UI to upload photos, erase handwritten answers, and compile the
clean pages into a PDF. Engines:
- Re-typeset (default): a free vision model reads only the printed text, which is
  re-typeset as a crisp PDF; a second model double-checks the text.
- Detect & Erase: a cheap vision model finds the handwriting, OpenCV erases it.
- AI Regeneration: an image model redraws the whole page (OpenRouter).
- Local OpenCV Filter: offline color filter.
"""

import hashlib
import logging
import os
import queue
import statistics
import threading
import time
from concurrent.futures import Future
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import Callable, List, Optional

import cv2
import numpy as np
import streamlit as st

import handwriting_eraser
import openai_compat_client
import retypeset
from cleaner import DEFAULT_REGEN_MODEL, WorksheetCleaner

ENGINE_RETYPE = "📄 Re-typeset (free, crisp text, new layout)"
ENGINE_DETECT = "🔍 Detect & Erase (cheap, keeps printed text exact)"
ENGINE_REGENERATE = "🍌 AI Regeneration (Nano Banana 2.1, redraws page)"
ENGINE_OPENCV = "🎨 Local OpenCV Filter (Offline)"

# Setup page configuration for mobile-friendly view
st.set_page_config(
    page_title="Worksheet Cleaner",
    page_icon="📝",
    layout="centered"
)

# Custom mobile-friendly styling
st.markdown(
    """
    <style>
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        height: 3em;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Fresh instance to prevent stale cache across reloads
cleaner = WorksheetCleaner()


def setup_logging() -> None:
    """
    The app's own log lines (model calls, timings) go to stderr: the terminal
    when run locally, "Manage app" -> logs on Streamlit Community Cloud.
    LOG_LEVEL (DEBUG / INFO / WARNING / ERROR) sets how much is logged; default
    INFO. The thread name in each line tells which page (and model) it is about.
    """
    root = logging.getLogger("worksheet_cleaner")
    if root.handlers:  # Streamlit re-runs this script on every interaction
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s [%(threadName)s] %(name)s: %(message)s", "%H:%M:%S"
    ))
    root.addHandler(handler)
    name = os.environ.get("LOG_LEVEL", "INFO").strip().upper()
    level = logging.getLevelName(name)
    root.setLevel(level if isinstance(level, int) else logging.INFO)
    root.propagate = False
    if not isinstance(level, int):
        root.warning("LOG_LEVEL=%r is not a log level; using INFO", name)


setup_logging()
log = logging.getLogger("worksheet_cleaner.app")


API_KEYS = {
    # provider: (secret / env var name, sidebar label, placeholder, where to get one)
    handwriting_eraser.PROVIDER_GEMINI: (
        "GEMINI_API_KEY", "Gemini API Key", "AIza...",
        "[Get a free key at aistudio.google.com/apikey](https://aistudio.google.com/apikey)",
    ),
    handwriting_eraser.PROVIDER_OPENROUTER: (
        "OPENROUTER_API_KEY", "OpenRouter API Key", "sk-or-v1-...",
        "[Get API Key at openrouter.ai/keys](https://openrouter.ai/keys)",
    ),
}


def server_api_key(name: str) -> str:
    """Key from Streamlit secrets or the environment ("" if none)."""
    try:
        if name in st.secrets:
            return st.secrets[name]
    except FileNotFoundError:  # no secrets.toml (StreamlitSecretNotFoundError subclasses it)
        pass
    return os.environ.get(name, "")


def api_key_input(provider: str) -> str:
    """
    Sidebar key field. A server-side key is used directly and never put into
    the widget, which would send it to the browser.
    """
    secret_name, label, placeholder, link = API_KEYS[provider]
    server_key = server_api_key(secret_name)
    typed = st.sidebar.text_input(
        label,
        type="password",
        key=f"api_key_{provider}",
        placeholder="Using the app's configured key" if server_key else placeholder,
    )
    st.sidebar.markdown(f"👉 {link}")
    return typed.strip() or server_key


# Extra free providers for the re-typeset engine:
# (keys-dict name, secret / env var name, sidebar label, placeholder)
EXTRA_PROVIDER_KEYS = (
    ("cloudflare_account", "CLOUDFLARE_ACCOUNT_ID", "Cloudflare account ID", "32 hex characters"),
    ("cloudflare_token", "CLOUDFLARE_API_TOKEN", "Cloudflare API token (Workers AI)", "token"),
    ("groq", "GROQ_API_KEY", "Groq API key", "gsk_..."),
)


def extra_provider_keys() -> dict:
    """
    Optional keys for Cloudflare Workers AI and Groq, which the re-typeset engine
    uses after the Gemini models (with their own free quotas). As for the Gemini
    key, a server-side value is used directly and never put into the widget.
    """
    keys = {}
    with st.sidebar.expander("More free models (optional)"):
        st.caption(
            "With these keys, Groq (Qwen 3.8, ~100 pages/day, about one a minute) and "
            "Cloudflare (Gemma 4, several hundred pages/day, nothing kept) take over when "
            "Google's free models are busy or used up. They make more mistakes, so check "
            "flagged lines. Free plans: a used-up limit is an error, never a charge. "
            "[Cloudflare Workers AI](https://dash.cloudflare.com/profile/api-tokens) · "
            "[Groq](https://console.groq.com/keys)"
        )
        typed, server = {}, {}
        for name, secret_name, label, placeholder in EXTRA_PROVIDER_KEYS:
            server[name] = server_api_key(secret_name)
            typed[name] = st.text_input(
                label,
                type="password",
                key=f"extra_key_{name}",
                placeholder="Using the app's configured value" if server[name] else placeholder,
            ).strip()
    # A provider's fields form one credential (Cloudflare: account ID + token), taken
    # whole from the sidebar or whole from the server, never mixed.
    for provider in openai_compat_client.PROVIDERS:
        names = openai_compat_client.credential_names(provider)
        source = typed if any(typed[n] for n in names) else server
        keys.update({n: source[n] for n in names})
        if any(keys[n] for n in names) and not all(keys[n] for n in names):
            replaced = " A value typed here replaces all of the app's configured ones." \
                if all(server[n] for n in names) else ""
            st.sidebar.warning(
                f"{provider.title()} needs both its account ID and its API token, so its "
                f"model is skipped.{replaced}"
            )
    return keys


# Hours from UTC of the midnight at which each provider's daily free quota resets:
# Gemini at midnight Pacific time (approximated as UTC-8); Cloudflare at 00:00 UTC.
# Groq's daily limits roll over continuously, so a UTC day is a fair approximation.
QUOTA_RESET_UTC_OFFSET = {"gemini": -8}


def quota_day(provider: str, now: Optional[datetime] = None) -> str:
    """The date (on the provider's own clock) that today's free quota belongs to."""
    zone = timezone(timedelta(hours=QUOTA_RESET_UTC_OFFSET.get(provider, 0)))
    return (now or datetime.now(timezone.utc)).astimezone(zone).date().isoformat()


def quota_memory(api_key: str, extra_keys: Optional[dict] = None) -> dict:
    """
    Provider name -> the set of its models whose daily free quota is used up today.
    Each set belongs to that provider's own credentials and day, so a new key (or a
    new day) gives that provider's models a fresh start without forgetting what
    the other providers have used up.
    """
    keys = retypeset.all_keys(api_key, extra_keys)
    store = st.session_state.setdefault("retype_exhausted", {})
    memory = {}
    for provider in ("gemini", *openai_compat_client.PROVIDERS):
        credentials = "|".join(keys.get(n, "") for n in openai_compat_client.credential_names(provider))
        key_id = hashlib.sha256(f"{provider}|{credentials}".encode()).hexdigest()[:16]
        memory[provider] = store.setdefault((provider, key_id, quota_day(provider)), set())
    return memory


def exhausted_models(api_key: str, extra_keys: Optional[dict] = None) -> set:
    """Every model whose daily free quota these keys have used up today."""
    return set().union(*quota_memory(api_key, extra_keys).values())


def remember_quota(future: Future, memory: dict) -> None:
    """
    Records the models whose daily quota a page used up, each under its provider
    in `memory` (from quota_memory). Runs as a done callback, so this happens even
    when the page was abandoned by a rerun.
    """
    error = future.exception()
    if error is None:
        exhausted = future.result().exhausted
    elif isinstance(error, retypeset.RetypeError):
        exhausted = error.exhausted
    else:
        return
    for model in exhausted:
        memory.setdefault(retypeset.provider_of(model), set()).add(model)


# Seconds a page usually takes, used until the first page of a run is timed.
FIRST_PAGE_GUESS = {ENGINE_RETYPE: 10.0, ENGINE_DETECT: 15.0, ENGINE_REGENERATE: 30.0}


def format_left(seconds: float) -> str:
    """Rounded, friendly time: 'about 15 s', 'about 2 min'."""
    if seconds < 55:
        return f"about {max(5, round(seconds / 5) * 5)} s"
    return f"about {max(1, round(seconds / 60))} min"


def page_estimate(page_times: List[float], first_guess: float) -> float:
    """Expected seconds for one page: the median of the pages done so far."""
    return statistics.median(page_times) if page_times else first_guess


def time_left(page_times: List[float], pages_after: int, elapsed: float, first_guess: float) -> float:
    """Seconds left for the page in progress (`elapsed` into it) and the `pages_after` it."""
    per_page = page_estimate(page_times, first_guess)
    return max(per_page - elapsed, 5.0) + per_page * pages_after


def show_time_left(
    status_text, action: str, page_no: int, pages: int, page_times: List[float],
    first_guess: float, elapsed: float = 0.0,
) -> None:
    left = time_left(page_times, pages - page_no, elapsed, first_guess)
    status_text.text(f"{action} page {page_no} of {pages} · {format_left(left)} left")


def page_timer(elapsed: float, expected: Optional[float], limit: Optional[float]) -> str:
    """'6 s of about 10 s', or once a page runs late, when it will be given up."""
    if expected is None or elapsed <= expected * 1.5:
        return f"{elapsed:.0f} s" + (f" of about {expected:.0f} s" if expected else "")
    late = f"{elapsed:.0f} s, slower than usual"
    return f"{late}; gives up by {limit:.0f} s" if limit else late


def run_with_live_status(
    status, label: str, work: Callable, on_done: Optional[Callable[[Future], None]] = None,
    thread_name: str = "page", expected: Optional[float] = None, limit: Optional[float] = None,
    on_tick: Optional[Callable[[float], None]] = None,
):
    """
    Runs work(report, cancelled) in a worker thread and shows its progress
    messages live in `status`, with a running timer. Streamlit elements may only
    be changed from the script thread, so the worker just queues its messages
    and this loop writes them. If the script is interrupted (Stop, or a rerun),
    `cancelled` is set so the work starts no further model calls. The label shows
    the time against `expected` seconds; `on_tick(elapsed)` runs on every refresh.
    """
    messages: "queue.Queue[str]" = queue.Queue()
    cancelled = threading.Event()
    started = time.monotonic()

    def show_messages() -> None:
        while True:
            try:
                message = messages.get_nowait()
            except queue.Empty:
                return
            status.text(f"{time.monotonic() - started:5.1f} s  {message}")  # verbatim, no markdown

    future = retypeset.run_in_daemon_thread(work, messages.put, cancelled, name=thread_name)
    if on_done:
        future.add_done_callback(on_done)
    try:
        while not future.done():
            show_messages()
            elapsed = time.monotonic() - started
            status.update(label=f"{label} ({page_timer(elapsed, expected, limit)})")
            if on_tick:
                on_tick(elapsed)
            time.sleep(0.3)
        show_messages()
        return future.result()
    finally:
        if not future.done():  # interrupted: a rerun must not wait for a slow model call
            cancelled.set()


def retype_one_page(
    page_no: int, fname: str, file_bytes: bytes, api_key: str, verify: bool, show_preview: bool,
    extra_keys: Optional[dict] = None, expected: Optional[float] = None,
    on_tick: Optional[Callable[[float], None]] = None,
) -> bytes:
    """Re-typesets one photo, shows notes/warnings/preview, and returns its PDF (b"" on failure)."""
    started = time.monotonic()
    page_bytes = cleaner.normalize_image_bytes(file_bytes)
    memory = quota_memory(api_key, extra_keys)
    skip = set().union(*memory.values())
    failure = ""
    page_pdf = b""
    with st.status(f"Page {page_no}: reading...", expanded=False) as status:
        try:
            result = run_with_live_status(
                status,
                f"Page {page_no}: reading",
                lambda report, cancelled: retypeset.transcribe_page(
                    page_bytes, api_key, verify=verify, skip=skip, on_progress=report,
                    extra_keys=extra_keys,
                    cancelled=cancelled,
                ),
                on_done=lambda future: remember_quota(future, memory),
                thread_name=f"page{page_no}",
                expected=expected,
                limit=retypeset.PAGE_TIME_LIMIT,
                on_tick=on_tick,
            )
        except retypeset.RetypeError as e:
            failure = str(e)
        else:
            # Render the page on its own first: the preview needs it, and a page
            # that cannot be rendered must not break the PDF of the other pages.
            layout_started = time.monotonic()
            status.text(f"{layout_started - started:5.1f} s  Laying out the page...")
            try:
                page_pdf = retypeset.render_page(result.html)
            except RuntimeError as e:
                failure = f"could not lay out the page, so it is left out ({e})"
            layout_seconds = time.monotonic() - layout_started
        seconds = time.monotonic() - started
        if failure:
            status.update(label=f"Page {page_no}: failed after {seconds:.0f} s", state="error")
        else:
            status.text(f"{seconds:5.1f} s  Laid out in {layout_seconds:.1f} s")
            status.update(label=f"Page {page_no}: done in {seconds:.0f} s", state="complete")
    if failure:
        log.warning("page %d: failed after %.1f s: %s", page_no, seconds, failure)
        st.error(f"Page {page_no} ({fname}): {failure}")
        return b""
    log.info("page %d: done in %.1f s (layout %.1f s)", page_no, seconds, layout_seconds)

    checked = f", checked by {result.verify_model}" if result.verify_model else ""
    st.caption(f"Page {page_no}: read by {result.model}{checked}.")
    for note in result.notes:
        st.info(f"Page {page_no}: {note}")
    if verify and not result.verify_model:
        st.warning(
            f"Page {page_no} ({fname}): the text was read by one model only, so misread words "
            "could not be caught. Compare the page with the photo before printing."
        )
    if result.flagged:
        st.warning(
            f"Page {page_no} ({fname}): the two readers disagree on {len(result.flagged)} line(s). "
            "Check these against the photo before printing; the PDF uses the first reading."
        )
        # A dataframe shows the model's text verbatim (st.warning would render it as markdown).
        st.dataframe(
            {
                "In the PDF": [d.primary or "(missing)" for d in result.flagged],
                "Second reading": [d.secondary or "(missing)" for d in result.flagged],
            },
            hide_index=True,
            use_container_width=True,
        )
    copied = [n for n, f in enumerate(result.figures, 1) if f.embedded]
    marked = [n for n, f in enumerate(result.figures, 1) if f.embedded and f.has_handwriting]
    unsure = [n for n, f in enumerate(result.figures, 1)
              if f.embedded and f.has_handwriting is None]
    missing = [n for n, f in enumerate(result.figures, 1) if not f.embedded]
    if copied:
        st.info(f"Page {page_no}: {len(copied)} picture(s) copied from the photo.")
    if marked:
        st.warning(
            f"Page {page_no} ({fname}): picture(s) {', '.join(map(str, marked))} have the "
            "student's marks on them, which are copied too. Check them, or use Detect & Erase "
            "for this page."
        )
    if unsure:
        st.warning(
            f"Page {page_no} ({fname}): check picture(s) {', '.join(map(str, unsure))} for the "
            "student's marks; the model did not say whether there are any."
        )
    if missing:
        st.warning(
            f"Page {page_no} ({fname}): {len(missing)} picture(s) could not be located and are "
            "shown as \"[picture]\". Use Detect & Erase for this page if it needs them."
        )

    if show_preview:
        st.markdown(f"**Page {page_no}: {fname}**")
        col1, col2 = st.columns([1, 1])
        with col1:
            st.image(cleaner.normalize_image_bytes(file_bytes, max_dim=800),
                     caption="Original Uploaded Photo", use_container_width=True)
        with col2:
            try:
                previews = retypeset.render_preview(page_pdf, scale=1.0)
            except (RuntimeError, ImportError) as e:  # preview only; PdfiumError is a RuntimeError
                st.warning(f"Preview unavailable: {e}")
                previews = []
            for png in previews:
                st.image(png, caption="✨ Re-typeset page", use_container_width=True)
    return page_pdf


def main():
    st.title("📝 Worksheet Cleaner")
    st.markdown("Regenerate clean assignment images without answers — upload photos, get a clean printable PDF.")

    # Sidebar
    st.sidebar.header("⚙️ Settings")

    cleaning_engine = st.sidebar.radio(
        "Cleaning Engine",
        [ENGINE_RETYPE, ENGINE_DETECT, ENGINE_REGENERATE, ENGINE_OPENCV],
        help=(
            "Re-typeset: a free vision model reads only the printed text and it is re-typeset as a "
            "crisp, perfectly clean page (original fonts and positions are not kept). "
            "Detect & Erase: a cheap vision model (~$0.002/page) only finds the handwriting; "
            "it is erased locally, so printed text is never changed. "
            "AI Regeneration: an image model redraws the whole page (~$0.03/page with Nano Banana 2.1) and may alter printed text."
        ),
    )
    needs_api_key = cleaning_engine in (ENGINE_RETYPE, ENGINE_DETECT, ENGINE_REGENERATE)

    api_key = ""
    chosen_model = ""
    default_ai_prompt = ""
    extra_keys: dict = {}

    if cleaning_engine == ENGINE_RETYPE:
        api_key = api_key_input(handwriting_eraser.PROVIDER_GEMINI)
        extra_keys = extra_provider_keys()
        provider_name = "Gemini"
        verify_text = st.sidebar.toggle(
            "Double-check text with a second model", value=True,
            help=(
                "Reads every page twice with two different models and lists any line they read "
                "differently, e.g. a word hidden under a student's circle. Uses two free requests per page."
            ),
        )
        st.sidebar.caption(
            "Models: " + " → ".join(retypeset.RETYPE_CHAIN) + " (models without a key are "
            "skipped). When one runs out of free quota "
            "(Robotics-ER: ~20 pages/day) the next one is used. On the free tier Google may use "
            "uploads to improve its products; use a paid key for students' work if that matters "
            "(~$0.005/page)."
        )

    elif cleaning_engine == ENGINE_DETECT:
        provider_labels = {
            "Gemini API (free tier)": handwriting_eraser.PROVIDER_GEMINI,
            "OpenRouter (paid, no geo-blocks)": handwriting_eraser.PROVIDER_OPENROUTER,
        }
        detector_provider = provider_labels[st.sidebar.radio(
            "Detection Provider",
            list(provider_labels.keys()),
            help=(
                "Same Gemini models either way. The Gemini API is free within its rate limits; "
                "on the free tier Google may use requests to improve its products. "
                "OpenRouter costs ~$0.002/page and works where the Gemini API is unavailable."
            ),
        )]
        api_key = api_key_input(detector_provider)
        provider_name = "Gemini" if detector_provider == handwriting_eraser.PROVIDER_GEMINI else "OpenRouter"
        detector_options = {
            "Gemini 3.5 Flash-Lite [Recommended, most accurate boxes]": "google/gemini-3.5-flash-lite",
            "Gemini 3.1 Flash-Lite [Cheapest, looser boxes]": "google/gemini-3.1-flash-lite",
            "✏️ Custom Model ID...": "custom",
        }
        detector_label = st.sidebar.selectbox("Detection Model", options=list(detector_options.keys()))
        detector_model = detector_options[detector_label]
        if detector_model == "custom":
            detector_model = st.sidebar.text_input(
                "Enter Model ID", value=handwriting_eraser.DEFAULT_DETECTOR_MODEL,
                help="With or without the 'google/' prefix."
            )
        scan_look = st.sidebar.toggle(
            "Scanned look (white paper)", value=True,
            help="Evens out lighting so the paper prints white. Turn off to keep the photo's paper color."
        )
        show_boxes = st.sidebar.toggle(
            "Show detected handwriting boxes", value=True,
            help="Green = written answer, orange = circle/underline over printed text."
        )

    elif cleaning_engine == ENGINE_REGENERATE:
        api_key = api_key_input(handwriting_eraser.PROVIDER_OPENROUTER)
        provider_name = "OpenRouter"
        # Image-in, image-out models on OpenRouter's chat API (checked Dec 2026).
        model_options = {
            "⚡ Nano Banana 2.1 (google/gemini-nano-banana-2.1) [Default, ~$0.034/page]": "google/gemini-nano-banana-2.1",
            "🆕 Nano Banana 3 (google/gemini-nano-banana-3) [Newest, same price, better text edits]": "google/gemini-nano-banana-3",
            "🍌 Nano Banana Pro (google/gemini-3-pro-image) [Highest quality, ~$0.13/page]": "google/gemini-3-pro-image",
            "🪶 Nano Banana 2 Lite (google/gemini-3.1-flash-lite-image) [~$0.034/page, 1K only]": "google/gemini-3.1-flash-lite-image",
            "✨ OpenAI GPT-5.4 Image 2 (openai/gpt-5.4-image-2) [Price varies with quality]": "openai/gpt-5.4-image-2",
            "🕰️ Gemini 3.1 Flash Image (google/gemini-3.1-flash-image) [Legacy, ~$0.067/page]": "google/gemini-3.1-flash-image",
            "🕰️ Gemini 2.5 Flash Image (google/gemini-2.5-flash-image) [Shuts down 15 Mar 2027]": "google/gemini-2.5-flash-image",
            "✏️ Custom Model ID...": "custom",
        }

        selected_label = st.sidebar.selectbox(
            "AI Model",
            options=list(model_options.keys()),
            index=0,
            help="Image-to-image models that return the cleaned photo. Nano Banana Pro keeps printed text best; Nano Banana 3 is the newest at the default price."
        )

        if model_options[selected_label] == "custom":
            chosen_model = st.sidebar.text_input("Enter OpenRouter Model Slug", value=DEFAULT_REGEN_MODEL)
        else:
            chosen_model = model_options[selected_label]

        with st.sidebar.expander("ℹ️ Model Info & Modalities"):
            st.markdown(
                """
                **🍌 Google image models** (photo in, cleaned photo out):
                - `google/gemini-nano-banana-2.1`: Nano Banana 2.1, the default (~$0.034 a page)
                - `google/gemini-nano-banana-3`: Nano Banana 3 (Dec 2026), same price, ranks
                  higher on independent text-editing leaderboards
                - `google/gemini-3-pro-image`: Nano Banana Pro, best at keeping printed text
                  (~$0.13 a page)
                - `google/gemini-3.1-flash-lite-image`: Nano Banana 2 Lite, 1K output only
                - `google/gemini-3.1-flash-image` (deprecated, twice the price) and
                  `google/gemini-2.5-flash-image` (shuts down on 15 March 2027)

                **✨ OpenAI:** `openai/gpt-5.4-image-2` (GPT-5 Image and GPT-5 Image Mini are
                no longer on OpenRouter).

                Other new editors (Seedream 5.0, FLUX 3.1, Muse Image 2, MAI-Image-2.7) only
                work through OpenRouter's separate Images API, which this app does not use yet.
                """
            )

        with st.sidebar.expander("✏️ View / Customize AI Prompt"):
            ai_prompt = st.text_area(
                "Prompt Instructions",
                value="Remove all handwritten pen answers from this image and return the clean questions only.",
                height=100,
                help="You can customize instructions here."
            )
        default_ai_prompt = ai_prompt

    else:
        cv_mode = st.sidebar.radio(
            "Detection Mode",
            ["Blue Pen Removal", "Auto-Detect (Any Color)"],
            help="Filters out colored ink based on pixel thresholds."
        )
        sensitivity = st.sidebar.slider(
            "Sensitivity",
            min_value=0.5, max_value=2.0, value=1.0, step=0.1
        )
        enhance = st.sidebar.toggle("Enhance image quality", value=True)

    show_preview = st.sidebar.toggle("Show before / after preview", value=True)

    # Upload Options: Gallery or Camera
    upload_tab, camera_tab = st.tabs(["📁 Choose Photos (Gallery)", "📸 Take Photo with Camera"])

    with upload_tab:
        uploaded_files = st.file_uploader(
            "Select Worksheet Photos",
            type=['jpg', 'jpeg', 'png', 'webp', 'heic', 'heif'],
            accept_multiple_files=True,
            key="mobile_file_uploader",
            help="Select photos from your phone gallery. Supports JPG, PNG, WEBP, and iPhone HEIC."
        )

    with camera_tab:
        camera_file = st.camera_input("Take a photo of a worksheet page", key="mobile_camera_input")

    # Aggregate images from both sources
    all_uploads = []
    if uploaded_files:
        for f in uploaded_files:
            all_uploads.append((f.name, f.getvalue()))
    if camera_file:
        all_uploads.append(("camera_photo.jpg", camera_file.getvalue()))

    if all_uploads:
        st.success(f"✅ **{len(all_uploads)} page(s) ready for cleaning!**")

        st.markdown("##### 📸 Uploaded Pages Preview:")
        preview_cols = st.columns(min(len(all_uploads), 3) if len(all_uploads) > 1 else 1)
        for idx, (fname, raw_bytes) in enumerate(all_uploads):
            with preview_cols[idx % len(preview_cols)]:
                thumb_bytes = cleaner.normalize_image_bytes(raw_bytes, max_dim=450)
                st.image(thumb_bytes, caption=f"Page {idx+1}: {fname}", use_container_width=True)

        st.markdown("---")

        if st.button("🧹 Regenerate Clean Pages & PDF", type="primary", use_container_width=True):
            if cleaning_engine == ENGINE_RETYPE:
                has_any_key = bool(retypeset.usable_models(api_key, extra_keys))
            else:
                has_any_key = bool(api_key)
            if needs_api_key and not has_any_key:
                more = ' (or the keys under "More free models")' \
                    if cleaning_engine == ENGINE_RETYPE else ""
                st.error(f"⚠️ Please enter your {provider_name} API Key{more} in the sidebar.")
                return

            progress_bar = st.progress(0)
            status_text = st.empty()
            processed_images = []
            retyped_pdfs = []
            run_started = time.monotonic()
            page_times: List[float] = []  # seconds per finished page, for the time-left estimate
            page_started: Optional[float] = None
            first_guess = FIRST_PAGE_GUESS.get(cleaning_engine, 2.0)

            for i, (fname, file_bytes) in enumerate(all_uploads):
                now = time.monotonic()
                if page_started is not None:
                    page_times.append(now - page_started)
                page_started = now
                time_note = partial(show_time_left, status_text, page_no=i + 1,
                                    pages=len(all_uploads), page_times=page_times,
                                    first_guess=first_guess)
                marks = []
                if cleaning_engine == ENGINE_RETYPE:
                    time_note("📄 Reading")
                    page_pdf = retype_one_page(
                        i + 1, fname, file_bytes, api_key, verify_text, show_preview,
                        extra_keys=extra_keys, expected=page_estimate(page_times, first_guess),
                        on_tick=lambda elapsed, note=time_note: note("📄 Reading", elapsed=elapsed),
                    )
                    if page_pdf:
                        retyped_pdfs.append(page_pdf)
                    progress_bar.progress((i + 1) / len(all_uploads))
                    continue
                if cleaning_engine == ENGINE_DETECT:
                    time_note("🔍 Finding handwriting on")
                    page_bytes = cleaner.normalize_image_bytes(file_bytes)
                    cleaned_bgr, marks, msg = handwriting_eraser.detect_and_erase(
                        page_bytes, api_key, model=detector_model, scan_look=scan_look,
                        provider=detector_provider,
                    )
                elif cleaning_engine == ENGINE_REGENERATE:
                    time_note("🎨 Regenerating")
                    cleaned_bgr, msg = cleaner.regenerate_image_with_openrouter(
                        file_bytes, api_key, chosen_model=chosen_model, custom_prompt=default_ai_prompt
                    )
                else:
                    time_note("Processing")
                    cleaned_bgr, msg = cleaner.process_image(
                        file_bytes, mode=cv_mode, sensitivity=sensitivity, enhance=enhance
                    )

                if cleaned_bgr is None:
                    st.error(f"Page {i+1} ({fname}): {msg}")
                    continue

                if "Warning" in msg:
                    st.warning(f"Page {i+1} ({fname}): {msg}")

                processed_images.append(cleaned_bgr)

                # Show Side-by-Side Image Preview
                if show_preview:
                    st.markdown(f"**Page {i+1}: {fname}**")
                    col1, col2 = st.columns([1, 1])
                    with col1:
                        if marks and show_boxes:
                            overlay = handwriting_eraser.draw_marks(
                                cv2.imdecode(np.frombuffer(page_bytes, np.uint8), cv2.IMREAD_COLOR), marks
                            )
                            st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB),
                                     caption="Detected handwriting", use_container_width=True)
                        else:
                            orig_preview = cleaner.normalize_image_bytes(file_bytes, max_dim=800)
                            st.image(orig_preview, caption="Original Uploaded Photo", use_container_width=True)
                    with col2:
                        cleaned_rgb = cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2RGB)
                        st.image(cleaned_rgb, caption="✨ Cleaned Output", use_container_width=True)

                progress_bar.progress((i + 1) / len(all_uploads))

            run_seconds = time.monotonic() - run_started
            log.info("%d page(s) processed in %.1f s with %s", len(all_uploads), run_seconds,
                     cleaning_engine)
            if retyped_pdfs or processed_images:
                st.caption(f"{len(all_uploads)} page(s) processed in {run_seconds:.0f} s.")
                status_text.text("📄 Assembling clean pages into printable PDF...")
                if retyped_pdfs:
                    try:  # each page was already rendered (and checked) on its own
                        pdf_bytes = retypeset.merge_pdfs(retyped_pdfs)
                    except RuntimeError as e:  # PdfiumError is a RuntimeError
                        st.error(f"Could not build the PDF: {e}")
                        return
                else:
                    pdf_bytes = cleaner.images_to_pdf(processed_images)

                st.success("✅ Clean PDF ready for download!")
                st.download_button(
                    label="📄 Download Cleaned PDF",
                    data=pdf_bytes,
                    file_name="cleaned_worksheets.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                    on_click="ignore",  # keep the warnings and previews on screen
                )
            else:
                st.error("No pages were successfully processed.")

    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: gray; font-size: 0.85em;'>
            💡 <strong>Re-typeset:</strong> a free vision model reads only the printed questions and they are set again as a crisp, answer-free page; a second model double-checks the text.
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
