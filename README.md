# 📝 Worksheet Cleaner

A Streamlit web application that removes handwritten pen answers from photographed school worksheets, producing clean, printable PDFs.

## How It Works
The app has four cleaning engines (pick one in the sidebar):

| Engine | Cost per page | Result |
|---|---|---|
| **Re-typeset** (default) | free on the Gemini API free tier (~$0.005 paid) | crisp new page, original layout approximated |
| Detect & Erase | free on the free tier (~$0.002 via OpenRouter) | the photo, with handwriting erased |
| AI Regeneration | ~$0.03 (Nano Banana 2.1), ~$0.13 (Pro) | the photo, redrawn by an image model |
| Local OpenCV Filter | free, offline | the photo, colored ink filtered out |

1. **Re-typeset (default):** a free vision model reads only the *printed* text of the photo and
   returns it as simple HTML (`retypeset.py`), which is rendered as a clean A4 PDF. Handwriting,
   pen circles, shadows and watermarks never make it into the output, and no printed letter is
   redrawn as pixels.
   - Models are tried in order: `gemini-robotics-er-2-preview` (most faithful, ~20 free pages a
     day), `gemini-3-flash-preview`, `gemini-3.1-flash-lite` (fastest), `gemma-4-26b-a4b-it` on
     the Gemini API (free, slow), then, if their keys are set, Qwen 3.8 27B on Groq and Gemma 4
     26B on Cloudflare. A model whose daily quota runs out is skipped for the rest of the day;
     one that is overloaded is skipped for that page. In benchmarks on six real booklet pages
     (November and December 2026) the share of printed words read wrong was:

     | Model | Words wrong | Seconds per page |
     |---|---|---|
     | Robotics-ER 2 | 0.0% | ~3 |
     | Gemini 3 Flash Preview | 0.2% | ~4 |
     | Gemini 3.1 Flash-Lite | 0.2% | ~2 |
     | Gemma 4 26B (Gemini API) | 0.6% | ~21 |
     | Qwen 3.8 27B (Groq) | 2.7% | ~2 |
     | Gemma 4 26B (Cloudflare) | 6.7% | ~14 |

     Groq and Cloudflare also copied a student's handwritten word on one page, and Cloudflare
     blanked out printed words a student had circled (it gets a low-resolution copy of the
     photo). They are there so pages keep coming when Google's free models are used up; check
     the flagged lines when they read a page.
   - **Double-check (on by default):** a second, different model reads the page too, and every
     line the two readings disagree on is listed for you to check. A reader can silently misread
     a printed word hidden under a student's circle, so check flagged lines before printing.
     Both readings run at the same time, so a page takes about as long as the slower model.
     Waiting is capped: once the first reading is in, the check gets 30 more seconds, and a
     page is given up after 90 s (one model call after 60 s), so a busy model cannot stall
     the run. The progress line shows roughly how much time is left, based on the pages
     already done.
   - While a page is being read, a status box shows each step live (which model is reading,
     retries, how long each took); expand it to see the details.
   - The model's HTML is sanitized (simple formatting tags only, no links, scripts or remote
     resources) before rendering.
   - Pictures, drawings and diagrams are cropped from the photo (the model only gives their
     position), their background is whitened, and they are placed in the page, also inside
     table cells. If the student marked a picture, or the model cannot tell, the app says so,
     because those marks are copied too. A picture the model cannot locate is shown as
     "[picture]". At most 12 pictures per page are copied.
   - A worksheet that does not quite fit on one A4 sheet (often just its page number) is set
     again with tighter spacing, so it does not waste a second sheet.
   - Not kept: the original fonts, exact positions and watermark.
2. **Detect & Erase (free on the Gemini API free tier):** a cheap vision model
   (`gemini-3.5-flash-lite`, called on the Gemini API directly, or via OpenRouter for
   ~$0.002/page) only *finds* the handwriting and
   returns bounding boxes. The erasing happens locally with OpenCV
   (`handwriting_eraser.py`), so the printed questions are never redrawn and cannot be
   changed. Each box is labelled:
   - **answer** (writing in empty space): all ink inside is erased, any pen color or pencil,
     except long printed lines such as table borders.
   - **mark** (circle/underline over printed text): only pen-colored pixels are erased, so the
     printed word underneath stays.
   An optional "scanned look" evens out the lighting so the paper prints white.
3. **AI Regeneration (~$0.03/page with the default Nano Banana 2.1, ~$0.13 with Nano Banana Pro):**
   an image model redraws the whole
   page without the answers. It can look cleaner on heavily marked pages, but it may alter
   printed text (articles, umlauts, `ß`), so check the output. Also offered: Nano Banana 3
   (December 2026, same price as 2.1, higher on independent text-editing leaderboards), Nano
   Banana 2 Lite and OpenAI's GPT-5.4 Image 2. None of these image models has a free tier.
4. **Local OpenCV Filter (free, offline):** removes blue or colored ink by color thresholds
   and inpaints it. Works best on high-resolution photos with clearly colored pen.

**Photo quality matters for every engine:** send the original camera photo, not a
WhatsApp-forwarded copy. WhatsApp shrinks pages to ~600px wide and compresses color heavily,
which makes pen and print harder to tell apart.

## Local Setup

### Prerequisites
- Python 3.8+
- Git

### Installation
1. Clone the repository:
   ```bash
   git clone <repo-url>
   cd worksheet-cleaner
   ```
2. Install the required Python packages:
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: The app uses `opencv-python-headless` to avoid GUI dependencies on servers.)*

### API Keys
- **Re-typeset** and **Detect & Erase** use a [Gemini API key](https://aistudio.google.com/apikey) by default.
  It is free within the free-tier rate limits (a 429 error means you hit them; wait and retry).
  On the free tier Google may use requests to improve its products. Use a paid key, or the
  OpenRouter provider for Detect & Erase, if that matters for students' worksheets. Busy-model 503s are retried
  automatically.
- **AI Regeneration**, and Detect & Erase with the OpenRouter provider, use an
  [OpenRouter key](https://openrouter.ai/keys). OpenRouter also works where the Gemini API is
  geo-blocked.
- **Re-typeset, optional extra providers** (sidebar → "More free models"): they have their own
  free quotas, so pages keep flowing when Google's free models are busy or used up. Models of a
  provider without a key are simply skipped. On their free plans neither can charge you: a
  used-up limit is an error until it resets.
  - [Groq](https://console.groq.com/keys): an API key. Runs Qwen 3.8 27B (a preview model that
    Groq may retire at short notice). Free plan: 100 requests a day and 1,000 output tokens a
    minute, so about one page a minute. Groq does not train on inputs. Stay on the Free plan:
    upgrading to Developer (with a card) turns on billing.
  - [Cloudflare Workers AI](https://dash.cloudflare.com/?to=/:account/ai/workers-ai) → **Use
    REST API**: your account ID and a Workers AI API token. Runs Gemma 4 26B; 10,000 free
    "neurons" a day, about 15 per page (several hundred pages). Cloudflare does not train on or
    keep the inputs. Stay on the Workers Free plan: only Workers Paid bills extra use.
  - Privacy: unlike Groq and Cloudflare, the Gemini API free tier lets Google use requests
    (photos included) to improve its products, and people may review them.

Type the keys in the sidebar, or configure them for the app in `.streamlit/secrets.toml`
(git-ignored) or the environment:
```toml
GEMINI_API_KEY = "AIza..."
OPENROUTER_API_KEY = "sk-or-v1-..."
CLOUDFLARE_ACCOUNT_ID = "..."
CLOUDFLARE_API_TOKEN = "..."
GROQ_API_KEY = "gsk_..."
```
A configured key is used server-side and is never sent to the browser, but anyone who can open the
app can then spend it.

### Running the App
Start the Streamlit server:
```bash
streamlit run app.py
```
The app will open in your default web browser at `http://localhost:8501`.

### Logs
The app logs every model call (result, seconds, token counts), every retry and fallback, and a
timing summary per page. API keys and page content are never logged.
- **Locally:** the lines appear in the terminal running `streamlit run app.py`.
- **Streamlit Community Cloud:** open the app while signed in as its owner, click **Manage app**
  (bottom right), and the logs panel shows them live.
- Set `LOG_LEVEL=WARNING` to see only retries and failures, or `LOG_LEVEL=DEBUG` to also see
  what is sent to each model.
- The name in brackets is the page (and the model) a line is about. File names are not logged,
  because they often contain a student's name.

Example (a real page; both models read it at the same time):
```
17:38:03 INFO [page1:gemini-3-flash-preview] worksheet_cleaner.gemini: gemini-3-flash-preview: HTTP 200 in 4.1 s, tokens in=1583 out=907 thinking=0
17:38:04 INFO [page1:gemini-robotics-er-2-preview] worksheet_cleaner.gemini: gemini-robotics-er-2-preview: HTTP 200 in 4.3 s, tokens in=1583 out=819 thinking=0
17:38:04 INFO [page1] worksheet_cleaner.retypeset: page read in 4.3 s: gemini-robotics-er-2-preview 4.3 s, gemini-3-flash-preview 4.1 s; 1 line(s) flagged, 0/0 picture(s) placed, 0 model(s) failed
```
When a model is busy or out of quota you will see lines such as
`gemma-4-26b-a4b-it attempt 1: HTTP 503 (busy) after 1.2 s, retrying in 2 s` or
`gemini-robotics-er-2-preview: HTTP 429 (daily limit, retry after 41s) after 0.5 s`.

### Running the Tests
```bash
pip install -r requirements-dev.txt
pytest
```
The tests mock every API call (Gemini and OpenRouter), so they need no API key and make no network calls.

## Deployment to Streamlit Community Cloud

Deploying this app is free and straightforward using Streamlit Community Cloud:

1. Push your code to a public or private GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and log in with your GitHub account.
3. Click **"New app"**.
4. Select your repository, branch (e.g., `main`), and the main file path (`app.py`).
5. Click **"Deploy"**.

**Important for Deployment:**
- Streamlit Cloud runs on Linux. `packages.txt` lists the one system library OpenCV needs (`libglib2.0-0`); Streamlit Cloud installs it automatically.
- Add `GEMINI_API_KEY` (and/or `OPENROUTER_API_KEY`) under the app's **Secrets** if visitors should not need their own key.

## Screenshots
*(Add screenshots of your application here)*

## License
MIT License
