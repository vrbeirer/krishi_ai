<div align="center">

<img src="assets/krishi-logo.svg" alt="Krishi.ai logo" width="84" />

# Krishi.ai

**A farming companion that answers in the farmer's own language.**

Krishi.ai turns a question, a crop photo, or a PDF into practical agricultural guidance — grounded in local knowledge, live weather and mandi data, and a careful multi-model AI pipeline.
It is built for Indian farmers first: 13 languages, low-bandwidth pages, voice input, and answers written the way a good agriculture officer would explain them.

<br/>

[![Live app](https://img.shields.io/badge/Live-krishi--ai--b358.onrender.com-2f6b45?style=flat-square&logo=render&logoColor=white)](https://krishi-ai-b358.onrender.com/)
[![Python](https://img.shields.io/badge/Python-3.10+-2f6b45?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.x-2f6b45?style=flat-square&logo=flask&logoColor=white)](https://flask.palletsprojects.com)

</div>

![Krishi.ai home screen](assets/home-screen.jpg)

---

## Why this exists

Most farming advice online is scattered, English-first, and written for people who already know the jargon. Krishi.ai flips that: the farmer asks in Marathi, Haryanvi, Bengali or any of 13 languages, attaches a photo of a damaged leaf, and gets a short answer with a next step — not a research paper.

The project is deliberately small enough to run on a free tier: no GPU, no vector database requirement, no heavy ML stack. When semantic retrieval is available it uses it; when it isn't, it falls back to a fast lexical retriever and keeps working.

---

## A look at the chat

![Krishi.ai chat screen](assets/chat-screen.jpg)

---

## How the AI actually works (in plain words)

A farmer's question does not go straight to a language model. It passes through a small pipeline that makes the answer relevant and safe.

1. **The question arrives** — typed, spoken, or attached to a photo/PDF. The UI sends the message, the chosen language, and the recent conversation.
2. **Context is assembled** — Krishi.ai pulls out the farmer's crop, district, soil and irrigation details from the conversation, compresses older turns into a short summary, and rewrites vague follow-ups ("what about that?" → "what fertilizer for tomato at flowering stage in Kolhapur?").
3. **Knowledge is retrieved** — the rewritten question is matched against the local `knowledge/` files and any uploaded documents. Relevant chunks are selected, not the whole library. On a full install this uses FAISS + MiniLM embeddings; on the free tier it falls back to lexical scoring.
4. **Live data is added when needed** — weather questions call Open-Meteo; price questions call data.gov.in/AGMARKNET when keys are configured. If the data isn't available, the model is told not to guess.
5. **The prompt is built** — language, farmer profile, retrieved excerpts, live data, and reliability rules are combined. The rules explicitly forbid inventing prices, weather, yields, scheme status, or pesticide doses.
6. **The model answers** — Gemini is tried first. If it is rate-limited or a model has been retired, Krishi.ai moves to Groq, then OpenRouter. Each provider also has its own ordered model fallback list, so a dead model name no longer takes the app down.
7. **The answer comes back** — cleaned of internal notes, streamed into the chat, and saved with the session in SQLite.

```mermaid
flowchart LR
    A[Farmer] --> B[Single-file web UI]
    B --> C[Flask API]
    C --> D[Profile and history context]
    D --> E[Knowledge retrieval]
    D --> F[Weather and mandi data]
    E --> G[Prompt builder]
    F --> G
    G --> H[Gemini]
    H -->|quota or retired model| I[Groq]
    I -->|unavailable| J[OpenRouter]
    H --> K[Answer]
    I --> K
    J --> K
    K --> L[Streamed reply]
    K --> M[(SQLite session)]
```

### RAG without the jargon

Think of the knowledge folder as a shelf of trusted notes. Instead of handing the whole shelf to the model, Krishi.ai finds the few pages that match the farmer's question and places only those next to the question.

- The question is rewritten first, so a short follow-up still retrieves the right pages.
- Chunks are ranked, and weak matches are dropped by a confidence threshold.
- The model is told to use the excerpts as background, never to copy them verbatim.
- If retrieval fails, the app still answers, but it does not pretend the retrieved text was the answer.

This is why the same model can answer "my tomato leaves have yellow spots" and "what is the wheat irrigation schedule" without mixing the two.

---

## What it can do

| | |
|---|---|
| **13 languages** | English, Hindi, Marathi, Kannada, Tamil, Telugu, Malayalam, Gujarati, Punjabi, Bhojpuri, Konkani, Haryanvi, Bengali |
| **Ask with a photo** | Gemini Vision reads visible symptoms and returns cautious, practical advice |
| **Upload knowledge** | PDF, TXT, MD, RST and CSV files are indexed at runtime and survive restarts |
| **Weather** | Location-aware current conditions and a 3-day Open-Meteo forecast |
| **Mandi prices** | Live data.gov.in/AGMARKNET lookup when credentials are configured |
| **Voice** | Browser speech recognition with a live-listening state |
| **Saved chats** | Local chat history plus SQLite session metadata |
| **Streaming** | Server-Sent Events so the reply appears while it is being prepared |
| **Provider fallback** | Gemini → Groq → OpenRouter, with per-provider model fallbacks |
| **Free-tier friendly** | Lexical RAG fallback, no mandatory FAISS, no GPU |

---

## Under the hood

```text
krishi_ai/
├── app.py                  # Flask app, retrieval, providers, sessions, routes
├── templates/
│   └── krishi.html         # The whole frontend in one self-contained file
├── knowledge/              # Trusted agricultural notes and reference files
├── assets/                 # Logo, home/chat screenshots, README media
├── data/                   # SQLite database, uploads, runtime state
├── tests/                  # API and frontend contract tests
├── requirements.txt
├── Procfile                # gunicorn app:app
└── render.yaml is not used; the Render service is configured in the dashboard
```

**Backend** — Flask serves the page and exposes JSON + SSE endpoints. `app.py` owns retrieval, prompt construction, provider calls, SQLite sessions, uploads and image analysis.

**Frontend** — a single `krishi.html` file with no build step: vanilla JS, inline CSS, embedded fonts and a pre-rendered home page. It talks to the backend over `/chat/stream`, `/api/ingest` and `/api/analyze-image`.

**Storage** — SQLite keeps farmer profiles, session summaries, turn counts and ingested-file records. Chat transcripts live in the browser so the server stays light.

**Providers** — every provider has a retry path. Gemini retries transient 429/5xx errors, moves to the next model on a 404/400 retirement error, and only then hands over to Groq. The same pattern repeats for Groq and OpenRouter.

---

## API endpoints

| Method | Endpoint | What it does |
|---|---|---|
| GET | `/` | Serves the app |
| POST | `/chat` | One-shot JSON reply |
| POST | `/chat/stream` | SSE reply (`chunk` → `done`) |
| POST | `/translate` | Translates a suggestion into the chosen language |
| POST | `/api/ingest` | Uploads and indexes a document |
| GET | `/api/ingest/status` | Retrieval mode, chunk count, sources |
| POST | `/api/analyze-image` | Crop-photo analysis |
| POST | `/api/profile` | Saves crop, district, soil, irrigation details |
| GET | `/api/profile/<session_id>` | Reads the saved profile |
| GET | `/api/suggest/<session_id>` | Contextual follow-up suggestions |
| GET | `/health` | Service, provider and retrieval status |

Example:

```bash
curl -X POST https://krishi-ai-b358.onrender.com/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"When should I irrigate wheat?","language":"en","history":[]}'
```

---

## Run it locally

```bash
git clone https://github.com/vrbeirer/krishi_ai.git
cd krishi_ai
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Create `.env` from `.env.example` and add at least one provider key:

```env
GOOGLE_API_KEY=...
GEMINI_MODEL=gemini-3.5-flash
GEMINI_FALLBACK_MODELS=gemini-flash-latest,gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-3-flash-preview

GROQ_API_KEY=...
GROQ_MODEL=openai/gpt-oss-120b
GROQ_FALLBACK_MODELS=openai/gpt-oss-20b,llama-3.1-8b-instant
```

Then:

```bash
python app.py
# open http://127.0.0.1:5000
```

Check `http://127.0.0.1:5000/health` for the active provider chain, retrieval mode and knowledge size.

---

## Deploy on Render

The live service is a Render web service connected to this repository.

- **Build command:** `pip install -r requirements.txt`
- **Start command:** `gunicorn app:app`
- **Root directory:** repository root
- **Environment variables:** the same keys as `.env` (`GOOGLE_API_KEY`, `GEMINI_MODEL`, `GEMINI_FALLBACK_MODELS`, `GROQ_API_KEY`, `GROQ_MODEL`, `GROQ_FALLBACK_MODELS`, optional OpenRouter and `DATA_GOV_IN_*`).

The free instance sleeps after inactivity, so the first request after a pause can take 30–60 seconds to wake. Uploads are capped by `MAX_UPLOAD_MB` (20 MB by default) and image analysis by an 8 MB limit.

---

## Known limits

- Weather is an Open-Meteo forecast, not an official IMD warning.
- Mandi prices need a valid data.gov.in key and resource ID; without them the assistant says so instead of guessing.
- Crop-photo analysis needs a Gemini key. A blurry or corrupt photo returns a friendly "could not be read" message rather than a server error.
- Semantic retrieval is optional. On a free tier the app runs lexical retrieval; the UI and answers stay the same, but very paraphrased questions retrieve less precisely.
- Advice is informational. Farmers should confirm high-impact treatment decisions with a local KVK or agriculture officer.

---

<div align="center">

<img src="assets/krishi-logo.svg" alt="" width="34" />

**Designed and developed by Pranav Patil · 2026**

<sub>Built for the people who grow our food.</sub>

</div>
