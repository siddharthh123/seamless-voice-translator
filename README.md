# Seamless Voice Translator

**A real-time, two-person voice call with live speech recognition, translated captions, and spoken translations.**

Seamless connects two people who speak different languages. Each participant chooses a language and joins the same room; the app builds a translation pipeline in both directions. Calls use browser media and WebRTC, while a FastAPI WebSocket streams audio and call events to the speech services.

> **Prototype notice:** This project is under active development. Automated checks cover selected configuration and call-lifecycle behavior, but a live Azure call and a full browser end-to-end run have not been verified for every supported language pair.

## What it does

- Two-person calls with a shared room ID and optional PIN.
- Live speech recognition, translated text, and synthesized speech in both directions.
- English, Russian, Czech, German, and Turkish language profiles.
- Per-call language selection; any two different supported languages can be paired.
- Call teardown when either participant leaves, with visible call captions cleared in the browser.
- FastAPI endpoints for the call page, language catalog, health check, and user registration/login.

## Supported languages

| Language | App code | Speech locale |
|---|---:|---|
| English | `en` | `en-US` |
| Russian | `ru` | `ru-RU` |
| Czech | `cs` | `cs-CZ` |
| German | `de` | `de-DE` |
| Turkish | `tr` | `tr-TR` |

Language profiles map each app code to its speech-recognition locale, translation code, and text-to-speech voice. For example, English↔Turkish and Turkish↔Czech are built from the same configuration mechanism as English↔Russian.

## How it works

```text
Participant A's browser ── WebSocket audio/events ── FastAPI room
                                                       │
                          ┌────────────────────────────┴────────────────────┐
                          │                                                 │
                 A language → B language                         B language → A language
                 Speech → Translate → TTS                         Speech → Translate → TTS
                          │                                                 │
                          └──────── captions and translated audio ─────────┘
                                                       │
Participant B's browser ◀──────── WebRTC call ─────────┘
```

The call room starts its two speech pipelines after both participants have joined. Room and session state is held in application memory, so a process restart ends active rooms, and multiple application instances do not share rooms.

## Requirements

- Python 3.13 (the backend dependency set is pinned for the current Python 3.13 development environment).
- Azure Speech and Azure Translator resources with valid credentials.
- A MySQL-compatible database configured through SQLAlchemy.
- A modern browser with microphone access. Use HTTPS when testing from a deployed or non-local origin.

Azure Speech and Translator usage can incur charges. Configure provider-side budgets and monitor usage before testing extensively.

## Run locally

From the project directory:

1. Create and activate a virtual environment:

   ```powershell
   py -3.13 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   On macOS/Linux, use `python3.13 -m venv .venv` and `source .venv/bin/activate`.

2. Install backend dependencies:

   ```shell
   python -m pip install -r requirements-backend.txt
   ```

3. Create a local `.env` file in the project root and set these values:

   ```dotenv
   DATABASE_URL=
   JWT_SECRET_KEY=
   AZURE_SPEECH_KEY=
   AZURE_SPEECH_REGION=
   AZURE_TRANSLATOR_KEY=
   AZURE_TRANSLATOR_ENDPOINT=
   # Optional when required by your Translator resource:
   AZURE_TRANSLATOR_REGION=
   ```

   Fill the values from your own database and Azure resources. **Never commit `.env` or paste real credentials into source files.** The project `.gitignore` excludes `.env` and `.env.*`; `.env.example` is intentionally allowed if you add a placeholder-only template.

4. Apply database migrations and start the server:

   ```shell
   alembic upgrade head
   uvicorn app.main:app --reload
   ```

5. Open [http://127.0.0.1:8000/call](http://127.0.0.1:8000/call). The language selector is populated from `/languages`.

Useful endpoints:

| Route | Purpose |
|---|---|
| `/` | API status |
| `/call` | Browser calling interface |
| `/languages` | Supported language catalog |
| `/health` | Database connectivity health check |
| `/docs` | Interactive FastAPI API documentation |

## Tests

The language catalog and bidirectional configuration test does not make Azure requests:

```shell
python -m unittest test_language_config -v
```

Other `test_*.py` files include development and evaluation scripts; some require Azure credentials, network access, or sample audio, and may incur service charges. Review a script before running it.

## Privacy and security notes

- API keys, database credentials, and the JWT signing secret are loaded from environment settings; they do not belong in source control.
- Transcripts are processed by configured cloud services. The application does not persist room transcripts as call history, but clearing the browser page is not secure memory erasure and does not control provider-side data retention.
- The room PIN is shared by the participants and is not a substitute for production authentication or transport security.
- In-memory room coordination is intended for a single application process, not multi-instance deployment.

## Current limitations

- No shared room coordination across multiple server instances.
- No production deployment or real-browser end-to-end verification is included.
- Recognition, translation, and voice quality can vary by language, audio, network, and provider.
- Application-side Azure usage enforcement is not implemented; provider budgets and alerts do not necessarily stop usage.
