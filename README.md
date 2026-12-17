# Backend Stack

**Core**
- Framework = Django 6.0 (Python 3.14)
- AI flow = LangGraph (safety → shortcut → understand → retrieve → answer → verify)
- LLM provider = Groq (`langchain-groq`)
- Config = python-dotenv (`.env`)
- Database = SQLite (support tickets)
- Admin = Django admin
- Timezone = Asia/Kolkata

**Models**
- Main model = `openai/gpt-oss-120b` (reasoning effort low)
- Backup model = `llama-3.3-70b-versatile` (used when the main model fails)
- Fast model = `llama-3.1-8b-instant` (intent step only)
- Speech to text = faster-whisper `small` (CPU, int8, auto language detection, VAD on)
- Text to speech = edge-tts (`en-US-AvaMultilingualNeural` for English, `ta-IN-PallaviNeural` for Tamil)

**Search and knowledge**
- Knowledge base = single JSON file (reloads automatically on save)
- Retrieval = BM25 (custom, in-memory)
- Instant answer = exact FAQ match (no LLM call)
- Hallucination guardrail = LLM verify step
- Emergency / self-harm check = regex patterns (run before any LLM call)
- Privacy = regex redaction (email, phone, card, OTP) before text reaches Groq

**Rate limits (per IP, per minute)**
- Chat = 10
- Voice transcribe = 6
- Ticket = 3

**Limits**
- Chat message = 1000 characters
- Audio upload = 2 MB
- Audio decode = 30 seconds
- TTS text = 1500 characters
- LLM timeout = 8 s, retries = 0 (the backup model is the retry)
- TTS timeout = 8 s
- TTS cache = 1 hour
- Cache = in-memory (LocMem), max 200 entries
- Session = 1 hour, history of the last 4 questions
- Repeat-question detection = difflib similarity 0.8

**Audio handling**
- Audio decode = PyAV + NumPy (16 kHz mono)
- Audio response = base64 MP3 inside the chat JSON

**Security**
- CSRF = Django middleware
- Cookies = secure (production)
- Proxy = `X-Forwarded-Proto` + optional `X-Real-IP` (`TRUST_PROXY`)

**Testing and run**
- Tests = Django TestCase + `unittest.mock` (54 tests, all passing)
- Dev server = `runserver`
- Production = WSGI (gunicorn + nginx recommended)