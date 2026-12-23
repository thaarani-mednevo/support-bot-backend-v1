import base64
import json
import logging
from difflib import SequenceMatcher

from django.conf import settings
from django.core.cache import cache
from django.http import JsonResponse, StreamingHttpResponse
from django.middleware.csrf import get_token
from django.views.decorators.http import require_GET, require_POST

from . import auth, knowledge, safety, voice
from .graph import run_bot, support_steps

log = logging.getLogger(__name__)
MAX_AUDIO_BYTES = 2 * 1024 * 1024  # a 30 second recording is about 300 KB; this is a safe limit
MAX_SPEAK_CHARS = 1500

# Modes shown on the UI start screen (text chat and voice input only).
MODES = ["chat", "voice"]


@require_GET
def config(request):
    """Called when the React UI starts: greeting, quick replies and the CSRF token."""
    return JsonResponse({
        "greeting": knowledge.message("greeting"),
        "quick_replies": knowledge.load()["quick_replies"],
        "ui": knowledge.load()["ui"],
        "modes": MODES,
        "support": support_steps(),
        "csrf_token": get_token(request),
    })


def client_ip(request):
    """Real client IP. X-Real-IP is trusted only when TRUST_PROXY is on (nginx must set it)."""
    if getattr(settings, "TRUST_PROXY", False):
        return request.META.get("HTTP_X_REAL_IP") or request.META.get("REMOTE_ADDR")
    return request.META.get("REMOTE_ADDR")


def too_many(request, name, limit):
    """Simple per-IP limit: `limit` requests per minute."""
    user = auth.current_user(request)  # real login later: only current_user() changes, this stays
    who = f"u:{user['user_id']}" if user else f"ip:{client_ip(request)}"
    key = f"rate:{name}:{who}"
    cache.add(key, 0, 60)
    try:
        return cache.incr(key) > limit
    except ValueError:  # the key expired between add() and incr()
        cache.set(key, 1, 60)
        return False


def error(key, status):
    ui = knowledge.load()["ui"]
    message = ui.get(key) or ui.get("error_generic", "Something went wrong. Please try again.")
    return JsonResponse({"error": message}, status=status)


def read_json(request):
    try:
        data = json.loads(request.body)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def is_repeat(question, history):
    """True when the same (or a very similar) question comes again: the last answer did not satisfy."""
    q = question.lower().strip()
    if len(q) < 6:
        return False
    return any(SequenceMatcher(None, q, h.lower().strip()).ratio() >= 0.8 for h in history)


def audio_seconds(audio):
    """Approximate length: Piper WAV is 22 kHz 16-bit mono, edge-tts MP3 is 48 kbit/s."""
    rate = 44100 if audio[:4] == b"RIFF" else 6000
    return len(audio) / rate


def voice_stream(payload):
    """One JSON object per line: first the text with the first sentence audio, then the other sentences.

    Only the approved reply (after the verify guardrail) reaches this function.
    """
    def lines():
        text = payload["reply"][:MAX_SPEAK_CHARS]
        chunks = voice.speak_chunks(text)

        def next_audio():
            try:
                return next(chunks, b"")
            except Exception as exc:  # voice failed: the text is still delivered
                if settings.DEBUG:
                    log.exception("TTS error")  # full traceback, development only
                else:
                    log.error("TTS error: %s", type(exc).__name__)  # never log the text
                return b""

        audio = next_audio()
        # Estimated length of the whole voice, for the typing effect in the UI.
        spoken = voice.clean_for_speech(text)
        # Pre-made FAQ audio is the whole reply in one piece; otherwise it is only the first sentence.
        part = spoken if voice._disk_audio(spoken) else next(iter(voice.split_sentences(spoken)), "")
        total = audio_seconds(audio) * len(spoken) / max(len(part), 1)
        yield json.dumps({**payload, "seconds": round(total, 1),
                          "audio": base64.b64encode(audio).decode("ascii") if audio else None}) + "\n"
        while audio:
            audio = next_audio()
            if audio:
                yield json.dumps({"audio": base64.b64encode(audio).decode("ascii")}) + "\n"

    response = StreamingHttpResponse(lines(), content_type="application/x-ndjson")
    response["Cache-Control"] = "no-cache"
    response["X-Accel-Buffering"] = "no"  # nginx must not hold the stream back
    return response


@require_POST
def chat(request):
    if too_many(request, "chat", 10):
        return error("error_rate", 429)
    body = read_json(request)
    question = body.get("message", "")
    question = question.strip() if isinstance(question, str) else ""
    if not question or len(question) > 1000:
        return error("error_length", 400)
    want_voice = body.get("speak") is True  # the patient switched voice replies on

    history = request.session.get("history", [])
    repeated = is_repeat(safety.redact(question), history)
    result = run_bot(question, history)
    request.session["history"] = (history + [safety.redact(question)])[-4:]

    payload = {
        "reply": result["reply"],
        "kind": result["kind"],
        "offer_human": result["offer_human"] or repeated,
        "suggestions": result.get("suggestions", []),
        "links": result.get("links", []),
    }
    return voice_stream(payload) if want_voice else JsonResponse(payload)


@require_POST
def transcribe(request):
    """Voice -> text. The text is shown in the chat box; the patient reviews it and presses Send."""
    # partial = live text while the patient is still speaking: many calls, so its own limit
    partial = request.POST.get("partial") == "1"
    if too_many(request, "voice_partial" if partial else "voice", 150 if partial else 15):
        return error("error_rate", 429)
    audio = request.FILES.get("audio")
    if not audio or not 0 < audio.size <= MAX_AUDIO_BYTES:
        return error("error_voice", 400)
    try:
        # live text never queues: if Whisper is busy, this piece is skipped
        import time
        started = time.monotonic()
        text = voice.transcribe(audio, wait=0 if partial else 15, partial=partial,
                                key=request.session.session_key or client_ip(request))
        log.warning("STT partial=%s took %.1fs chars=%s", partial, time.monotonic() - started, len(text))
    except Exception as exc:  # model missing or the audio could not be decoded
        if settings.DEBUG:
            log.exception("Voice error")  # full traceback, development only
        else:
            log.error("Voice error: %s", type(exc).__name__)  # never log audio or text
        return error("error_voice", 503)
    return JsonResponse({"text": text[:1000]})