"""ASGI entry point: normal Django over HTTP, plus live speech-to-text over WebSocket.

Put this file at config/asgi.py and run: uvicorn config.asgi:application
Speech is turned into words by Vosk, then known mistakes are corrected.
Audio stays in memory on this server.
"""
import asyncio
import json
import logging
import os
import re
from urllib.parse import urlsplit

from django.core.asgi import get_asgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
django_app = get_asgi_application()

from django.conf import settings
from django.contrib.staticfiles.handlers import ASGIStaticFilesHandler
from django.http.request import validate_host
from vosk import KaldiRecognizer

from support import voice

if settings.DEBUG:
    django_app = ASGIStaticFilesHandler(django_app)  # admin CSS during development

log = logging.getLogger(__name__)
WS_PATH = "/support/ws/transcribe/"
MAX_BYTES = voice.MAX_SECONDS * voice.SAMPLE_RATE * 2  # 16-bit mono
MAX_CONNECTIONS = 20
_active = 0

voice.get_vosk()  # load at start-up, so the first recording is not slow


# What Vosk hears -> what the user meant. Add the mistakes you see while testing.
CORRECTIONS = {
    # Brand and features
    "Mednevo": ["med nevo", "med novo", "med never", "made nevo", "medney vo", "matthew"],
    "Ask nevo": ["ask nevo", "ask novo", "as cava"],
    "symptom checker": ["symptom check or", "simple checker", "symptom chequer"],
    "period tracker": ["period trucker", "period track her", "periods tracker"],
    "cycle phases": ["cycle faces", "cycle phrases"],
    "Wellness": ["well ness"],
    "AI summary": ["a i summary", "eye summary"],
    # Account and login
    "OTP": ["o t p", "oh tee pee", "o tp"],
    "password": ["pass word", "pass ward"],
    "log in": ["lock in", "logged inn"],
    "verification code": ["verification court", "verification cold"],
    "account": ["a count"],
    # Appointments and consultations
    "appointment": ["a pointment", "appoint meant", "a point meant"],
    "book an appointment": ["look an appointment", "luck an appointment", "cook an appointment", "took an appointment"],
    "reschedule": ["re schedule", "re scheduled"],
    "consultation": ["console station", "consul tation", "console tation"],
    "follow-up": ["follow app", "fellow up"],
    "specialty": ["special tea"],
    "intake": ["in take"],
    # Records and medications
    "prescription": ["pre scription", "per scription", "prescript shun"],
    "medication": ["medi cation", "meditation list"],
    "upload a report": ["up load a report", "applaud a report", "upload a port"],
    "medical records": ["medical record's", "medical recourse"],
    "reminders": ["remind hers", "re minders"],
    # Vitals
    "vitals": ["why tools", "vital's", "vital sum"],
    "blood pressure": ["blood pleasure", "blood presser"],
    "blood sugar": ["blood sugar's", "blood shooger"],
    "heart rate": ["hard rate", "heart great"],
    "ECG": ["e c g", "easy g", "e see gee"],
    # Payments and support
    "refund": ["re fund", "ree fund"],
    "invoice": ["in voice", "in boys"],
    "receipt": ["re seat", "ree seat"],
    "payment": ["pay meant", "pay mint"],
    "notifications": ["notification's", "note if occasions"],
}
_PATTERNS = [
    (re.compile(rf"\b(?:{'|'.join(map(re.escape, wrong))})\b", re.IGNORECASE), right)
    for right, wrong in CORRECTIONS.items()
]


def _fix_words(text):
    """Replace known mistakes, whole words only."""
    for pattern, right in _PATTERNS:
        text = pattern.sub(right, text)
    return text


def _origin_allowed(scope):
    origin = dict(scope["headers"]).get(b"origin", b"").decode("latin-1")
    host = urlsplit(origin).hostname
    return bool(host) and validate_host(host, settings.ALLOWED_HOSTS)


async def _transcribe_socket(scope, receive, send):
    global _active
    await receive()  # websocket.connect
    if scope["path"] != WS_PATH or not _origin_allowed(scope) or _active >= MAX_CONNECTIONS:
        await send({"type": "websocket.close", "code": 1008})
        return

    async def reply(text, done=False):
        await send({"type": "websocket.send", "text": json.dumps({"text": text, "done": done})})

    _active += 1
    try:
        await send({"type": "websocket.accept"})
        rec = KaldiRecognizer(voice.get_vosk(), voice.SAMPLE_RATE)
        pcm, sentences, shown = bytearray(), [], ""
        while True:
            message = await receive()
            if message["type"] == "websocket.disconnect":
                return
            if message.get("text") == "stop":
                break
            chunk = message.get("bytes")
            if not chunk or len(chunk) % 2:
                continue
            pcm.extend(chunk)
            partial = ""
            if await asyncio.to_thread(rec.AcceptWaveform, chunk):
                sentences.append(json.loads(rec.Result())["text"])
            else:
                partial = json.loads(rec.PartialResult())["partial"]
            text = _fix_words(" ".join(filter(None, [*sentences, partial])))
            if text != shown:
                shown = text
                await reply(text)
            if len(pcm) >= MAX_BYTES:
                break

        sentences.append(json.loads(rec.FinalResult())["text"])
        await reply(_fix_words(" ".join(filter(None, sentences))), done=True)
        await send({"type": "websocket.close", "code": 1000})
    finally:
        _active -= 1


async def application(scope, receive, send):
    if scope["type"] == "websocket":
        await _transcribe_socket(scope, receive, send)
    elif scope["type"] == "http":
        await django_app(scope, receive, send)