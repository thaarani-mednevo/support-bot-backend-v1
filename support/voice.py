"""Voice <-> text.

Speech to text: faster-whisper (open-source Whisper) running on our own server,
so patient audio is never sent to a third party. Audio is written to a temp
file only while it is decoded and is deleted straight after.

Text to speech: edge-tts neural voices. Only the bot reply text (taken from our
approved FAQ content) leaves the server, never the patient's own words or audio.
"""
import asyncio
import contextlib
import hashlib
import io
import logging
import os
import re
import tempfile
import threading
import wave
from functools import lru_cache
from pathlib import Path

from django.conf import settings
from django.core.cache import cache

_lock = threading.Lock()  # CPU heavy: transcribe one audio at a time
_live_lock = threading.Lock()  # live text has its own queue
ALLOWED = {".webm", ".ogg", ".mp4", ".m4a", ".wav"}
# Portal words help Whisper spell them correctly.
PROMPT = "Mednevo patient portal. Appointment, consultation, refund, OTP, password, medical records, prescription."

SAMPLE_RATE = 16000  # Whisper expects 16 kHz mono
MAX_SECONDS = 30  # same limit as the recorder in the UI
TTS_TIMEOUT = 20  # seconds; long answers need more time to synthesize
TTS_CACHE_SECONDS = 60 * 60


@lru_cache(maxsize=1)
def get_model():
    from faster_whisper import WhisperModel  # lazy: the server starts even if the package is missing

    return WhisperModel(
        getattr(settings, "WHISPER_MODEL", "tiny.en"),
        device=getattr(settings, "WHISPER_DEVICE", "cpu"),
        compute_type=getattr(settings, "WHISPER_COMPUTE", "int8"),
        local_files_only=True,
    )


@lru_cache(maxsize=1)
def get_live_model():
    """Small model for the live text while the user is speaking."""
    from faster_whisper import WhisperModel

    return WhisperModel(
        getattr(settings, "WHISPER_LIVE_MODEL", "tiny.en"),
        device=getattr(settings, "WHISPER_DEVICE", "cpu"),
        compute_type=getattr(settings, "WHISPER_COMPUTE", "int8"),
        local_files_only=True,
    )


def decode_audio(path):
    """Audio file -> 16 kHz mono float32 array (at most MAX_SECONDS + 5 seconds).

    Decoded with PyAV directly, so we do not depend on the exact av.open()
    arguments that faster-whisper uses (they differ between PyAV versions).
    """
    import av  # lazy import
    import numpy as np

    resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    limit = (MAX_SECONDS + 5) * SAMPLE_RATE  # a small file can hold hours of low-bitrate audio
    parts, total = [], 0

    with av.open(path) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            return np.zeros(0, dtype=np.float32)
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                parts.append(out.to_ndarray().reshape(-1))
                total += out.samples
            if total >= limit:
                break  # longer than the app ever records: ignore the rest
        else:
            for out in resampler.resample(None):  # flush the resampler
                parts.append(out.to_ndarray().reshape(-1))

    if not parts:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(parts).astype(np.float32) / 32768.0


_live = {}  # key -> [recognizer, samples already fed, finished sentences]


@lru_cache(maxsize=1)
def get_vosk():
    from vosk import Model, SetLogLevel

    SetLogLevel(-1)
    return Model(str(settings.BASE_DIR / "vosk-model-small-en-in-0.4"))


def live_text(key, audio, final=False):
    """Live words with Vosk: only the new audio is processed."""
    import json

    from vosk import KaldiRecognizer

    model = get_vosk()
    if not _live_lock.acquire(timeout=5 if final else 0):
        if final:
            raise RuntimeError("voice busy")
        return ""
    try:
        state = _live.get(key)
        if state is None or audio.size < state[1]:  # new recording
            state = _live[key] = [KaldiRecognizer(model, SAMPLE_RATE), 0, []]
        rec, fed, done = state
        pcm = (audio[fed:] * 32767).astype("int16").tobytes()
        state[1] = audio.size
        current = ""
        accepted = rec.AcceptWaveform(pcm)
        if final:
            done.append(json.loads(rec.FinalResult())["text"])
            _live.pop(key, None)
            if accepted:
                done.insert(len(done) - 1, json.loads(rec.Result())["text"])
        elif accepted:
            done.append(json.loads(rec.Result())["text"])
        else:
            current = json.loads(rec.PartialResult())["partial"]
        return " ".join(filter(None, [*done, current]))
    finally:
        _live_lock.release()


def transcribe(upload, wait=15, partial=False, key=""):
    """Django UploadedFile -> text ("" if nobody spoke)."""
    ext = os.path.splitext(upload.name or "")[1].lower()
    fd, path = tempfile.mkstemp(suffix=ext if ext in ALLOWED else ".webm")
    try:
        with os.fdopen(fd, "wb") as tmp:
            for chunk in upload.chunks():
                tmp.write(chunk)
        audio = decode_audio(path)
        if audio.size < SAMPLE_RATE // 2:  # under half a second: nothing to transcribe
            return ""
        if partial:
            import time

            started = time.monotonic()
            text = live_text(key, audio)
            log.warning("vosk audio=%.1fs took=%.1fs",
                        audio.size / SAMPLE_RATE, time.monotonic() - started)
            return text
        return live_text(key, audio, final=True)
        # load outside the lock, so a slow load never blocks other requests
        model = get_live_model() if partial else get_model()

        lock = _lock  # only one Whisper run at a time
        if not lock.acquire(timeout=wait):
            if partial:
                return ""  # skip this piece quietly
            raise RuntimeError("voice busy")
        try:
            import time

            started = time.monotonic()
            segments, _info = model.transcribe(
                audio,
                language="en",  # English only
                beam_size=1,
                temperature=0,  # no retries
                without_timestamps=True,
                vad_filter=True,  # avoids fake text such as "Thank you" on silence
                condition_on_previous_text=False,
                initial_prompt=None if partial else PROMPT,
            )
            text = " ".join(s.text.strip() for s in segments).strip()
            log.warning("whisper partial=%s audio=%.1fs took=%.1fs",
                        partial, audio.size / SAMPLE_RATE, time.monotonic() - started)
            return text
        finally:
            lock.release()
    finally:
        with contextlib.suppress(OSError):
            os.remove(path)


def clean_for_speech(text):
    """Make the text read naturally: no URLs, symbols or emojis, and short pauses where a person would pause."""
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[*_#`>•]", "", text)
    text = re.sub(r"[\U0001F000-\U0001FAFF\u2600-\u27BF]", "", text)  # emojis
    text = re.sub(r"^\s*[-–]\s+", "", text, flags=re.M)  # bullet dashes
    text = re.sub(r"^\s*\d{1,2}\s*[.)]\s+", "", text, flags=re.M)  # list numbers: "1. " or "2) "
    text = re.sub(r"\s*[;:]\s+", ", ", text)  # "10:30" is untouched: only a colon followed by a space
    text = re.sub(r"\s*\n+\s*", ". ", text)
    return re.sub(r"\s{2,}", " ", text).strip()


log = logging.getLogger(__name__)
_piper_lock = threading.Lock()  # one synthesis at a time


@lru_cache(maxsize=1)
def get_piper():
    """Local Piper voice. None when the package or the model file is missing (edge-tts is used then)."""
    if getattr(settings, "TTS_ENGINE", "edge") == "edge":
        return None  # natural neural voice (edge-tts) instead of the local Piper voice
    path = Path(getattr(settings, "PIPER_MODEL", settings.BASE_DIR / "en_US-lessac-medium.onnx"))
    if not path.exists():
        log.warning("Piper model not found at %s; using edge-tts", path)
        return None
    try:
        try:
            from piper import PiperVoice  # lazy: the server starts even if the package is missing
        except ImportError:
            from piper_tts import PiperVoice

        return PiperVoice.load(path)
    except Exception as exc:
        log.warning("Piper could not load (%s); using edge-tts", type(exc).__name__)
        return None


def piper_speak(text):
    """Text -> WAV bytes with the local Piper voice, or b"" when Piper is not available."""
    piper = get_piper()
    if piper is None:
        return b""
    buf = io.BytesIO()
    with _piper_lock, wave.open(buf, "wb") as wav:
        piper.synthesize_wav(text, wav)
    return buf.getvalue()


SPEAK_LIMIT = 1500  # same cut as MAX_SPEAK_CHARS in views.py


def _voice_name():
    """Which voice will speak. Part of every cache key, so two voices never get mixed."""
    if get_piper() is not None:
        return Path(getattr(settings, "PIPER_MODEL", "en_US-lessac-medium.onnx")).stem
    return getattr(settings, "TTS_VOICE_EN", "en-US-AvaMultilingualNeural")


def _disk_file(text):
    """Pre-made audio: file name = hash of voice and spoken text, so it survives restarts."""
    name = hashlib.sha1(f"{_voice_name()}|{text}".encode()).hexdigest() + ".audio"
    return Path(getattr(settings, "TTS_DISK_DIR", settings.BASE_DIR / "tts_cache")) / name


def _disk_audio(text):
    try:
        return _disk_file(text).read_bytes()
    except OSError:
        return b""


def pregenerate(text):
    """Make the audio of one FAQ answer and keep it on disk. True = made now, False = skipped."""
    raw = text[:SPEAK_LIMIT]
    spoken = clean_for_speech(raw)
    if not spoken:
        return False
    path = _disk_file(spoken)
    if path.exists():
        return False
    audio = speak(raw, timeout=60)  # raises on failure, the command counts it
    if not audio:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(audio)
    return True


def split_sentences(text, min_chars=25):
    """Sentences of a cleaned text. Very short ones are joined with the next."""
    parts, buf = [], ""
    for piece in re.split(r"(?<=[.!?])\s+", text):
        buf = f"{buf} {piece}".strip()
        if len(buf) >= min_chars:
            parts.append(buf)
            buf = ""
    if buf:
        parts.append(buf)
    return parts


def speak_chunks(text):
    """Yield the audio sentence by sentence, so the first sound does not wait for the whole reply."""
    spoken = clean_for_speech(text[:SPEAK_LIMIT])
    if not spoken:
        return
    whole = _disk_audio(spoken)  # pre-made FAQ audio: one piece, instant
    if whole:
        yield whole
        return
    for sentence in split_sentences(spoken):
        audio = _synthesize(sentence, TTS_TIMEOUT)
        if audio:
            yield audio


def speak(text, timeout=TTS_TIMEOUT):
    """Bot reply text -> audio bytes, WAV or MP3 (b"" when there is nothing to say).

    Raises on failure or timeout, so the caller can fall back to text only.
    """
    text = clean_for_speech(text)
    if not text:
        return b""
    return _disk_audio(text) or _synthesize(text, timeout)


def _synthesize(text, timeout):
    """Cleaned text -> audio, from the cache, Piper (local) or edge-tts (fallback)."""
    voice = getattr(settings, "TTS_VOICE_EN", "en-US-AvaMultilingualNeural")
    key = "tts:v4:" + hashlib.sha1(f"{_voice_name()}|{text}".encode()).hexdigest()
    audio = cache.get(key)  # repeated sentences cost no CPU, which matters with many users
    if audio:
        return audio
    try:
        audio = piper_speak(text)
    except Exception as exc:
        log.warning("Piper failed (%s); using edge-tts", type(exc).__name__)
        audio = b""
    if audio:
        cache.set(key, audio, TTS_CACHE_SECONDS)
        return audio

    import edge_tts  # lazy: the server starts even if the package is missing

    async def run():
        communicate = edge_tts.Communicate(
            text,
            voice,
            rate=getattr(settings, "TTS_RATE", "+0%"),
            pitch=getattr(settings, "TTS_PITCH", "+0Hz"),
        )
        data = bytearray()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                data += chunk["data"]
        return bytes(data)

    audio = asyncio.run(asyncio.wait_for(run(), timeout=timeout))
    if audio:
        if get_piper() is None:  # do not store a fallback voice under the Piper key
            cache.set(key, audio, TTS_CACHE_SECONDS)
    return audio