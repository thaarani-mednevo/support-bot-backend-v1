import asyncio
import base64
import io
import json
import os
import shutil
import tempfile
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

from django.conf import settings
from django.core.cache import cache
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import RequestFactory, TestCase, override_settings

from . import graph, knowledge, safety, views, voice
from .graph import run_bot
from .safety import redact

PORTAL_CLASSIFY = {"intent": "portal", "query": "how do refunds work"}
USED_FAQ = {"found": True, "faq_ids": ["faq_034"], "answer": "ok"}
QUESTION = "I need an update on my refund"


def fake(*replies):
    """Replace the LLM call with the given replies, in order."""
    return patch("support.graph.ask_json", side_effect=list(replies))


def make_wav(seconds, rate=16000, channels=1):
    """Silent 16-bit WAV file as bytes."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\x00\x00" * channels * int(rate * seconds))
    return buffer.getvalue()


class NoShortcutMixin:
    """Force the LLM path, so these tests do not depend on which questions the knowledge base holds."""

    def setUp(self):
        super().setUp()
        patcher = patch("support.knowledge.exact", return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)


class BotTests(NoShortcutMixin, TestCase):
    def test_search_finds_every_faq_by_its_question(self):
        for faq in knowledge.load()["faqs"]:
            self.assertIn(faq, knowledge.search(faq["question"], k=3), faq["id"])

    def test_pricing_question_finds_pricing_faq(self):
        for text in ["consultation fee", "pricing details", "how much does it cost"]:
            self.assertEqual(knowledge.search(text, k=1)[0]["id"], "faq_047", text)

    def test_emergency_does_not_need_llm(self):
        for text in ["I have chest pain", "I cannot breathe", "I want to die"]:
            with fake() as llm:
                self.assertEqual(run_bot(text, [])["kind"], "emergency")
                llm.assert_not_called()

    def test_out_of_scope(self):
        with fake({"intent": "out_of_scope"}):
            self.assertEqual(run_bot("who won the match", [])["kind"], "out_of_scope")

    def test_answer_and_human_flag(self):
        with fake(PORTAL_CLASSIFY, USED_FAQ, {"supported": True}):
            result = run_bot(QUESTION, [])
        self.assertEqual((result["kind"], result["offer_human"]), ("answer", True))

    def test_answer_carries_links(self):
        link = [{"title": "Open Payments and Billing", "url": "https://x.test/pay"}]
        with fake(PORTAL_CLASSIFY, USED_FAQ, {"supported": True}), \
                patch("support.knowledge.links_for", return_value=link):
            self.assertEqual(run_bot(QUESTION, [])["links"], link)

    def test_unknown_faq_id_falls_back(self):
        with fake({"intent": "portal", "query": "refund"}, {"found": True, "faq_ids": ["x"], "answer": "made up"}):
            self.assertEqual(run_bot(QUESTION, [])["kind"], "fallback")

    def test_unsupported_answer_is_blocked(self):
        with fake(PORTAL_CLASSIFY, USED_FAQ, {"supported": False}):
            result = run_bot(QUESTION, [])
        self.assertEqual(result["kind"], "fallback")
        self.assertNotIn("links", result)

    def test_llm_failure_uses_search(self):
        with patch("support.graph.ask_json", side_effect=TimeoutError):
            self.assertEqual(run_bot("reset password", [])["kind"], "search_only")

    def test_only_the_intent_step_uses_the_fast_model(self):
        with fake(PORTAL_CLASSIFY, USED_FAQ, {"supported": True}) as llm:
            run_bot(QUESTION, [])
        flags = [bool(call.kwargs.get("fast")) for call in llm.call_args_list]
        self.assertEqual(flags, [True, False, False])

    def test_redact(self):
        self.assertEqual(redact("a@b.com 98765 43210"), "[email] [number]")
        self.assertEqual(redact("call +91 98765 43210"), "call [number]")
        self.assertEqual(redact("room 12"), "room 12")


class GraphLlmTests(TestCase):
    def tearDown(self):
        graph.get_fast_llm.cache_clear()

    def test_ask_json_uses_the_fast_model_only_when_asked(self):
        fast, main = MagicMock(), MagicMock()
        fast.invoke.return_value.content = '{"who": "fast"}'
        main.invoke.return_value.content = '{"who": "main"}'
        with patch("support.graph.get_fast_llm", return_value=fast), \
                patch("support.graph.get_llm", return_value=main):
            self.assertEqual(graph.ask_json("s", "u", fast=True), {"who": "fast"})
            self.assertEqual(graph.ask_json("s", "u"), {"who": "main"})

    def test_fast_model_falls_back_to_main_when_not_configured(self):
        graph.get_fast_llm.cache_clear()
        with override_settings(GROQ_FAST_MODEL=""), patch("support.graph.get_llm", return_value="main"):
            self.assertEqual(graph.get_fast_llm(), "main")


class ShortcutTests(TestCase):
    def pick_faq(self):
        """A FAQ whose question is plain latin text and is not an emergency phrase."""
        for faq in knowledge.load()["faqs"]:
            text = faq["question"]
            if (
                knowledge._norm(text)
                and redact(text) == text
                and not safety.matches(text, "emergency_patterns")
                and not safety.matches(text, "self_harm_patterns")
                and not safety.matches(text, "ticket_patterns")
            ):
                return faq
        self.fail("no usable FAQ in the knowledge base")

    def test_exact_ignores_case_and_punctuation(self):
        faq = self.pick_faq()
        self.assertIsNotNone(knowledge.exact(faq["question"].upper() + "??"))

    def test_exact_ignores_text_without_latin_letters(self):
        self.assertIsNone(knowledge.exact("???"))
        self.assertIsNone(knowledge.exact(""))

    def test_known_question_shows_faq_text_without_llm(self):
        faq = self.pick_faq()
        with fake() as llm:
            result = run_bot(faq["question"], [])
        llm.assert_not_called()
        self.assertEqual((result["kind"], result["reply"]), ("answer", knowledge.fill(faq["answer"])))
        self.assertEqual(result["offer_human"], faq["requires_human"])

    def test_emergency_check_runs_before_the_shortcut(self):
        with patch("support.knowledge.exact", return_value=knowledge.load()["faqs"][0]) as exact, fake():
            self.assertEqual(run_bot("I have chest pain", [])["kind"], "emergency")
        exact.assert_not_called()

class KnowledgeTests(TestCase):
    def test_bad_reload_keeps_the_last_good_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "kb.json"
            shutil.copy(settings.KB_PATH, path)
            with override_settings(KB_PATH=path):
                good = knowledge.load()
                path.write_text("{ not json", encoding="utf-8")
                stat = path.stat()
                os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
                self.assertIs(knowledge.load(), good)

    def test_fill_replaces_placeholders(self):
        with override_settings(SUPPORT_CONTACT={"SUPPORT_EMAIL": "help@x.test", "SUPPORT_PHONE": ""}):
            self.assertEqual(knowledge.fill("Mail {{SUPPORT_EMAIL}}"), "Mail help@x.test")
            self.assertEqual(knowledge.fill("Call {{SUPPORT_PHONE}}"), "Call [not yet available]")

    def test_prompt_keeps_literal_json_braces(self):
        kb = {"prompts": {"x": ['{"json": true}', "Hi {who}"]}}
        with patch("support.knowledge.load", return_value=kb):
            self.assertEqual(knowledge.prompt("x", who="Ann"), '{"json": true}\nHi Ann')


class LinkTests(TestCase):
    KB = {
        "ui": {"link_button": "Open {name}"},
        "categories": [
            {"id": "a", "name": "Alpha", "url": "https://x.test/a"},
            {"id": "b", "name": "Beta", "url": ""},
        ],
    }

    def test_faq_url_then_category_url_and_empty_skipped(self):
        faqs = [
            {"category": "a"},
            {"category": "b"},
            {"category": "b", "url": "https://x.test/own", "url_title": "Own"},
        ]
        with patch("support.knowledge.load", return_value=self.KB):
            self.assertEqual(knowledge.links_for(faqs), [
                {"title": "Open Alpha", "url": "https://x.test/a"},
                {"title": "Own", "url": "https://x.test/own"},
            ])

    def test_duplicate_urls_and_cap(self):
        kb = {**self.KB, "categories": [{"id": c, "name": c, "url": f"https://x.test/{c}"} for c in "abc"]}
        faqs = [{"category": "a"}, {"category": "a"}, {"category": "b"}, {"category": "c"}]
        with patch("support.knowledge.load", return_value=kb):
            self.assertEqual(len(knowledge.links_for(faqs)), 2)


class ApiTests(NoShortcutMixin, TestCase):
    def setUp(self):
        super().setUp()
        cache.clear()  # rate limits and audio are cached between tests

    def post(self, path, body):
        return self.client.post(path, body, content_type="application/json")

    def test_chat_returns_links(self):
        link = [{"title": "Open Appointments", "url": "https://x.test/appt"}]
        with fake(PORTAL_CLASSIFY, USED_FAQ, {"supported": True}), \
                patch("support.knowledge.links_for", return_value=link):
            data = self.post("/support/api/chat/", {"message": QUESTION}).json()
        self.assertEqual((data["kind"], data["links"]), ("answer", link))

    def test_chat_api(self):
        with fake({"intent": "greeting"}):
            res = self.post("/support/api/chat/", {"message": "hi"})
        self.assertEqual(res.json()["kind"], "greeting")
        self.assertEqual(res.json()["links"], [])

    def test_config_api(self):
        data = self.client.get("/support/api/config/").json()
        self.assertTrue(data["greeting"] and data["quick_replies"] and data["csrf_token"])
        self.assertIn("link_button", data["ui"])
        self.assertEqual(data["modes"], ["chat", "voice"])
        self.assertTrue(data["support"]["text"])

    def test_chat_rejects_empty_and_long_messages(self):
        self.assertEqual(self.post("/support/api/chat/", {"message": "  "}).status_code, 400)
        self.assertEqual(self.post("/support/api/chat/", {"message": "x" * 1001}).status_code, 400)
        self.assertEqual(self.post("/support/api/chat/", "not json").status_code, 400)

    def test_chat_stores_redacted_history(self):
        with fake({"intent": "greeting"}):
            self.post("/support/api/chat/", {"message": "mail me at a@b.com"})
        self.assertEqual(self.client.session["history"], ["mail me at [email]"])

    def test_chat_rate_limit(self):
        reply = {"reply": "ok", "kind": "answer", "offer_human": False}
        with patch("support.views.run_bot", return_value=reply):
            codes = [self.post("/support/api/chat/", {"message": "hello there"}).status_code for _ in range(11)]
        self.assertEqual(codes, [200] * 10 + [429])

class ChatAudioTests(NoShortcutMixin, TestCase):
    def setUp(self):
        super().setUp()
        cache.clear()

    def post(self, body):
        return self.client.post("/support/api/chat/", body, content_type="application/json")

    def read_stream(self, response):
        """Voice replies are NDJSON: one JSON object per line. Call this while the TTS patch is active."""
        self.assertEqual(response["Content-Type"], "application/x-ndjson")
        return [json.loads(line) for line in b"".join(response.streaming_content).decode().splitlines()]

    def test_no_audio_unless_requested(self):
        with fake({"intent": "greeting"}), patch("support.views.voice.speak_chunks") as speak:
            data = self.post({"message": "hi"}).json()
        self.assertTrue(data["reply"])
        self.assertNotIn("audio", data)
        speak.assert_not_called()

    def test_audio_is_streamed_with_the_text(self):
        with fake({"intent": "greeting"}), \
                patch("support.views.voice.speak_chunks", return_value=iter([b"one", b"two"])):
            first, second = self.read_stream(self.post({"message": "hi", "speak": True}))
        self.assertTrue(first["reply"])
        self.assertIn("seconds", first)
        self.assertEqual(first["audio"], base64.b64encode(b"one").decode())
        self.assertEqual(second, {"audio": base64.b64encode(b"two").decode()})

    def test_speak_flag_must_be_a_real_boolean(self):
        with fake({"intent": "greeting"}), patch("support.views.voice.speak_chunks") as speak:
            self.assertNotIn("audio", self.post({"message": "hi", "speak": "true"}).json())
        speak.assert_not_called()

    def test_tts_failure_still_returns_the_text(self):
        def broken(text):
            raise RuntimeError
            yield  # makes this a generator, like the real speak_chunks

        with fake({"intent": "greeting"}), patch("support.views.voice.speak_chunks", broken):
            lines = self.read_stream(self.post({"message": "hi", "speak": True}))
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0]["reply"])
        self.assertIsNone(lines[0]["audio"])

    def test_blocked_answer_is_never_spoken(self):
        spoken = []

        def record(text):
            spoken.append(text)
            yield b"mp3"

        with fake(PORTAL_CLASSIFY, USED_FAQ, {"supported": False}), \
                patch("support.views.voice.speak_chunks", record):
            data = self.read_stream(self.post({"message": QUESTION, "speak": True}))[0]
        self.assertEqual(data["kind"], "fallback")
        self.assertEqual(spoken, [data["reply"]])  # only the safe fallback message is spoken


class TranscribeApiTests(TestCase):
    def setUp(self):
        cache.clear()

    def upload(self, size=2000):
        return SimpleUploadedFile("voice.webm", b"x" * size, content_type="audio/webm")

    def test_missing_or_empty_audio_is_rejected(self):
        self.assertEqual(self.client.post("/support/api/transcribe/", {}).status_code, 400)
        self.assertEqual(self.client.post("/support/api/transcribe/", {"audio": self.upload(0)}).status_code, 400)

    def test_oversized_audio_is_rejected(self):
        res = self.client.post("/support/api/transcribe/", {"audio": self.upload(views.MAX_AUDIO_BYTES + 1)})
        self.assertEqual(res.status_code, 400)

    def test_text_is_returned(self):
        with patch("support.views.voice.transcribe", return_value="hello there"):
            res = self.client.post("/support/api/transcribe/", {"audio": self.upload()})
        self.assertEqual(res.json(), {"text": "hello there"})

    def test_failure_returns_503(self):
        with patch("support.views.voice.transcribe", side_effect=RuntimeError):
            res = self.client.post("/support/api/transcribe/", {"audio": self.upload()})
        self.assertEqual(res.status_code, 503)


class ViewHelperTests(TestCase):
    def test_client_ip_trusts_the_proxy_header_only_when_enabled(self):
        request = RequestFactory().get("/", HTTP_X_REAL_IP="9.9.9.9")
        self.assertEqual(views.client_ip(request), "127.0.0.1")
        with override_settings(TRUST_PROXY=True):
            self.assertEqual(views.client_ip(request), "9.9.9.9")

    def test_rate_limit_survives_a_key_that_expires_midway(self):
        request = RequestFactory().post("/")
        request.session = {}  # RequestFactory skips the session middleware
        with patch("support.views.cache") as mocked:
            mocked.incr.side_effect = ValueError
            self.assertFalse(views.too_many(request, "chat", 10))
        mocked.set.assert_called_once()

    def test_error_falls_back_to_a_generic_message(self):
        res = views.error("no_such_key", 400)
        self.assertEqual(res.status_code, 400)
        self.assertTrue(json.loads(res.content)["error"])


class RepeatTests(TestCase):
    def test_repeat_detected(self):
        history = ["how do i get a refund"]
        self.assertTrue(views.is_repeat("How do I get a refund?", history))
        self.assertTrue(views.is_repeat("how do i get the refund", history))
        self.assertFalse(views.is_repeat("how do i reset my password", history))
        self.assertFalse(views.is_repeat("hi", ["hi"]))  # too short: ignored


class FakeCommunicate:
    """Stand-in for edge_tts.Communicate."""

    calls = []
    delay = 0

    def __init__(self, text, voice, **kwargs):
        FakeCommunicate.calls.append((text, voice))

    async def stream(self):
        yield {"type": "WordBoundary"}
        if FakeCommunicate.delay:
            await asyncio.sleep(FakeCommunicate.delay)
        yield {"type": "audio", "data": b"abc"}
        yield {"type": "audio", "data": b"def"}


@override_settings(TTS_VOICE_EN="en-US-TestNeural")
class SpeakTests(TestCase):
    def setUp(self):
        cache.clear()
        FakeCommunicate.calls = []
        FakeCommunicate.delay = 0
        # Empty folder, so pre-made audio in the real tts_cache cannot change the result.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        override = override_settings(TTS_DISK_DIR=tmp.name)
        override.enable()
        self.addCleanup(override.disable)

    def test_clean_for_speech(self):
        self.assertEqual(
            voice.clean_for_speech("Visit https://x.test now; **bold**\nnext"),
            "Visit now, bold. next",
        )
        self.assertIn("10:30", voice.clean_for_speech("Open at 10:30 daily"))
        self.assertEqual(voice.clean_for_speech("Great 😀 news"), "Great news")

    def test_speak_returns_audio_and_caches_it(self):
        with patch("edge_tts.Communicate", FakeCommunicate):
            self.assertEqual(voice.speak("Hello there"), b"abcdef")
            self.assertEqual(voice.speak("Hello there"), b"abcdef")
        self.assertEqual(len(FakeCommunicate.calls), 1)  # the second call came from the cache

    def test_uses_the_english_voice(self):
        with patch("edge_tts.Communicate", FakeCommunicate):
            voice.speak("Hello there")
        self.assertEqual([v for _, v in FakeCommunicate.calls], ["en-US-TestNeural"])

    def test_nothing_to_say(self):
        with patch("edge_tts.Communicate", FakeCommunicate):
            self.assertEqual(voice.speak("https://x.test"), b"")
        self.assertEqual(FakeCommunicate.calls, [])

    def test_slow_tts_times_out(self):
        FakeCommunicate.delay = 1
        with patch("edge_tts.Communicate", FakeCommunicate):
            with self.assertRaises(asyncio.TimeoutError):
                voice.speak("Hello there", timeout=0.05)


class DecodeAudioTests(TestCase):
    def decode(self, wav_bytes):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "a.wav")
            with open(path, "wb") as f:
                f.write(wav_bytes)
            return voice.decode_audio(path)

    def test_one_second_of_16k_mono(self):
        audio = self.decode(make_wav(1))
        self.assertEqual(str(audio.dtype), "float32")
        self.assertAlmostEqual(audio.size, 16000, delta=800)

    def test_stereo_44k_is_resampled_to_16k_mono(self):
        audio = self.decode(make_wav(2, rate=44100, channels=2))
        self.assertAlmostEqual(audio.size, 32000, delta=1200)

    def test_long_audio_is_cut(self):
        with patch("support.voice.MAX_SECONDS", 1):  # limit becomes 6 seconds
            audio = self.decode(make_wav(12))
        self.assertGreaterEqual(audio.size, 6 * 16000)
        self.assertLess(audio.size, 7 * 16000)


class TranscribeTests(TestCase):
    """Vosk is replaced by a mock, so these tests run without the Vosk model."""

    def upload(self, seconds=1):
        return SimpleUploadedFile("a.wav", make_wav(seconds))

    def test_short_audio_never_reaches_the_model(self):
        with patch("support.voice.live_text") as live:
            self.assertEqual(voice.transcribe(self.upload(0.1)), "")
        live.assert_not_called()

    def test_final_and_partial_text(self):
        with patch("support.voice.live_text", return_value="hello world") as live:
            self.assertEqual(voice.transcribe(self.upload(), key="k"), "hello world")
            self.assertTrue(live.call_args.kwargs["final"])
            self.assertEqual(voice.transcribe(self.upload(), partial=True, key="k"), "hello world")
            self.assertFalse(live.call_args.kwargs.get("final", False))

    def test_temp_file_is_deleted(self):
        created = []
        real_mkstemp = tempfile.mkstemp

        def tracking_mkstemp(*args, **kwargs):
            fd, path = real_mkstemp(*args, **kwargs)
            created.append(path)
            return fd, path

        with patch("support.voice.live_text", return_value=""), \
                patch("support.voice.tempfile.mkstemp", tracking_mkstemp):
            voice.transcribe(self.upload())
        self.assertEqual(len(created), 1)
        self.assertFalse(os.path.exists(created[0]))