import logging
import os
import sys
import threading

from django.apps import AppConfig


class SupportConfig(AppConfig):
    name = "support"

    def ready(self):
        # Load the voice models in the background, so the first voice message is not slow.
        # Only in the process that serves requests (runserver child, gunicorn or uvicorn).
        argv0 = os.path.basename(sys.argv[0])
        dev_server = argv0 == "manage.py" and "runserver" in sys.argv and os.environ.get("RUN_MAIN") == "true"
        if dev_server or "gunicorn" in argv0 or "uvicorn" in argv0:
            threading.Thread(target=self._warm_up, daemon=True).start()

    @staticmethod
    def _warm_up():
        log = logging.getLogger(__name__)

        # each loader runs on its own, so one missing model does not stop the others
        try:
            from . import voice

            for name in ("get_vosk", "get_piper", "get_model", "get_live_model"):
                try:
                    getattr(voice, name)()
                except Exception:
                    log.warning("voice warm-up: %s failed", name)
            log.warning("voice models ready")
        except Exception:
            log.exception("voice warm-up failed")  # start-up only, no patient data

        # make the FAQ voices now, so a fresh clone does not need a manual command
        try:
            from django.core.management import call_command

            call_command("pregenerate_tts")
            log.warning("FAQ voices ready")
        except Exception:
            log.exception("FAQ voice generation failed")