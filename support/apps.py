import os
import sys
import threading

from django.apps import AppConfig


class SupportConfig(AppConfig):
    name = "support"

    def ready(self):
        # Load the Whisper model in the background, so the first voice message is not slow.
        # Only in the process that serves requests (runserver child or gunicorn).
        argv0 = os.path.basename(sys.argv[0])
        dev_server = argv0 == "manage.py" and "runserver" in sys.argv and os.environ.get("RUN_MAIN") == "true"
        if dev_server or "gunicorn" in argv0:
            threading.Thread(target=self._warm_up, daemon=True).start()

    @staticmethod
    def _warm_up():
        try:
            from . import voice

            voice.get_model()
            voice.get_piper()
        except Exception:  # the package or the model is missing: voice just stays slow or off
            pass
