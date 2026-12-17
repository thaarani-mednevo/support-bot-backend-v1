"""
!!! WHOLE FILE IS DUMMY. Delete it when the real login is connected. !!!

HANDOVER NOTE (for the main backend developer)
- Search the project for `REAL-AUTH` to find every dummy spot.
- The rest of the support app only calls `current_user(request)`.
  Replace the body of that one function with the real login lookup.
- It must return {"user_id": str, "role": "patient" | "doctor"}, or None when not logged in.
- The dummy views below (dummy_login, dummy_logout) and their URLs can be deleted.
- DUMMY_LOGIN must be False in production (see settings.py).
"""
import json
import re

from django.conf import settings
from django.http import Http404, JsonResponse
from django.views.decorators.http import require_GET, require_POST

ROLES = ("patient", "doctor")
SESSION_KEY = "dummy_user"


def current_user(request):
    """Who is calling? Returns {"user_id": str, "role": str} or None.

    TODO(REAL-AUTH): DUMMY. Reads the fake user from the Django session.
    Replace with the main login's user lookup (token or session) and return
    the same format: user_id (string), role ('patient' or 'doctor').
    """
    user = request.session.get(SESSION_KEY)
    return user if isinstance(user, dict) else None


def _dummy_only():
    # TODO(REAL-AUTH): DUMMY. Remove with the dummy views.
    if not getattr(settings, "DUMMY_LOGIN", False):
        raise Http404


def _read_json(request):
    try:
        data = json.loads(request.body)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


@require_POST
def dummy_login(request):
    """TODO(REAL-AUTH): DUMMY. The real login replaces this view."""
    _dummy_only()
    body = _read_json(request)
    role = body.get("role")
    user_id = body.get("user_id")
    name = body.get("name", "")
    if role not in ROLES:
        return JsonResponse({"error": "Choose patient or doctor."}, status=400)
    if not isinstance(user_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", user_id):
        return JsonResponse({"error": "Invalid user id."}, status=400)
    if not isinstance(name, str):
        name = ""
    request.session.cycle_key()  # new session id on login
    request.session[SESSION_KEY] = {"user_id": user_id, "role": role, "name": name.strip()[:100]}
    return JsonResponse({"user_id": user_id, "role": role})


@require_POST
def dummy_logout(request):
    """TODO(REAL-AUTH): DUMMY. The real logout replaces this view."""
    _dummy_only()
    request.session.pop(SESSION_KEY, None)
    return JsonResponse({"ok": True})


@require_GET
def me(request):
    """Who am I? The React UI calls this to know if the bot should be shown."""
    user = current_user(request)
    if not user:
        return JsonResponse({"logged_in": False})
    return JsonResponse({"logged_in": True, "user_id": user["user_id"], "role": user["role"]})