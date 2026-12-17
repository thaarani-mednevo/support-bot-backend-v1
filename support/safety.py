"""Rule-based safety checks.

They run before any LLM call, so they keep working when the LLM provider is down.
"""
import re

from . import knowledge


def matches(text, name):
    """Return True if the text matches any regex in the knowledge base list safety.<name>."""
    return any(re.search(p, text, re.I) for p in knowledge.load()["safety"][name])


def redact(text):
    """Mask emails and long digit sequences (phone, card, OTP) before the text reaches the LLM."""
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[email]", text)
    return re.sub(r"\+?\d(?:[\s-]?\d){3,}", "[number]", text)