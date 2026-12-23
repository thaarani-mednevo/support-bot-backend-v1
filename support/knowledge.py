"""JSON knowledge base. All content lives in JSON; saving the file reloads it without a restart."""
import json
import logging
import math
import re
from collections import Counter
from difflib import get_close_matches

from django.conf import settings

log = logging.getLogger(__name__)

_cache = {"stamp": None, "kb": None}


def _norm(text):
    """Lowercase letters and digits only, single spaces. Text with no a-z/0-9 becomes ''."""
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def tokens(text, stop):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in stop]


def _doc(faq, stop):
    # Question, alternate questions and keywords get double weight compared with the answer text.
    head = " ".join([faq["question"], *faq["alternate_questions"], *faq["keywords"]])
    return Counter(tokens(head, stop) * 2 + tokens(faq["answer"], stop))


def _exact_index(faqs):
    """Map normalized question text -> FAQ. Questions with no latin letters or digits are skipped."""
    index = {}
    for faq in faqs:
        for question in [faq["question"], *faq["alternate_questions"]]:
            key = _norm(question)
            if key:
                index[key] = faq
    return index


def load():
    path = settings.KB_PATH
    try:
        stamp = (str(path), path.stat().st_mtime_ns)
    except OSError:  # the file can be missing for a moment while an editor saves it
        if _cache["kb"] is None:
            raise
        return _cache["kb"]
    if _cache["stamp"] != stamp:
        try:
            kb = json.loads(path.read_text(encoding="utf-8"))
            kb["by_id"] = {f["id"]: f for f in kb["faqs"]}
            stop = set(kb["search"]["stop_words"])
            kb["docs"] = {f["id"]: _doc(f, stop) for f in kb["faqs"]}
            kb["exact"] = _exact_index(kb["faqs"])
        except (ValueError, KeyError, OSError) as exc:
            if _cache["kb"] is None:
                raise  # first load: there is no good copy to fall back to
            log.error("Knowledge base reload failed (%s); keeping the last good copy", type(exc).__name__)
            _cache["stamp"] = stamp  # try again only after the file changes
            return _cache["kb"]
        _cache.update(stamp=stamp, kb=kb)
    return _cache["kb"]


def exact(question):
    """FAQ whose question or alternate question equals the text (case and punctuation ignored)."""
    key = _norm(question)
    return load()["exact"].get(key) if key else None


def search(query, k=None):
    """BM25 search over the FAQs."""
    kb = load()
    docs = kb["docs"]
    average = sum(sum(d.values()) for d in docs.values()) / len(docs)
    seen = Counter(t for d in docs.values() for t in d)
    # A misspelled word ("appoitnment") is replaced by the closest word in the FAQs.
    terms = {
        t if t in seen else next(iter(get_close_matches(t, seen, n=1, cutoff=0.85)), t)
        for t in tokens(query, set(kb["search"]["stop_words"]))
    }
    scores = {}
    for faq_id, doc in docs.items():
        length = sum(doc.values())
        score = sum(
            math.log(1 + (len(docs) - seen[t] + 0.5) / (seen[t] + 0.5))
            * doc[t] * 2.5 / (doc[t] + 1.5 * (0.25 + 0.75 * length / average))
            for t in terms if t in doc
        )
        if score:
            scores[faq_id] = score
    best = sorted(scores, key=scores.get, reverse=True)[: k or kb["search"]["top_k"]]
    return [kb["by_id"][i] for i in best]


def with_related(hits):
    """For a detailed answer: add the "related" FAQs of the top result."""
    kb = load()
    have = {f["id"] for f in hits}
    extra = [i for i in hits[0].get("related", []) if i not in have and i in kb["by_id"]]
    return hits + [kb["by_id"][i] for i in extra[: kb["search"]["max_related"]]]


def fill(text):
    """Replace placeholders such as {{SUPPORT_EMAIL}} with the values from the environment."""
    for key, value in settings.SUPPORT_CONTACT.items():
        text = text.replace("{{%s}}" % key, value or "[not yet available]")
    return text


def message(name):
    return fill(load()["bot_config"][name])


def prompt(name, **values):
    text = "\n".join(load()["prompts"][name])
    # Not str.format: the prompts contain literal JSON braces.
    return re.sub(r"\{(\w+)\}", lambda m: str(values.get(m[1], m[0])), text)


def links_for(faqs):
    """Button links: the FAQ url, otherwise the category url. No url means no button. The LLM never creates URLs."""
    kb = load()
    cats = {c["id"]: c for c in kb["categories"]}
    pattern = kb["ui"].get("link_button", "{name}")
    found = {}
    for f in faqs:
        cat = cats.get(f["category"], {})
        url = f.get("url") or cat.get("url")
        if url:
            found.setdefault(url, f.get("url_title") or pattern.replace("{name}", cat.get("name", "")))
    return [{"title": t, "url": u} for u, t in found.items()][:2]