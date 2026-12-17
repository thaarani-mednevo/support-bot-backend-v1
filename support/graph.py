"""LangGraph flow: safety -> shortcut -> understand -> retrieve -> answer -> verify."""
import json
import logging
from functools import lru_cache
from time import monotonic
from typing import TypedDict

from django.conf import settings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph

from . import knowledge, safety

log = logging.getLogger(__name__)


class State(TypedDict, total=False):
    question: str
    history: list
    query: str
    hits: list
    reply: str
    kind: str
    offer_human: bool
    entries: str
    draft: str
    used: list
    suggestions: list
    links: list
    exact: dict
    deadline: float


def build_llm(model, temperature=0, **extra):
    # max_retries=0: the backup model is the retry, so a slow call never doubles the wait.
    llm = ChatGroq(model=model, api_key=settings.GROQ_API_KEY, temperature=temperature,
                   timeout=6, max_retries=0, **extra)
    return llm.bind(response_format={"type": "json_object"})


@lru_cache(maxsize=2)
def get_llm(temperature=0):
    main = build_llm(settings.GROQ_MODEL, temperature, reasoning_effort="low")  # reasoning_effort is only for gpt-oss models
    if not settings.GROQ_BACKUP_MODEL:
        return main
    # On rate limit, timeout or error, the backup model is tried.
    return main.with_fallbacks([build_llm(settings.GROQ_BACKUP_MODEL, temperature)])


@lru_cache(maxsize=1)
def get_fast_llm():
    """Small, low-latency model for the cheap step (intent and query rewrite)."""
    model = getattr(settings, "GROQ_FAST_MODEL", "")
    if not model:
        return get_llm()
    # gpt-oss models think before they answer; "low" keeps this cheap step fast.
    extra = {"reasoning_effort": "low"} if model.startswith("openai/gpt-oss") else {}
    return build_llm(model, **extra).with_fallbacks([get_llm()])


# Circuit breaker: after BREAKER_FAILS LLM failures in a row, skip the LLM for BREAKER_PAUSE seconds.
# Per process. While open, run_bot shows the approved FAQ text at once instead of waiting for timeouts.
BREAKER_FAILS = 3
BREAKER_PAUSE = 60
_breaker = {"fails": 0, "open_until": 0.0}


def ask_json(*args, **kwargs):
    if _breaker["open_until"] > monotonic():
        raise RuntimeError("LLM paused")
    try:
        data = _ask_json(*args, **kwargs)
    except TimeoutError:
        raise  # our own deadline, not an LLM failure
    except Exception:
        _breaker["fails"] += 1
        if _breaker["fails"] >= BREAKER_FAILS:
            _breaker.update(fails=0, open_until=monotonic() + BREAKER_PAUSE)
            log.error("LLM failed %s times in a row; paused for %ss", BREAKER_FAILS, BREAKER_PAUSE)
        raise
    _breaker["fails"] = 0
    return data


def _ask_json(system, user, fast=False, warm=False, deadline=None):
    if deadline is not None and monotonic() > deadline:
        raise TimeoutError("bot deadline")  # run_bot shows the approved FAQ fallback
    llm = get_fast_llm() if fast else get_llm(0.5 if warm else 0)
    result = llm.invoke([SystemMessage(system), HumanMessage(user)])
    return json.loads(result.content)


def done(kind, reply, offer_human=False):
    return {"kind": kind, "reply": reply, "offer_human": offer_human}


def support_steps():
    """Steps to raise a ticket and the button to the portal page. Edit both in the knowledge JSON."""
    link = knowledge.load()["bot_config"].get("escalation_message_link")
    return {
        "text": knowledge.message("escalation_message"),
        "link": {"title": link["label"], "url": link["url"]} if link else None,
    }


def self_harm_reply():
    """Shown as an emergency, whether the regex or the LLM detected it."""
    text = knowledge.message("self_harm_message")
    return done("emergency", text)


def check_safety(state):
    q = state["question"]
    if safety.matches(q, "self_harm_patterns"):
        return self_harm_reply()
    if safety.matches(q, "emergency_patterns"):
        return done("emergency", knowledge.message("emergency_message"))
    return {}


def shortcut(state):
    """Ticket requests are rule-based. A known FAQ question skips the intent step and goes straight to the answer step."""
    if safety.matches(state["question"], "ticket_patterns"):
        # Rule-based, so a ticket request works even when the LLM is down.
        steps = support_steps()
        return {**done("human", steps["text"]), "links": [steps["link"]] if steps["link"] else []}
    faq = knowledge.exact(state["question"])
    if not faq:
        return {}
    # Approved FAQ text is sent as it is: no LLM call, so the answer is instant.
    return answer_failed({"exact": faq})


def answer_failed(state):
    """The LLM gave no usable answer. For a known question, show the approved FAQ text instead of the fallback."""
    faq = state.get("exact")
    if faq:
        return {
            **done("answer", knowledge.fill(faq["answer"]), faq["requires_human"]),
            "suggestions": suggest([faq]),
            "links": knowledge.links_for([faq]),
        }
    return done("fallback", knowledge.message("fallback_message"), True)


def understand(state):
    kb = knowledge.load()
    system = knowledge.prompt(
        "classify",
        persona=kb["bot_config"]["persona"],
        platform=kb["meta"]["platform"],
        categories="\n".join(f"- {c['name']}: {c['description']}" for c in kb["categories"]),
        intents="\n".join(f"- {name}: {i['when']}" for name, i in kb["intents"].items()),
    )
    data = ask_json(
        system,
        json.dumps({"history": state["history"], "message": state["question"]}),
        fast=True,
        deadline=state.get("deadline"),
    )
    name = data.get("intent")
    if name not in kb["intents"]:
        name = "out_of_scope"
    if name == "self_harm":
        return self_harm_reply()
    intent = kb["intents"][name]
    if intent["message"]:
        result = done(name, knowledge.message(intent["message"]), intent["offer_human"])
        # Optional button for a fixed message, e.g. bot_config.medical_disclaimer_link
        link = kb["bot_config"].get(f"{intent['message']}_link")
        if link:
            result["links"] = [{"title": link["label"], "url": link["url"]}]
        return result
    return {"query": data.get("query") or state["question"]}


def retrieve(state):
    hits = knowledge.search(state["query"])
    if not hits:
        return done("fallback", knowledge.message("fallback_message"), True)
    return {"hits": knowledge.with_related(hits)}


def answer(state):
    kb = knowledge.load()
    names = {c["id"]: c["name"] for c in kb["categories"]}
    entries = "\n\n".join(
        f"id: {f['id']}\ncategory: {names.get(f['category'], '')}\nQ: {f['question']}\nA: {knowledge.fill(f['answer'])}"
        + "".join(f"\nButton: {link['title']}" for link in knowledge.links_for([f]))
        for f in state["hits"]
    )
    config = kb["bot_config"]
    top = state["hits"][0]  # the best match decides the personality
    voice = top.get("voice") or config.get("category_voice", {}).get(
        top["category"], config.get("default_voice", "")
    )
    system = knowledge.prompt(
        "answer",
        persona=config["persona"],
        tone=config["tone"],
        voice=voice,
        rules="\n".join(f"- {r}" for r in config["response_rules"]),
        entries=entries,
    )
    data = ask_json(system, json.dumps({"message": state["question"], "meaning": state["query"]}),
                    warm=True, deadline=state.get("deadline"))
    ids = data.get("faq_ids") or []
    by_id = {f["id"]: f for f in state["hits"]}
    used = [by_id[i] for i in dict.fromkeys(ids) if i in by_id]  # the model's order: first = main entry
    if not data.get("found") or not used or not data.get("answer"):
        log.warning("Answer step gave no answer (found=%s, ids=%s)", data.get("found"), ids)
        return answer_failed(state)
    # "reply" is deliberately not set here: the draft reaches the patient only after verify passes.
    return {"entries": entries, "draft": data["answer"], "used": used}


def suggest(used):
    """Related questions of the FAQs that were used for the answer."""
    kb = knowledge.load()
    shown = {f["id"] for f in used}
    ids = dict.fromkeys(i for f in used for i in f.get("related", []))
    questions = [kb["by_id"][i]["question"] for i in ids if i in kb["by_id"] and i not in shown]
    return questions[: kb["search"]["max_suggestions"]]


def verify(state):
    """Guardrail: check that the draft does not go beyond the JSON entries."""
    system = knowledge.prompt("verify", entries=state["entries"])
    data = ask_json(system, json.dumps({"answer": state["draft"]}), deadline=state.get("deadline"))
    if data.get("supported") is not True:
        log.warning("Guardrail blocked an answer")
        return answer_failed(state)
    used = state["used"]
    return {
        **done("answer", state["draft"], used[0]["requires_human"]),
        "suggestions": suggest(used),
        "links": knowledge.links_for(used),
    }


def next_or_end(next_node):
    return lambda state: END if state.get("reply") else next_node


builder = StateGraph(State)
builder.add_node("safety", check_safety)
builder.add_node("shortcut", shortcut)
builder.add_node("understand", understand)
builder.add_node("retrieve", retrieve)
builder.add_node("answer", answer)
builder.add_node("verify", verify)
builder.add_edge(START, "safety")
builder.add_conditional_edges("safety", next_or_end("shortcut"), ["shortcut", END])
def after_shortcut(state):
    if state.get("reply"):
        return END
    return "answer" if state.get("hits") else "understand"


builder.add_conditional_edges("shortcut", after_shortcut, ["understand", "answer", END])
builder.add_conditional_edges("understand", next_or_end("retrieve"), ["retrieve", END])
builder.add_conditional_edges("retrieve", next_or_end("answer"), ["answer", END])
builder.add_conditional_edges("answer", next_or_end("verify"), ["verify", END])
builder.add_edge("verify", END)
graph = builder.compile()


def run_bot(question, history):
    clean = safety.redact(question)
    try:
        deadline = monotonic() + getattr(settings, "BOT_DEADLINE_SECONDS", 15)
        return graph.invoke({"question": clean, "history": history, "deadline": deadline})
    except Exception as exc:  # LLM limit, network error or invalid JSON
        if settings.DEBUG:
            log.exception("Bot error")  # full traceback, development only
        else:
            log.error("Bot error: %s", type(exc).__name__)  # never log patient text
        # Even without the LLM, show the best matching FAQ.
        faq = knowledge.exact(clean)
        if faq:
            # Known question: the approved FAQ text is already friendly, so no apology or intro.
            return {
                **done("answer", knowledge.fill(faq["answer"]), faq["requires_human"]),
                "suggestions": suggest([faq]),
                "links": knowledge.links_for([faq]),
            }
        hits = knowledge.search(clean, k=1)
        if hits:
            intro = knowledge.load()["bot_config"].get("search_only_intro", "")
            text = f"{intro}\n\n{knowledge.fill(hits[0]['answer'])}".strip()
            # Offer support only when the FAQ itself needs a human.
            return {**done("search_only", text, hits[0]["requires_human"]),
                    "suggestions": suggest(hits), "links": knowledge.links_for(hits)}
        return done("fallback", knowledge.message("fallback_message"), True)