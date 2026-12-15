import json
import urllib.error
import urllib.parse
import urllib.request

LOCAL_KB = {
    "agent memory": [
        "Short-term state tracks current step, tool outputs, and retry counts during a run.",
        "Long-term memory persists findings or checkpoints to JSON or SQLite so runs can resume."
    ],
    "agent failure modes": [
        "Infinite loops occur when a planner never reaches a stop condition; enforce max_steps.",
        "Tool timeouts or malformed outputs should return structured error strings so the agent can recover."
    ],
    "evaluation harness": [
        "An evaluation harness runs fixed test cases and checks tool usage, required fields, and error handling.",
        "Regression testing compares scores after prompt or tool changes before shipping updates."
    ]
}

HEADERS = {"User-Agent": "ResearchTriageAgent/1.0 (educational-demo@example.com)"}
STOPWORDS = {"a", "an", "the", "of", "in", "on", "for", "to", "and", "or", "is", "are"}


def _fetch_json(url: str, timeout: int = 6) -> dict:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def search_local_kb(query: str) -> str:
    q = query.lower().strip()
    keywords = [w.strip(".,?!:;()\042'") for w in q.split()]
    keywords = [w for w in keywords if len(w) > 2 and w not in STOPWORDS]

    matches = []
    for topic, facts in LOCAL_KB.items():
        topic_words = set(topic.lower().split())
        if topic.lower() in q or any(kw in topic_words for kw in keywords):
            matches.extend(facts)

    if not matches:
        return f"No local notes matched '{query}'."
    return "Local KB Findings: " + " | ".join(matches)


def wikipedia_summary_lookup(query: str) -> str:
    cleaned = query.strip()
    for prefix in [
        "Core concepts and overview of ",
        "Key perspectives, debates, or challenges in ",
        "Practical applications and evaluation of ",
    ]:
        if cleaned.lower().startswith(prefix.lower()):
            cleaned = cleaned[len(prefix):].strip()

    candidates = [cleaned]
    words = cleaned.split()
    if len(words) > 2:
        candidates.append(" ".join(words[-2:]))
    if len(words) >= 2:
        candidates.append(" ".join(words[-1:]))

    for candidate in candidates:
        encoded = urllib.parse.quote(candidate.strip().replace(" ", "_"))
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded}"
        try:
            data = _fetch_json(url, timeout=6)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                continue
            raise

        if data.get("type") == "disambiguation":
            continue

        extract = (data.get("extract") or "").strip()
        if extract:
            title = data.get("title", candidate)
            return f"Wikipedia Summary ({title}): {extract}"

    return ""


def web_summary_lookup(query: str, force_fail: bool = False) -> str:
    if force_fail:
        raise TimeoutError("Simulated external search timeout")

    encoded = urllib.parse.quote(query)
    ddg_url = f"https://api.duckduckgo.com/?q={encoded}&format=json&no_html=1&skip_disambig=1"
    try:
        data = _fetch_json(ddg_url, timeout=6)
        abstract = (data.get("AbstractText") or "").strip()
        if abstract:
            return f"Web Summary: {abstract}"

        related = []
        for item in data.get("RelatedTopics", [])[:3]:
            if isinstance(item, dict) and item.get("Text"):
                related.append(item["Text"])

        if related:
            return "Web Related: " + " | ".join(related)
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise

    wiki_summary = wikipedia_summary_lookup(query)
    if wiki_summary:
        return wiki_summary

    return f"No instant web summary found for '{query}'."
