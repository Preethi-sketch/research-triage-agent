import json
import urllib.error
import urllib.parse
import urllib.request

LOCAL_KB = {
    "agent memory": [
        "Short-term state tracks current step, tool outputs, and retry counts during a run.",
        "Long-term memory persists findings or checkpoints to JSON or SQLite so runs can resume.",
        "Episodic and semantic memory help agents recall prior tasks, facts, and user preferences across sessions."
    ],
    "agent failure modes": [
        "Infinite loops occur when a planner never reaches a stop condition; enforce max_steps.",
        "Tool timeouts or malformed outputs should return structured error strings so the agent can recover.",
        "Hallucinated tool arguments and silent state drift can be caught with schema validation and step logs."
    ],
    "evaluation harness": [
        "An evaluation harness runs fixed test cases and checks tool usage, required fields, and error handling.",
        "Regression testing compares scores after prompt or tool changes before shipping updates.",
        "Combining deterministic assertions with rubric or trace checks makes agent reliability measurable."
    ]
}

HEADERS = {"User-Agent": "ResearchTriageAgent/1.1 (educational-demo@example.com)"}
STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "for", "to", "and", "or", "is", "are",
    "with", "from", "by", "at", "as", "into", "over", "about", "how", "what", "why"
}

SUB_QUESTION_PREFIXES = [
    "Core concepts and overview of ",
    "How it works, key mechanisms, and architecture of ",
    "Practical applications, examples, and real-world use of ",
    "Key perspectives, debates, limitations, or challenges in ",
    "Evaluation, recent trends, and open questions for ",
]


def _fetch_json(url: str, timeout: int = 6) -> dict:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _clean_topic_query(query: str) -> str:
    cleaned = (query or "").strip()
    for prefix in SUB_QUESTION_PREFIXES:
        if cleaned.lower().startswith(prefix.lower()):
            cleaned = cleaned[len(prefix):].strip()
            break
    return cleaned


def search_local_kb(query: str) -> str:
    q = (query or "").lower().strip()
    keywords = [w.strip(".,?!:;()\"'") for w in q.split()]
    keywords = [w for w in keywords if len(w) > 2 and w not in STOPWORDS]

    matches = []
    for topic, facts in LOCAL_KB.items():
        topic_words = set(topic.lower().split())
        if topic.lower() in q or any(kw in topic_words for kw in keywords):
            matches.extend(facts)

    if not matches:
        return f"No local notes matched '{query}'."
    return "Local KB Findings: " + " | ".join(matches)


def _wikipedia_page_summary(title_or_query: str) -> tuple[str, str]:
    encoded = urllib.parse.quote(title_or_query.strip().replace(" ", "_"))
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded}"
    try:
        data = _fetch_json(url, timeout=6)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return "", ""
        raise

    if data.get("type") == "disambiguation":
        return "", ""

    extract = (data.get("extract") or "").strip()
    title = (data.get("title") or title_or_query).strip()
    return title, extract


def _wikipedia_search_titles(search_term: str, limit: int = 2) -> list[str]:
    encoded = urllib.parse.quote(search_term.strip())
    url = (
        f"https://en.wikipedia.org/w/api.php?action=opensearch"
        f"&search={encoded}&limit={limit}&namespace=0&format=json"
    )
    try:
        payload = _fetch_json(url, timeout=6)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return []
        raise

    if isinstance(payload, list) and len(payload) >= 2 and isinstance(payload[1], list):
        return [str(t).strip() for t in payload[1] if str(t).strip()]
    return []


def wikipedia_summary_lookup(query: str) -> str:
    cleaned = _clean_topic_query(query)
    if not cleaned:
        return ""

    candidates = [cleaned]
    words = cleaned.split()
    if len(words) > 2:
        candidates.append(" ".join(words[-2:]))
    if len(words) >= 2:
        candidates.append(words[-1])

    seen_titles = set()
    sections = []

    for candidate in candidates:
        title, extract = _wikipedia_page_summary(candidate)
        if extract and title.lower() not in seen_titles:
            seen_titles.add(title.lower())
            sections.append(f"Wikipedia Summary ({title}): {extract}")
            break

    # Also pull one closely related search match if helpful for fuller notes
    for title in _wikipedia_search_titles(cleaned, limit=2):
        if title.lower() in seen_titles:
            continue
        resolved_title, extract = _wikipedia_page_summary(title)
        if extract and resolved_title.lower() not in seen_titles:
            seen_titles.add(resolved_title.lower())
            sections.append(f"Wikipedia Related ({resolved_title}): {extract}")
            break

    return "\n\n".join(sections)


def web_summary_lookup(query: str, force_fail: bool = False) -> str:
    if force_fail:
        raise TimeoutError("Simulated external search timeout")

    cleaned = _clean_topic_query(query)
    parts = []

    encoded = urllib.parse.quote(cleaned or query)
    ddg_url = f"https://api.duckduckgo.com/?q={encoded}&format=json&no_html=1&skip_disambig=1"
    try:
        data = _fetch_json(ddg_url, timeout=6)
        abstract = (data.get("AbstractText") or "").strip()
        if abstract:
            source_name = (data.get("AbstractSource") or "DuckDuckGo").strip()
            parts.append(f"{source_name} Summary: {abstract}")

        related = []
        for item in data.get("RelatedTopics", [])[:3]:
            if isinstance(item, dict) and item.get("Text"):
                related.append(item["Text"].strip())
        if related:
            parts.append("Related Context: " + " | ".join(related))
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise

    wiki_summary = wikipedia_summary_lookup(query)
    if wiki_summary:
        parts.append(wiki_summary)

    if parts:
        return "\n\n".join(parts)

    return f"No instant web summary found for '{query}'."
