import json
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

def search_local_kb(query: str) -> str:
    q = query.lower().strip()
    matches = []
    for topic, facts in LOCAL_KB.items():
        if q in topic or any(word in topic for word in q.split()):
            matches.extend(facts)
    if not matches:
        return f"No local notes matched '{query}'."
    return "Local KB Findings: " + " | ".join(matches)

def web_summary_lookup(query: str, force_fail: bool = False) -> str:
    # force_fail lets us test error handling and fallback deterministically
    if force_fail:
        raise TimeoutError("Simulated external search timeout")

    encoded = urllib.parse.quote(query)
    url = f"https://api.duckduckgo.com/?q={encoded}&format=json&no_html=1&skip_disambig=1"
    req = urllib.request.Request(url, headers={"User-Agent": "ResearchTriageAgent/1.0"})

    with urllib.request.urlopen(req, timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    abstract = data.get("AbstractText") or ""
    if abstract:
        return f"Web Summary: {abstract}"

    related = []
    for item in data.get("RelatedTopics", [])[:3]:
        if isinstance(item, dict) and item.get("Text"):
            related.append(item["Text"])

    if related:
        return "Web Related: " + " | ".join(related)

    return f"No instant web abstract found for '{query}'."
