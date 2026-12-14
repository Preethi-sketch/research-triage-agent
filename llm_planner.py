import json
import os
from typing import List
from openai import OpenAI

def get_free_client() -> tuple[OpenAI | None, str | None]:
    # Supports Groq (free tier) or OpenRouter (:free models) via environment variables
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    if groq_key:
        return OpenAI(base_url="https://api.groq.com/openai/v1", api_key=groq_key), "llama-3.3-70b-versatile"

    or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if or_key:
        return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=or_key), "meta-llama/llama-3.3-70b-instruct:free"

    return None, None

def llm_plan_sub_questions(topic: str, fallback_questions: List[str]) -> List[str]:
    client, model = get_free_client()
    if not client or not model:
        return fallback_questions

    prompt = (
        f"Break this research/triage topic into exactly 3 concise sub-questions: '{topic}'. "
        "Return ONLY a JSON list of 3 strings, like [\"q1\", \"q2\", \"q3\"]."
    )
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        raw = (resp.choices[0].message.content or "").strip()
        # Strip markdown fences if the model wrapped the JSON
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        parsed = json.loads(raw)
        if isinstance(parsed, list) and len(parsed) >= 1:
            return [str(q) for q in parsed[:4]]
    except Exception:
        pass

    return fallback_questions
