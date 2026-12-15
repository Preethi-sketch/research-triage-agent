from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Literal
from pydantic import BaseModel, Field

from tools import SUB_QUESTION_PREFIXES, search_local_kb, web_summary_lookup


class SubQuestionFinding(BaseModel):
    sub_question: str
    tool_used: str
    finding: str
    used_fallback: bool = False


class ErrorRecord(BaseModel):
    step: int
    sub_question: str
    error_type: str
    message: str
    timestamp: str


class ResearchState(BaseModel):
    brief_id: str
    topic: str
    depth: Literal["thorough", "quick"] = "thorough"
    max_steps: int = 6
    steps_used: int = 0
    status: Literal["in_progress", "completed", "step_capped"] = "in_progress"
    sub_questions: list[str] = Field(default_factory=list)
    findings: list[SubQuestionFinding] = Field(default_factory=list)
    errors: list[ErrorRecord] = Field(default_factory=list)
    duplicates_skipped: int = 0


def generate_sub_questions(topic: str, depth: str = "thorough") -> list[str]:
    clean = topic.strip()
    if depth == "quick":
        return [
            f"Core concepts and overview of {clean}",
            f"Key perspectives, debates, or challenges in {clean}",
            f"Practical applications and evaluation of {clean}",
        ]
    return [f"{prefix}{clean}" for prefix in SUB_QUESTION_PREFIXES]


def _split_into_points(text: str, max_points: int = 4) -> list[str]:
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if not cleaned:
        return []

    if " | " in cleaned:
        raw_items = [part.strip(" .") for part in cleaned.split(" | ") if part.strip()]
        return [item + "." for item in raw_items[:max_points]]

    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", cleaned)
        if len(s.strip()) > 12
    ]
    if not sentences:
        return [cleaned]
    return sentences[:max_points]


def _extract_key_terms(topic: str, findings: list[SubQuestionFinding], limit: int = 6) -> list[tuple[str, str]]:
    terms: list[tuple[str, str]] = []
    seen = set()

    for item in findings:
        for match in re.finditer(r"(?:Wikipedia Summary|Wikipedia Related|DuckDuckGo Summary)\s*\(([^)]+)\):\s*([^.]+\.)", item.finding):
            term = match.group(1).strip()
            definition = match.group(2).strip()
            key = term.lower()
            if key and key not in seen and len(term) <= 45:
                seen.add(key)
                terms.append((term, definition))
                if len(terms) >= limit:
                    return terms

    # Fallback: extract capitalized noun phrases from findings
    topic_words = {w.lower() for w in topic.split()}
    for item in findings:
        for phrase in re.findall(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b", item.finding):
            key = phrase.lower()
            if key not in seen and key not in topic_words and len(phrase) > 3:
                seen.add(key)
                terms.append((phrase, f"Appears in research findings for '{topic}'."))
                if len(terms) >= limit:
                    return terms

    return terms


def run_triage_agent(
    brief_id: str,
    topic: str,
    max_steps: int = 6,
    resume: bool = False,
    simulate_web_failure: bool = False,
    depth: str = "thorough",
) -> ResearchState:
    resolved_depth: Literal["thorough", "quick"] = "quick" if depth == "quick" else "thorough"
    effective_max_steps = max(1, min(int(max_steps), 8))

    state = ResearchState(
        brief_id=brief_id,
        topic=topic.strip(),
        depth=resolved_depth,
        max_steps=effective_max_steps,
        sub_questions=generate_sub_questions(topic, depth=resolved_depth),
    )

    if effective_max_steps < 3:
        state.status = "step_capped"

    seen_queries = set()

    for sq in state.sub_questions:
        if state.steps_used >= state.max_steps:
            state.status = "step_capped"
            break

        normalized_q = sq.lower().strip()
        if normalized_q in seen_queries:
            state.duplicates_skipped += 1
            continue
        seen_queries.add(normalized_q)

        state.steps_used += 1
        try:
            result = web_summary_lookup(sq, force_fail=simulate_web_failure)
            if result.startswith("No instant web summary found"):
                kb_fallback = search_local_kb(sq)
                if not kb_fallback.startswith("No local notes matched"):
                    state.findings.append(
                        SubQuestionFinding(
                            sub_question=sq,
                            tool_used="search_local_kb (no-web-hit fallback)",
                            finding=f"{result} | {kb_fallback}",
                            used_fallback=True,
                        )
                    )
                else:
                    state.findings.append(
                        SubQuestionFinding(
                            sub_question=sq,
                            tool_used="web_summary_lookup",
                            finding=result,
                            used_fallback=False,
                        )
                    )
            else:
                state.findings.append(
                    SubQuestionFinding(
                        sub_question=sq,
                        tool_used="web_summary_lookup",
                        finding=result,
                        used_fallback=False,
                    )
                )
        except Exception as exc:
            err_type = type(exc).__name__
            state.errors.append(
                ErrorRecord(
                    step=state.steps_used,
                    sub_question=sq,
                    error_type=err_type,
                    message=str(exc),
                    timestamp=datetime.now(timezone.utc).isoformat(),
                )
            )
            kb_result = search_local_kb(sq)
            state.findings.append(
                SubQuestionFinding(
                    sub_question=sq,
                    tool_used="search_local_kb (fallback)",
                    finding=f"[Fallback after {err_type}] {kb_result}",
                    used_fallback=True,
                )
            )

    if state.status != "step_capped":
        state.status = "completed"

    return state


def build_triage_brief(state: ResearchState) -> str:
    if state.depth == "quick":
        lines = [
            f"## Research & Triage Brief: {state.topic}",
            f"- **Brief ID:** `{state.brief_id}`",
            f"- **Status:** `{state.status}`",
            f"- **Steps Used:** `{state.steps_used}/{state.max_steps}`",
            f"- **Fallbacks / Errors Logged:** `{len(state.errors)}`",
            f"- **Duplicates Skipped:** `{state.duplicates_skipped}`",
            "",
            "### Findings by Sub-Question",
        ]
        for idx, item in enumerate(state.findings, start=1):
            lines.append(f"{idx}. **{item.sub_question}** (`{item.tool_used}`)")
            lines.append(f"   - {item.finding}")
    else:
        lines = [
            f"# Comprehensive Study Notes: {state.topic.title()}",
            f"- **Brief ID:** `{state.brief_id}`",
            f"- **Status:** `{state.status}`",
            f"- **Steps Completed:** `{state.steps_used}/{state.max_steps}` sub-questions researched",
            f"- **Fallbacks / Errors Logged:** `{len(state.errors)}`",
            f"- **Duplicates Skipped:** `{state.duplicates_skipped}`",
            "",
            "## 1. Executive Summary & Key Takeaways",
        ]

        takeaways: list[str] = []
        for item in state.findings:
            points = _split_into_points(item.finding, max_points=1)
            if points:
                takeaways.append(f"**{item.sub_question}:** {points[0]}")

        if takeaways:
            for t in takeaways:
                lines.append(f"- {t}")
        else:
            lines.append("- No findings were gathered for this run.")

        lines.extend(["", "## 2. Detailed Study Notes by Sub-Question"])
        for idx, item in enumerate(state.findings, start=1):
            lines.append(f"### {idx}. {item.sub_question}")
            lines.append(f"*Source / Tool:* `{item.tool_used}`")
            bullets = _split_into_points(item.finding, max_points=4)
            for b in bullets:
                lines.append(f"- {b}")
            lines.append("")

        key_terms = _extract_key_terms(state.topic, state.findings, limit=6)
        lines.append("## 3. Key Terms & Concepts")
        if key_terms:
            for term, desc in key_terms:
                lines.append(f"- **{term}:** {desc}")
        else:
            lines.append("- Review the detailed notes above to highlight core definitions for your syllabus.")

        lines.extend([
            "",
            "## 4. Open Questions & Next Study Steps",
            f"- Compare primary definitions of **{state.topic}** against peer-reviewed papers, textbooks, or official documentation.",
            f"- Identify one concrete case study or experiment involving **{state.topic}** and trace its trade-offs.",
            "- Re-run with a higher step cap or test *Simulate External Search Timeout* to verify error-handling behavior.",
        ])

    lines.extend(["", "## Structured Error Log"])
    if not state.errors:
        lines.append("- No errors logged during this run.")
    else:
        for err in state.errors:
            lines.append(
                f"- Step {err.step} | `{err.error_type}` on *{err.sub_question}*: "
                f"{err.message} ({err.timestamp})"
            )

    return "\n".join(lines)
